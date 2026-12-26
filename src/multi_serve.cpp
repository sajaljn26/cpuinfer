#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>
#include "gguf.hpp"
#include "ops.hpp"
#include "paged_kv.hpp"

void dequantize_row_q8_0(float* out, const uint8_t* w_bytes, int row, int cols) {
    const int blocks_per_row = cols / 32;
    const size_t row_bytes = static_cast<size_t>(blocks_per_row) * 34;
    const uint8_t* row_ptr = w_bytes + static_cast<size_t>(row) * row_bytes;
    for (int b = 0; b < blocks_per_row; ++b) {
        const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 34;
        uint16_t raw_scale = 0;
        std::memcpy(&raw_scale, blk, sizeof(raw_scale));
        float scale = ops::fp16_to_fp32(raw_scale);
        const int8_t* q = reinterpret_cast<const int8_t*>(blk + 2);
        for (int k = 0; k < 32; ++k) out[b * 32 + k] = scale * static_cast<float>(q[k]);
    }
}

int find_token(const std::vector<std::string>& vocab, const std::string& target) {
    for (int i = 0; i < static_cast<int>(vocab.size()); ++i) {
        if (vocab[i] == target) return i;
    }
    return 0;
}

struct LayerWeights {
    std::vector<float> attn_norm_w, q_norm_w, k_norm_w, ffn_norm_w;
    std::vector<uint8_t> wq, wk, wv, wo, w_gate, w_up, w_down;
};

struct Sequence {
    std::string name;
    std::vector<int> prompt_ids;
    std::vector<int> block_table;
    int pos = 0;
    int cur_token = 0;
    std::string output;
};

int main(int argc, char** argv) {
    const std::string path = (argc > 1) ? argv[1] : "models/Qwen3-0.6B-Q8_0.gguf";
    GGUFFile gguf;
    if (!gguf.open(path)) {
        std::cerr << "Failed to open GGUF: " << path << "\n";
        return 1;
    }

    constexpr int n_layers   = 28;
    constexpr int d_model    = 1024;
    constexpr int d_ff       = 3072;
    constexpr int head_dim   = 128;
    constexpr int n_heads    = 16;
    constexpr int n_kv_heads = 8;
    constexpr int q_dim      = n_heads * head_dim;
    constexpr int kv_dim     = n_kv_heads * head_dim;
    constexpr int kv_group   = n_heads / n_kv_heads;
    constexpr int vocab_size = 151936;
    constexpr int block_size = 4;
    constexpr int num_blocks = 12;
    constexpr float rms_eps  = 1e-6f;
    const float inv_sqrt_d   = 1.0f / std::sqrt(static_cast<float>(head_dim));

    auto embd_w = gguf.read_q8_0("token_embd.weight", vocab_size, d_model);
    auto out_norm_w = gguf.read_f32("output_norm.weight", d_model);

    std::vector<LayerWeights> layers(n_layers);
    for (int l = 0; l < n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        layers[l].attn_norm_w = gguf.read_f32(p + "attn_norm.weight", d_model);
        layers[l].q_norm_w    = gguf.read_f32(p + "attn_q_norm.weight", head_dim);
        layers[l].k_norm_w    = gguf.read_f32(p + "attn_k_norm.weight", head_dim);
        layers[l].wq          = gguf.read_q8_0(p + "attn_q.weight", q_dim, d_model);
        layers[l].wk          = gguf.read_q8_0(p + "attn_k.weight", kv_dim, d_model);
        layers[l].wv          = gguf.read_q8_0(p + "attn_v.weight", kv_dim, d_model);
        layers[l].wo          = gguf.read_q8_0(p + "attn_output.weight", d_model, q_dim);
        layers[l].ffn_norm_w  = gguf.read_f32(p + "ffn_norm.weight", d_model);
        layers[l].w_gate      = gguf.read_q8_0(p + "ffn_gate.weight", d_ff, d_model);
        layers[l].w_up        = gguf.read_q8_0(p + "ffn_up.weight", d_ff, d_model);
        layers[l].w_down      = gguf.read_q8_0(p + "ffn_down.weight", d_model, d_ff);
    }

    const std::string sp = "\xC4\xA0";
    std::vector<Sequence> seqs = {
        {"Req A", {
            find_token(gguf.vocab, "The"),
            find_token(gguf.vocab, sp + "capital"),
            find_token(gguf.vocab, sp + "of"),
            find_token(gguf.vocab, sp + "France"),
            find_token(gguf.vocab, sp + "is")
        }, {}, 0, 0, ""},
        {"Req B", {
            find_token(gguf.vocab, "The"),
            find_token(gguf.vocab, sp + "capital"),
            find_token(gguf.vocab, sp + "of"),
            find_token(gguf.vocab, sp + "Japan"),
            find_token(gguf.vocab, sp + "is")
        }, {}, 0, 0, ""}
    };

    PagedKVCache kv_cache(n_layers, kv_dim, block_size, num_blocks);
    std::vector<float> x(d_model), x_norm(d_model), q(q_dim), attn_ctx(q_dim), attn_out(d_model);
    std::vector<float> gate(d_ff), up(d_ff), hidden(d_ff), ffn_out(d_model);
    std::vector<float> scores(block_size * num_blocks), logits(vocab_size);

    constexpr int n_gen = 4; // generate 4 tokens each
    constexpr int max_pos = 5 + n_gen;

    std::cout << "=== Interleaved Multi-Sequence Serving (block_size=" << block_size
              << ", pool=" << num_blocks << " blocks) ===\n";

    // Round-robin step across both sequences so physical KV blocks interleave!
    for (int step = 0; step < max_pos; ++step) {
        for (auto& seq : seqs) {
            const int n_prompt = static_cast<int>(seq.prompt_ids.size());
            int token = (seq.pos < n_prompt) ? seq.prompt_ids[seq.pos] : seq.cur_token;

            kv_cache.ensure_slot(seq.block_table, seq.pos);
            dequantize_row_q8_0(x.data(), embd_w.data(), token, d_model);

            for (int l = 0; l < n_layers; ++l) {
                const auto& lw = layers[l];
                ops::rmsnorm(x_norm.data(), x.data(), lw.attn_norm_w.data(), d_model, rms_eps);
                float* k_slot = kv_cache.k_ptr(seq.block_table, l, seq.pos);
                float* v_slot = kv_cache.v_ptr(seq.block_table, l, seq.pos);

                ops::matvec_q8_0(q.data(), lw.wq.data(), x_norm.data(), q_dim, d_model);
                ops::matvec_q8_0(k_slot,   lw.wk.data(), x_norm.data(), kv_dim, d_model);
                ops::matvec_q8_0(v_slot,   lw.wv.data(), x_norm.data(), kv_dim, d_model);

                for (int h = 0; h < n_heads; ++h) {
                    float* qh = q.data() + h * head_dim;
                    ops::rmsnorm(qh, qh, lw.q_norm_w.data(), head_dim, rms_eps);
                    ops::rope(qh, head_dim, seq.pos, gguf.rope_freq_base);
                }
                for (int h = 0; h < n_kv_heads; ++h) {
                    float* kh = k_slot + h * head_dim;
                    ops::rmsnorm(kh, kh, lw.k_norm_w.data(), head_dim, rms_eps);
                    ops::rope(kh, head_dim, seq.pos, gguf.rope_freq_base);
                }

                for (int h = 0; h < n_heads; ++h) {
                    const int kv_h = h / kv_group;
                    const float* qh = q.data() + h * head_dim;
                    for (int t = 0; t <= seq.pos; ++t) {
                        const float* kt = kv_cache.k_ptr(seq.block_table, l, t) + kv_h * head_dim;
                        float dot = 0.0f;
                        for (int d = 0; d < head_dim; ++d) dot += qh[d] * kt[d];
                        scores[t] = dot * inv_sqrt_d;
                    }
                    ops::softmax(scores.data(), seq.pos + 1);

                    float* oh = attn_ctx.data() + h * head_dim;
                    std::fill(oh, oh + head_dim, 0.0f);
                    for (int t = 0; t <= seq.pos; ++t) {
                        const float* vt = kv_cache.v_ptr(seq.block_table, l, t) + kv_h * head_dim;
                        const float w = scores[t];
                        for (int d = 0; d < head_dim; ++d) oh[d] += w * vt[d];
                    }
                }

                ops::matvec_q8_0(attn_out.data(), lw.wo.data(), attn_ctx.data(), d_model, q_dim);
                for (int i = 0; i < d_model; ++i) x[i] += attn_out[i];

                ops::rmsnorm(x_norm.data(), x.data(), lw.ffn_norm_w.data(), d_model, rms_eps);
                ops::matvec_q8_0(gate.data(), lw.w_gate.data(), x_norm.data(), d_ff, d_model);
                ops::matvec_q8_0(up.data(),   lw.w_up.data(),   x_norm.data(), d_ff, d_model);
                for (int i = 0; i < d_ff; ++i) hidden[i] = ops::silu(gate[i]) * up[i];
                ops::matvec_q8_0(ffn_out.data(), lw.w_down.data(), hidden.data(), d_model, d_ff);
                for (int i = 0; i < d_model; ++i) x[i] += ffn_out[i];
            }

            if (seq.pos >= n_prompt - 1) {
                ops::rmsnorm(x_norm.data(), x.data(), out_norm_w.data(), d_model, rms_eps);
                ops::matvec_q8_0(logits.data(), embd_w.data(), x_norm.data(), vocab_size, d_model);
                int best_id = 0;
                float best_logit = logits[0];
                for (int i = 1; i < vocab_size; ++i) {
                    if (logits[i] > best_logit) {
                        best_logit = logits[i];
                        best_id = i;
                    }
                }
                seq.cur_token = best_id;
                seq.output += gguf.vocab[best_id];
            }
            seq.pos++;
        }
    }

    std::cout << "\n=== Results & Non-Contiguous BlockTables ===\n";
    for (auto& seq : seqs) {
        std::cout << "  " << seq.name << " | output: \"" << seq.output << "\" | BlockTable: ";
        for (int b : seq.block_table) std::cout << b << " ";
        std::cout << "\n";
    }
    std::cout << "  Remaining free blocks before cleanup: " << kv_cache.free_blocks() << " / " << num_blocks << "\n";

    // Free both sequences and verify zero leaks
    for (auto& seq : seqs) kv_cache.free_sequence(seq.block_table);
    std::cout << "  Remaining free blocks after cleanup:  " << kv_cache.free_blocks() << " / " << num_blocks << "\n";
    return 0;
}
