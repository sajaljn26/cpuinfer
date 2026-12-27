#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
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
        for (int k = 0; k < 32; ++k) {
            out[b * 32 + k] = scale * static_cast<float>(q[k]);
        }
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

int main(int argc, char** argv) {
    using Clock = std::chrono::steady_clock;
    auto ms_since = [](Clock::time_point start, Clock::time_point end) {
        return std::chrono::duration<double, std::milli>(end - start).count();
    };

    const std::string path = (argc > 1) ? argv[1] : "models/Qwen3-0.6B-Q8_0.gguf";
    const bool cache_weights = (argc > 2 && std::string(argv[2]) == "--cache");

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
    constexpr int num_blocks = 8;
    constexpr float rms_eps  = 1e-6f;
    const float inv_sqrt_d   = 1.0f / std::sqrt(static_cast<float>(head_dim));

    const std::string sp = "\xC4\xA0";
    std::vector<int> prompt_ids = {
        find_token(gguf.vocab, "The"),
        find_token(gguf.vocab, sp + "capital"),
        find_token(gguf.vocab, sp + "of"),
        find_token(gguf.vocab, sp + "France"),
        find_token(gguf.vocab, sp + "is")
    };

    auto embd_w = gguf.read_q8_0("token_embd.weight", vocab_size, d_model);
    auto out_norm_w = gguf.read_f32("output_norm.weight", d_model);

    // Optional: preload all 28 layers into RAM (~639 MB total)
    std::vector<LayerWeights> layers;
    double load_ms = 0.0;
    if (cache_weights) {
        auto t0 = Clock::now();
        layers.resize(n_layers);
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
        load_ms = ms_since(t0, Clock::now());
    }

    PagedKVCache kv_cache(n_layers, kv_dim, block_size, num_blocks);

    std::vector<float> x(d_model), x_norm(d_model), q(q_dim), attn_ctx(q_dim), attn_out(d_model);
    std::vector<float> gate(d_ff), up(d_ff), hidden(d_ff), ffn_out(d_model);
    std::vector<float> scores(block_size * num_blocks), logits(vocab_size);

    const int n_prompt = static_cast<int>(prompt_ids.size());
    const int n_gen = 5;
    const int total_tokens = n_prompt + n_gen;
    int token = prompt_ids[0];

    auto t_start = Clock::now();
    Clock::time_point t_first_token;
    double decode_total_ms = 0.0;
    int decode_steps = 0;

    std::cout << "=== Mode: " << (cache_weights ? "RAM-Cached Weights" : "Disk-Streamed Baseline")
              << " (block_size=" << block_size << ") ===\n";
    if (cache_weights) {
        std::cout << "  Weight preload time: " << std::fixed << std::setprecision(1) << load_ms << " ms\n";
    }

    for (int pos = 0; pos < total_tokens; ++pos) {
        auto step_start = Clock::now();
        if (pos < n_prompt) token = prompt_ids[pos];
        kv_cache.ensure_slot(pos);

        dequantize_row_q8_0(x.data(), embd_w.data(), token, d_model);

        for (int l = 0; l < n_layers; ++l) {
            LayerWeights tmp;
            const LayerWeights* lw = nullptr;
            if (cache_weights) {
                lw = &layers[l];
            } else {
                const std::string p = "blk." + std::to_string(l) + ".";
                tmp.attn_norm_w = gguf.read_f32(p + "attn_norm.weight", d_model);
                tmp.q_norm_w    = gguf.read_f32(p + "attn_q_norm.weight", head_dim);
                tmp.k_norm_w    = gguf.read_f32(p + "attn_k_norm.weight", head_dim);
                tmp.wq          = gguf.read_q8_0(p + "attn_q.weight", q_dim, d_model);
                tmp.wk          = gguf.read_q8_0(p + "attn_k.weight", kv_dim, d_model);
                tmp.wv          = gguf.read_q8_0(p + "attn_v.weight", kv_dim, d_model);
                tmp.wo          = gguf.read_q8_0(p + "attn_output.weight", d_model, q_dim);
                tmp.ffn_norm_w  = gguf.read_f32(p + "ffn_norm.weight", d_model);
                tmp.w_gate      = gguf.read_q8_0(p + "ffn_gate.weight", d_ff, d_model);
                tmp.w_up        = gguf.read_q8_0(p + "ffn_up.weight", d_ff, d_model);
                tmp.w_down      = gguf.read_q8_0(p + "ffn_down.weight", d_model, d_ff);
                lw = &tmp;
            }

            ops::rmsnorm(x_norm.data(), x.data(), lw->attn_norm_w.data(), d_model, rms_eps);
            float* k_slot = kv_cache.k_ptr(l, pos);
            float* v_slot = kv_cache.v_ptr(l, pos);

            ops::matvec_q8_0(q.data(), lw->wq.data(), x_norm.data(), q_dim, d_model);
            ops::matvec_q8_0(k_slot,   lw->wk.data(), x_norm.data(), kv_dim, d_model);
            ops::matvec_q8_0(v_slot,   lw->wv.data(), x_norm.data(), kv_dim, d_model);

            for (int h = 0; h < n_heads; ++h) {
                float* qh = q.data() + h * head_dim;
                ops::rmsnorm(qh, qh, lw->q_norm_w.data(), head_dim, rms_eps);
                ops::rope(qh, head_dim, pos, gguf.rope_freq_base);
            }
            for (int h = 0; h < n_kv_heads; ++h) {
                float* kh = k_slot + h * head_dim;
                ops::rmsnorm(kh, kh, lw->k_norm_w.data(), head_dim, rms_eps);
                ops::rope(kh, head_dim, pos, gguf.rope_freq_base);
            }

            for (int h = 0; h < n_heads; ++h) {
                const int kv_h = h / kv_group;
                const float* qh = q.data() + h * head_dim;
                for (int t = 0; t <= pos; ++t) {
                    const float* kt = kv_cache.k_ptr(l, t) + kv_h * head_dim;
                    float dot = 0.0f;
                    for (int d = 0; d < head_dim; ++d) dot += qh[d] * kt[d];
                    scores[t] = dot * inv_sqrt_d;
                }
                ops::softmax(scores.data(), pos + 1);

                float* oh = attn_ctx.data() + h * head_dim;
                std::fill(oh, oh + head_dim, 0.0f);
                for (int t = 0; t <= pos; ++t) {
                    const float* vt = kv_cache.v_ptr(l, t) + kv_h * head_dim;
                    const float w = scores[t];
                    for (int d = 0; d < head_dim; ++d) oh[d] += w * vt[d];
                }
            }

            ops::matvec_q8_0(attn_out.data(), lw->wo.data(), attn_ctx.data(), d_model, q_dim);
            for (int i = 0; i < d_model; ++i) x[i] += attn_out[i];

            ops::rmsnorm(x_norm.data(), x.data(), lw->ffn_norm_w.data(), d_model, rms_eps);
            ops::matvec_q8_0(gate.data(), lw->w_gate.data(), x_norm.data(), d_ff, d_model);
            ops::matvec_q8_0(up.data(),   lw->w_up.data(),   x_norm.data(), d_ff, d_model);
            for (int i = 0; i < d_ff; ++i) hidden[i] = ops::silu(gate[i]) * up[i];
            ops::matvec_q8_0(ffn_out.data(), lw->w_down.data(), hidden.data(), d_model, d_ff);
            for (int i = 0; i < d_model; ++i) x[i] += ffn_out[i];
        }

        if (pos >= n_prompt - 1) {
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

            auto step_end = Clock::now();
            if (pos == n_prompt - 1) {
                t_first_token = step_end;
            } else {
                decode_total_ms += ms_since(step_start, step_end);
                decode_steps++;
            }

            std::cout << "  pos=" << pos << " -> id=" << best_id
                      << "  logit=" << best_logit << "  token=\"" << gguf.vocab[best_id] << "\""
                      << "  [blocks=" << kv_cache.block_table().size()
                      << ", free=" << kv_cache.free_blocks() << "]\n";
            token = best_id;
        }
    }

    const double ttft_ms = ms_since(t_start, t_first_token);
    const double tpot_ms = (decode_steps > 0) ? (decode_total_ms / decode_steps) : 0.0;
    const double tok_per_sec = (tpot_ms > 0.0) ? (1000.0 / tpot_ms) : 0.0;
    const int used_blocks = static_cast<int>(kv_cache.block_table().size());
    const int allocated_slots = used_blocks * block_size;
    const int wasted_slots = allocated_slots - total_tokens;

    std::cout << std::fixed << std::setprecision(2)
              << "\n=== Benchmark Summary ===\n"
              << "  TTFT (prefill, 5 tokens): " << ttft_ms << " ms\n"
              << "  TPOT (avg decode step):   " << tpot_ms << " ms/tok\n"
              << "  Decode throughput:        " << tok_per_sec << " tok/s\n"
              << "  KV blocks used:           " << used_blocks << " / " << num_blocks << "\n"
              << "  KV slot utilization:      " << total_tokens << " / " << allocated_slots
              << " (wasted: " << wasted_slots << " slots)\n";
    return 0;
}
