#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>
#include "gguf.hpp"
#include "ops.hpp"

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
    constexpr int q_dim      = n_heads * head_dim;     // 2048
    constexpr int kv_dim     = n_kv_heads * head_dim;  // 1024
    constexpr int kv_group   = n_heads / n_kv_heads;   // 2
    constexpr int vocab_size = 151936;
    constexpr float rms_eps  = 1e-6f;
    constexpr int pos        = 0;

    // 1. Load token embedding for token_id = 0
    auto embd_w = gguf.read_q8_0("token_embd.weight", vocab_size, d_model);
    std::vector<float> x(d_model);
    dequantize_row_q8_0(x.data(), embd_w.data(), 0, d_model);

    // Scratch buffers reused across all 28 layers
    std::vector<float> x_norm(d_model), q(q_dim), k(kv_dim), v(kv_dim);
    std::vector<float> attn_ctx(q_dim), attn_out(d_model);
    std::vector<float> gate(d_ff), up(d_ff), hidden(d_ff), ffn_out(d_model);

    // 2. Forward pass through all 28 layers (blk.0 .. blk.27)
    for (int l = 0; l < n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";

        auto attn_norm_w = gguf.read_f32(p + "attn_norm.weight", d_model);
        auto q_norm_w    = gguf.read_f32(p + "attn_q_norm.weight", head_dim);
        auto k_norm_w    = gguf.read_f32(p + "attn_k_norm.weight", head_dim);
        auto wq          = gguf.read_q8_0(p + "attn_q.weight", q_dim, d_model);
        auto wk          = gguf.read_q8_0(p + "attn_k.weight", kv_dim, d_model);
        auto wv          = gguf.read_q8_0(p + "attn_v.weight", kv_dim, d_model);
        auto wo          = gguf.read_q8_0(p + "attn_output.weight", d_model, q_dim);

        auto ffn_norm_w  = gguf.read_f32(p + "ffn_norm.weight", d_model);
        auto w_gate      = gguf.read_q8_0(p + "ffn_gate.weight", d_ff, d_model);
        auto w_up        = gguf.read_q8_0(p + "ffn_up.weight", d_ff, d_model);
        auto w_down      = gguf.read_q8_0(p + "ffn_down.weight", d_model, d_ff);

        // Attention block
        ops::rmsnorm(x_norm.data(), x.data(), attn_norm_w.data(), d_model, rms_eps);
        ops::matvec_q8_0(q.data(), wq.data(), x_norm.data(), q_dim, d_model);
        ops::matvec_q8_0(k.data(), wk.data(), x_norm.data(), kv_dim, d_model);
        ops::matvec_q8_0(v.data(), wv.data(), x_norm.data(), kv_dim, d_model);

        for (int h = 0; h < n_heads; ++h) {
            float* qh = q.data() + h * head_dim;
            ops::rmsnorm(qh, qh, q_norm_w.data(), head_dim, rms_eps);
            ops::rope(qh, head_dim, pos);
        }
        for (int h = 0; h < n_kv_heads; ++h) {
            float* kh = k.data() + h * head_dim;
            ops::rmsnorm(kh, kh, k_norm_w.data(), head_dim, rms_eps);
            ops::rope(kh, head_dim, pos);
        }

        // Single-token GQA (pos = 0 -> softmax over 1 token is always 1.0)
        for (int h = 0; h < n_heads; ++h) {
            const int kv_h = h / kv_group;
            const float* vh = v.data() + kv_h * head_dim;
            float* oh = attn_ctx.data() + h * head_dim;
            for (int d = 0; d < head_dim; ++d) oh[d] = vh[d];
        }

        ops::matvec_q8_0(attn_out.data(), wo.data(), attn_ctx.data(), d_model, q_dim);
        for (int i = 0; i < d_model; ++i) x[i] += attn_out[i];

        // SwiGLU FFN block
        ops::rmsnorm(x_norm.data(), x.data(), ffn_norm_w.data(), d_model, rms_eps);
        ops::matvec_q8_0(gate.data(), w_gate.data(), x_norm.data(), d_ff, d_model);
        ops::matvec_q8_0(up.data(),   w_up.data(),   x_norm.data(), d_ff, d_model);
        for (int i = 0; i < d_ff; ++i) hidden[i] = ops::silu(gate[i]) * up[i];
        ops::matvec_q8_0(ffn_out.data(), w_down.data(), hidden.data(), d_model, d_ff);
        for (int i = 0; i < d_model; ++i) x[i] += ffn_out[i];
    }

    // 3. Final RMSNorm + tied LM head (token_embd.weight)
    auto out_norm_w = gguf.read_f32("output_norm.weight", d_model);
    ops::rmsnorm(x_norm.data(), x.data(), out_norm_w.data(), d_model, rms_eps);

    std::vector<float> logits(vocab_size);
    ops::matvec_q8_0(logits.data(), embd_w.data(), x_norm.data(), vocab_size, d_model);

    // 4. Find Top-5 predicted next token IDs
    std::vector<std::pair<float, int>> top;
    top.reserve(vocab_size);
    for (int i = 0; i < vocab_size; ++i) top.emplace_back(logits[i], i);
    std::partial_sort(top.begin(), top.begin() + 5, top.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });

    std::cout << "=== Qwen3-0.6B Full 28-Layer Forward Pass Complete ===\n";
    std::cout << "Top-5 predicted next token IDs (given token 0 at pos 0):\n";
    for (int i = 0; i < 5; ++i) {
        std::cout << "  #" << (i + 1) << "  token_id=" << top[i].second
                  << "  logit=" << top[i].first << "\n";
    }
    return 0;
}
