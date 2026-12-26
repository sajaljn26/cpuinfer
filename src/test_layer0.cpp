#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>
#include "gguf.hpp"
#include "ops.hpp"

// Dequantize a single row (length = cols) from a Q8_0 matrix into float out[cols]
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

    // Exact Qwen3-0.6B dimensions from inspect_blk0
    constexpr int d_model    = 1024;
    constexpr int d_ff       = 3072;
    constexpr int head_dim   = 128;
    constexpr int n_heads    = 16;
    constexpr int n_kv_heads = 8;
    constexpr int q_dim      = n_heads * head_dim;     // 2048
    constexpr int kv_dim     = n_kv_heads * head_dim;  // 1024
    constexpr int kv_group   = n_heads / n_kv_heads;   // 2 (GQA 2:1)
    constexpr int vocab_size = 151936;
    constexpr float rms_eps  = 1e-6f;

    // 1. Load a real token embedding (token id = 151644 / or token 0)
    auto embd_w = gguf.read_q8_0("token_embd.weight", vocab_size, d_model);
    std::vector<float> x(d_model);
    dequantize_row_q8_0(x.data(), embd_w.data(), 0, d_model);
    embd_w.clear(); embd_w.shrink_to_fit(); // free ~160 MB immediately

    // 2. Load blk.0 weights
    auto attn_norm_w = gguf.read_f32("blk.0.attn_norm.weight", d_model);
    auto q_norm_w    = gguf.read_f32("blk.0.attn_q_norm.weight", head_dim);
    auto k_norm_w    = gguf.read_f32("blk.0.attn_k_norm.weight", head_dim);
    auto wq          = gguf.read_q8_0("blk.0.attn_q.weight", q_dim, d_model);
    auto wk          = gguf.read_q8_0("blk.0.attn_k.weight", kv_dim, d_model);
    auto wv          = gguf.read_q8_0("blk.0.attn_v.weight", kv_dim, d_model);
    auto wo          = gguf.read_q8_0("blk.0.attn_output.weight", d_model, q_dim);

    auto ffn_norm_w  = gguf.read_f32("blk.0.ffn_norm.weight", d_model);
    auto w_gate      = gguf.read_q8_0("blk.0.ffn_gate.weight", d_ff, d_model);
    auto w_up        = gguf.read_q8_0("blk.0.ffn_up.weight", d_ff, d_model);
    auto w_down      = gguf.read_q8_0("blk.0.ffn_down.weight", d_model, d_ff);

    // 3. Attention Block (single token at pos = 0)
    const int pos = 0;
    std::vector<float> x_norm(d_model);
    ops::rmsnorm(x_norm.data(), x.data(), attn_norm_w.data(), d_model, rms_eps);

    std::vector<float> q(q_dim), k(kv_dim), v(kv_dim);
    ops::matvec_q8_0(q.data(), wq.data(), x_norm.data(), q_dim, d_model);
    ops::matvec_q8_0(k.data(), wk.data(), x_norm.data(), kv_dim, d_model);
    ops::matvec_q8_0(v.data(), wv.data(), x_norm.data(), kv_dim, d_model);

    // Per-head QK-Norm + RoPE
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

    // 2:1 GQA Attention (for pos=0, softmax over 1 token is always 1.0, so head output == v[kv_h])
    std::vector<float> attn_ctx(q_dim);
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
    for (int h = 0; h < n_heads; ++h) {
        const int kv_h = h / kv_group;
        const float* qh = q.data() + h * head_dim;
        const float* kh = k.data() + kv_h * head_dim;
        const float* vh = v.data() + kv_h * head_dim;

        float score = 0.0f;
        for (int d = 0; d < head_dim; ++d) score += qh[d] * kh[d];
        score *= inv_sqrt_d;
        float weight = 1.0f; // softmax([score]) == 1.0
        ops::softmax(&weight, 1);

        float* oh = attn_ctx.data() + h * head_dim;
        for (int d = 0; d < head_dim; ++d) oh[d] = weight * vh[d];
    }

    std::vector<float> attn_out(d_model);
    ops::matvec_q8_0(attn_out.data(), wo.data(), attn_ctx.data(), d_model, q_dim);

    // Residual add 1
    for (int i = 0; i < d_model; ++i) x[i] += attn_out[i];

    // 4. SwiGLU FFN Block
    ops::rmsnorm(x_norm.data(), x.data(), ffn_norm_w.data(), d_model, rms_eps);
    std::vector<float> gate(d_ff), up(d_ff), hidden(d_ff), ffn_out(d_model);
    ops::matvec_q8_0(gate.data(), w_gate.data(), x_norm.data(), d_ff, d_model);
    ops::matvec_q8_0(up.data(),   w_up.data(),   x_norm.data(), d_ff, d_model);
    for (int i = 0; i < d_ff; ++i) hidden[i] = ops::silu(gate[i]) * up[i];
    ops::matvec_q8_0(ffn_out.data(), w_down.data(), hidden.data(), d_model, d_ff);

    // Residual add 2
    for (int i = 0; i < d_model; ++i) x[i] += ffn_out[i];

    std::cout << "=== Qwen3-0.6B Layer 0 Output (first 8 values of x[1024]) ===\n";
    for (int i = 0; i < 8; ++i) {
        std::cout << "  x[" << i << "] = " << x[i] << "\n";
    }
    return 0;
}
