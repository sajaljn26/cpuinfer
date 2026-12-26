#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ops {

inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000)) << 16;
    uint32_t exp  = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x03FF;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            exp = 127 - 15 + 1;
            while ((mant & 0x0400) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FF;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000 | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline void rmsnorm(float* out, const float* x, const float* w, int size, float eps = 1e-6f) {
    float sum_sq = 0.0f;
    for (int i = 0; i < size; ++i) sum_sq += x[i] * x[i];
    float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(size) + eps);
    for (int i = 0; i < size; ++i) out[i] = x[i] * inv_rms * w[i];
}

inline void matvec_q8_0(float* out, const uint8_t* w_bytes, const float* x, int rows, int cols) {
    const int blocks_per_row = cols / 32;
    const size_t row_bytes = static_cast<size_t>(blocks_per_row) * 34;

    for (int r = 0; r < rows; ++r) {
        const uint8_t* row_ptr = w_bytes + static_cast<size_t>(r) * row_bytes;
        float row_sum = 0.0f;
        for (int b = 0; b < blocks_per_row; ++b) {
            const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 34;
            uint16_t raw_scale = 0;
            std::memcpy(&raw_scale, blk, sizeof(raw_scale));
            float scale = fp16_to_fp32(raw_scale);

            const int8_t* q = reinterpret_cast<const int8_t*>(blk + 2);
            const float* xb = x + b * 32;

            float block_dot = 0.0f;
            for (int k = 0; k < 32; ++k) block_dot += static_cast<float>(q[k]) * xb[k];
            row_sum += scale * block_dot;
        }
        out[r] = row_sum;
    }
}

// NeoX / Split-Half RoPE (used by Qwen2 / Qwen3)
inline void rope(float* vec, int head_dim, int pos, float theta_base = 1000000.0f) {
    const int half = head_dim / 2;
    for (int i = 0; i < half; ++i) {
        float freq = 1.0f / std::pow(theta_base, static_cast<float>(2 * i) / static_cast<float>(head_dim));
        float angle = static_cast<float>(pos) * freq;
        float c = std::cos(angle);
        float s = std::sin(angle);
        float x0 = vec[i];
        float x1 = vec[i + half];
        vec[i]        = x0 * c - x1 * s;
        vec[i + half] = x0 * s + x1 * c;
    }
}

inline void softmax(float* x, int size) {
    float max_val = x[0];
    for (int i = 1; i < size; ++i) if (x[i] > max_val) max_val = x[i];
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        x[i] = std::exp(x[i] - max_val);
        sum += x[i];
    }
    for (int i = 0; i < size; ++i) x[i] /= sum;
}

inline float silu(float z) {
    return z / (1.0f + std::exp(-z));
}

} // namespace ops
