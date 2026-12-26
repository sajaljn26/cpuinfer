#include <cmath>
#include <iostream>
#include <vector>

// 1. RoPE: rotate each pair (x[2i], x[2i+1]) by angle = pos / pow(theta_base, 2i / head_dim)
void rope(std::vector<float>& vec, int pos, float theta_base = 10000.0f) {
    const int head_dim = static_cast<int>(vec.size());
    for (int i = 0; i < head_dim; i += 2) {
        float freq = 1.0f / std::pow(theta_base, static_cast<float>(i) / static_cast<float>(head_dim));
        float angle = static_cast<float>(pos) * freq;
        float c = std::cos(angle);
        float s = std::sin(angle);

        float x0 = vec[i];
        float x1 = vec[i + 1];
        vec[i]     = x0 * c - x1 * s;
        vec[i + 1] = x0 * s + x1 * c;
    }
}

// 2. Numerically stable Softmax: subtracts max before exp() so values never overflow
void softmax(std::vector<float>& x) {
    float max_val = x[0];
    for (float v : x) if (v > max_val) max_val = v;

    float sum = 0.0f;
    for (float& v : x) {
        v = std::exp(v - max_val);
        sum += v;
    }
    for (float& v : x) v /= sum;
}

int main() {
    const int head_dim = 4;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    // Tiny KV cache for 3 tokens (positions 0, 1, 2)
    std::vector<std::vector<float>> k_cache = {
        {1.0f, 0.0f, 1.0f, 0.0f}, // token 0
        {0.0f, 1.0f, 0.0f, 1.0f}, // token 1
        {1.0f, 1.0f, 0.0f, 0.0f}, // token 2 (current)
    };
    std::vector<std::vector<float>> v_cache = {
        {10.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 20.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 30.0f, 0.0f},
    };

    // Apply RoPE to each cached K using its own position (0, 1, 2)
    for (int t = 0; t < 3; ++t) {
        rope(k_cache[t], t);
    }

    // Current query Q at position 2
    std::vector<float> q = {1.0f, 1.0f, 0.0f, 0.0f};
    rope(q, 2);

    std::cout << "=== Rotated Q (pos=2) ===\n";
    for (float v : q) std::cout << v << "  ";
    std::cout << "\n";

    // Compute scaled dot-product scores: Q . K[t] / sqrt(head_dim)
    std::vector<float> scores(3, 0.0f);
    for (int t = 0; t < 3; ++t) {
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) dot += q[d] * k_cache[t][d];
        scores[t] = dot * scale;
    }

    softmax(scores);

    std::cout << "\n=== Attention Weights (should sum to 1.0) ===\n";
    float w_sum = 0.0f;
    for (int t = 0; t < 3; ++t) {
        std::cout << "  token " << t << ": " << scores[t] << "\n";
        w_sum += scores[t];
    }
    std::cout << "  sum = " << w_sum << "\n";

    // Weighted sum of V[t]
    std::vector<float> out(head_dim, 0.0f);
    for (int t = 0; t < 3; ++t) {
        for (int d = 0; d < head_dim; ++d) {
            out[d] += scores[t] * v_cache[t][d];
        }
    }

    std::cout << "\n=== Attention Output ===\n";
    for (float v : out) std::cout << v << "  ";
    std::cout << "\n";
    return 0;
}
