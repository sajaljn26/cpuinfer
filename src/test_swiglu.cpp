#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

std::string read_string(std::ifstream& f) {
    uint64_t len = 0;
    f.read(reinterpret_cast<char*>(&len), sizeof(len));
    std::string s(len, '\0');
    f.read(s.data(), static_cast<std::streamsize>(len));
    return s;
}

void skip_value(std::ifstream& f, uint32_t type) {
    switch (type) {
        case 0: case 1: case 7:    f.seekg(1, std::ios::cur); break;
        case 2: case 3:            f.seekg(2, std::ios::cur); break;
        case 4: case 5: case 6:    f.seekg(4, std::ios::cur); break;
        case 10: case 11: case 12: f.seekg(8, std::ios::cur); break;
        case 8: (void)read_string(f); break;
        case 9: {
            uint32_t elem_type = 0;
            uint64_t count = 0;
            f.read(reinterpret_cast<char*>(&elem_type), sizeof(elem_type));
            f.read(reinterpret_cast<char*>(&count), sizeof(count));
            for (uint64_t i = 0; i < count; ++i) skip_value(f, elem_type);
            break;
        }
        default:
            std::cerr << "Unknown GGUF type: " << type << "\n";
            std::exit(1);
    }
}

float fp16_to_fp32(uint16_t h) {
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

void rmsnorm(float* out, const float* x, const float* w, int size, float eps = 1e-6f) {
    float sum_sq = 0.0f;
    for (int i = 0; i < size; ++i) sum_sq += x[i] * x[i];
    float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(size) + eps);
    for (int i = 0; i < size; ++i) out[i] = x[i] * inv_rms * w[i];
}

void matvec_q8_0(float* out, const uint8_t* w_bytes, const float* x, int rows, int cols) {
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

float silu(float z) {
    return z / (1.0f + std::exp(-z));
}

int main(int argc, char** argv) {
    const std::string path = (argc > 1) ? argv[1] : "models/Qwen3-0.6B-Q8_0.gguf";
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::cerr << "Failed to open: " << path << "\n"; return 1; }

    char magic[4]{};
    uint32_t version = 0;
    uint64_t tensor_count = 0, metadata_kv_count = 0;
    f.read(magic, 4);
    f.read(reinterpret_cast<char*>(&version), sizeof(version));
    f.read(reinterpret_cast<char*>(&tensor_count), sizeof(tensor_count));
    f.read(reinterpret_cast<char*>(&metadata_kv_count), sizeof(metadata_kv_count));

    for (uint64_t i = 0; i < metadata_kv_count; ++i) {
        (void)read_string(f);
        uint32_t type = 0;
        f.read(reinterpret_cast<char*>(&type), sizeof(type));
        skip_value(f, type);
    }

    uint64_t norm_off = 0, gate_off = 0, up_off = 0, down_off = 0;
    for (uint64_t i = 0; i < tensor_count; ++i) {
        std::string name = read_string(f);
        uint32_t n_dims = 0;
        f.read(reinterpret_cast<char*>(&n_dims), sizeof(n_dims));
        for (uint32_t d = 0; d < n_dims; ++d) { uint64_t dim = 0; f.read(reinterpret_cast<char*>(&dim), sizeof(dim)); }
        uint32_t ttype = 0;
        uint64_t offset = 0;
        f.read(reinterpret_cast<char*>(&ttype), sizeof(ttype));
        f.read(reinterpret_cast<char*>(&offset), sizeof(offset));

        if (name == "blk.27.ffn_norm.weight") norm_off = offset;
        if (name == "blk.27.ffn_gate.weight") gate_off = offset;
        if (name == "blk.27.ffn_up.weight")   up_off   = offset;
        if (name == "blk.27.ffn_down.weight") down_off = offset;
    }

    uint64_t pos = static_cast<uint64_t>(f.tellg());
    uint64_t data_start = (pos + 31) / 32 * 32;

    const int d_model = 1024;
    const int d_ff    = 3072;

    auto read_q8 = [&](uint64_t off, int rows, int cols) {
        size_t n_bytes = static_cast<size_t>(rows) * (cols / 32) * 34;
        std::vector<uint8_t> buf(n_bytes);
        f.seekg(static_cast<std::streamoff>(data_start + off), std::ios::beg);
        f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(n_bytes));
        return buf;
    };

    std::vector<float> norm_w(d_model);
    f.seekg(static_cast<std::streamoff>(data_start + norm_off), std::ios::beg);
    f.read(reinterpret_cast<char*>(norm_w.data()), static_cast<std::streamsize>(d_model * sizeof(float)));

    auto gate_w = read_q8(gate_off, d_ff, d_model);    // [3072 x 1024]
    auto up_w   = read_q8(up_off,   d_ff, d_model);    // [3072 x 1024]
    auto down_w = read_q8(down_off, d_model, d_ff);    // [1024 x 3072]

    std::vector<float> x(d_model, 0.01f);
    std::vector<float> x_norm(d_model);
    std::vector<float> gate(d_ff), up(d_ff), hidden(d_ff), ffn_out(d_model), x_new(d_model);

    // 1. Pre-Norm
    rmsnorm(x_norm.data(), x.data(), norm_w.data(), d_model);
    // 2. Parallel Gate & Up projections
    matvec_q8_0(gate.data(), gate_w.data(), x_norm.data(), d_ff, d_model);
    matvec_q8_0(up.data(),   up_w.data(),   x_norm.data(), d_ff, d_model);
    // 3. SiLU(gate) * up
    for (int i = 0; i < d_ff; ++i) hidden[i] = silu(gate[i]) * up[i];
    // 4. Down projection
    matvec_q8_0(ffn_out.data(), down_w.data(), hidden.data(), d_model, d_ff);
    // 5. Residual connection
    for (int i = 0; i < d_model; ++i) x_new[i] = x[i] + ffn_out[i];

    std::cout << "=== SwiGLU FFN on real blk.27 weights (first 5 values) ===\n";
    for (int i = 0; i < 5; ++i) {
        std::cout << "  [" << i << "] gate=" << gate[i]
                  << "  up=" << up[i]
                  << "  hidden=" << hidden[i] << "\n";
    }
    std::cout << "\n=== After W_down + Residual (first 5 values) ===\n";
    for (int i = 0; i < 5; ++i) {
        std::cout << "  [" << i << "] x=" << x[i]
                  << "  ffn_out=" << ffn_out[i]
                  << "  x_new=" << x_new[i] << "\n";
    }
    return 0;
}
