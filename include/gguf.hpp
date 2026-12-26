#pragma once
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0;      // 0=F32, 1=F16, 8=Q8_0
    uint64_t offset = 0;    // relative to data_start
};

class GGUFFile {
public:
    uint32_t version = 0;
    uint64_t tensor_count = 0;
    uint64_t metadata_kv_count = 0;
    uint64_t data_start = 0;
    float rope_freq_base = 1000000.0f;
    std::vector<std::string> vocab;
    std::unordered_map<std::string, TensorInfo> tensors;

    bool open(const std::string& path) {
        file_.open(path, std::ios::binary);
        if (!file_) return false;

        char magic[4]{};
        file_.read(magic, 4);
        if (std::memcmp(magic, "GGUF", 4) != 0) return false;

        file_.read(reinterpret_cast<char*>(&version), sizeof(version));
        file_.read(reinterpret_cast<char*>(&tensor_count), sizeof(tensor_count));
        file_.read(reinterpret_cast<char*>(&metadata_kv_count), sizeof(metadata_kv_count));

        // Parse metadata (capture vocab & rope.freq_base, skip everything else)
        for (uint64_t i = 0; i < metadata_kv_count; ++i) {
            std::string key = read_string();
            uint32_t type = 0;
            file_.read(reinterpret_cast<char*>(&type), sizeof(type));

            if (key == "tokenizer.ggml.tokens" && type == 9) {
                uint32_t elem_type = 0;
                uint64_t count = 0;
                file_.read(reinterpret_cast<char*>(&elem_type), sizeof(elem_type));
                file_.read(reinterpret_cast<char*>(&count), sizeof(count));
                vocab.reserve(static_cast<size_t>(count));
                for (uint64_t j = 0; j < count; ++j) {
                    vocab.push_back(read_string());
                }
            } else if (key == "qwen3.rope.freq_base" && type == 6) {
                file_.read(reinterpret_cast<char*>(&rope_freq_base), sizeof(rope_freq_base));
            } else {
                skip_value(type);
            }
        }

        // Index all tensors by name
        tensors.reserve(static_cast<size_t>(tensor_count));
        for (uint64_t i = 0; i < tensor_count; ++i) {
            TensorInfo info;
            info.name = read_string();
            uint32_t n_dims = 0;
            file_.read(reinterpret_cast<char*>(&n_dims), sizeof(n_dims));
            info.dims.resize(n_dims);
            for (uint32_t d = 0; d < n_dims; ++d) {
                file_.read(reinterpret_cast<char*>(&info.dims[d]), sizeof(uint64_t));
            }
            file_.read(reinterpret_cast<char*>(&info.type), sizeof(info.type));
            file_.read(reinterpret_cast<char*>(&info.offset), sizeof(info.offset));
            tensors[info.name] = std::move(info);
        }

        uint64_t pos = static_cast<uint64_t>(file_.tellg());
        data_start = (pos + 31) / 32 * 32;
        return true;
    }

    const TensorInfo* find(const std::string& name) const {
        auto it = tensors.find(name);
        return (it != tensors.end()) ? &it->second : nullptr;
    }

    std::vector<float> read_f32(const std::string& name, size_t count) {
        const TensorInfo* info = find(name);
        if (!info) return {};
        std::vector<float> buf(count);
        file_.seekg(static_cast<std::streamoff>(data_start + info->offset), std::ios::beg);
        file_.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(count * sizeof(float)));
        return buf;
    }

    std::vector<uint8_t> read_q8_0(const std::string& name, int rows, int cols) {
        const TensorInfo* info = find(name);
        if (!info) return {};
        size_t n_bytes = static_cast<size_t>(rows) * (cols / 32) * 34;
        std::vector<uint8_t> buf(n_bytes);
        file_.seekg(static_cast<std::streamoff>(data_start + info->offset), std::ios::beg);
        file_.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(n_bytes));
        return buf;
    }

private:
    std::ifstream file_;

    std::string read_string() {
        uint64_t len = 0;
        file_.read(reinterpret_cast<char*>(&len), sizeof(len));
        std::string s(len, '\0');
        file_.read(s.data(), static_cast<std::streamsize>(len));
        return s;
    }

    void skip_value(uint32_t type) {
        switch (type) {
            case 0: case 1: case 7:    file_.seekg(1, std::ios::cur); break;
            case 2: case 3:            file_.seekg(2, std::ios::cur); break;
            case 4: case 5: case 6:    file_.seekg(4, std::ios::cur); break;
            case 10: case 11: case 12: file_.seekg(8, std::ios::cur); break;
            case 8: (void)read_string(); break;
            case 9: {
                uint32_t elem_type = 0;
                uint64_t count = 0;
                file_.read(reinterpret_cast<char*>(&elem_type), sizeof(elem_type));
                file_.read(reinterpret_cast<char*>(&count), sizeof(count));
                for (uint64_t i = 0; i < count; ++i) skip_value(elem_type);
                break;
            }
            default:
                std::cerr << "Unknown GGUF type: " << type << "\n";
                std::exit(1);
        }
    }
};
