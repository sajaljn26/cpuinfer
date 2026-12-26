#include <iostream>
#include <string>
#include <vector>
#include <algorithm>
#include "gguf.hpp"

int main(int argc, char** argv) {
    const std::string path = (argc > 1) ? argv[1] : "models/Qwen3-0.6B-Q8_0.gguf";
    GGUFFile gguf;
    if (!gguf.open(path)) {
        std::cerr << "Failed to open GGUF: " << path << "\n";
        return 1;
    }

    std::vector<std::string> names;
    for (const auto& [name, info] : gguf.tensors) {
        if (name == "token_embd.weight" || name == "output_norm.weight" || name.rfind("blk.0.", 0) == 0) {
            names.push_back(name);
        }
    }
    std::sort(names.begin(), names.end());

    std::cout << "=== Qwen3-0.6B Layer 0 & Global Tensors ===\n";
    for (const auto& name : names) {
        const auto& info = gguf.tensors.at(name);
        std::cout << "  " << name << "  shape=[";
        for (size_t i = 0; i < info.dims.size(); ++i) {
            std::cout << info.dims[i] << (i + 1 < info.dims.size() ? ", " : "");
        }
        std::cout << "]  type=" << info.type << "\n";
    }
    return 0;
}
