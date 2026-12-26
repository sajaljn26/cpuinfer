#include <iostream>
#include <vector>
#include "gguf.hpp"
#include "ops.hpp"

int main(int argc, char** argv) {
    const std::string path = (argc > 1) ? argv[1] : "models/Qwen3-0.6B-Q8_0.gguf";
    GGUFFile gguf;
    if (!gguf.open(path)) {
        std::cerr << "Failed to open GGUF: " << path << "\n";
        return 1;
    }

    std::cout << "=== Loaded GGUF via header library ===\n";
    std::cout << "Version:    " << gguf.version << "\n";
    std::cout << "Tensors:    " << gguf.tensors.size() << "\n";
    std::cout << "data_start: " << gguf.data_start << "\n";

    // Quick sanity check on layer 27
    auto norm_w = gguf.read_f32("blk.27.ffn_norm.weight", 1024);
    auto up_w   = gguf.read_q8_0("blk.27.ffn_up.weight", 3072, 1024);

    std::vector<float> x(1024, 0.01f), x_norm(1024), out(3072);
    ops::rmsnorm(x_norm.data(), x.data(), norm_w.data(), 1024);
    ops::matvec_q8_0(out.data(), up_w.data(), x_norm.data(), 3072, 1024);

    std::cout << "Sanity check out[0] = " << out[0] << " (expected ~2.45118)\n";
    return 0;
}
