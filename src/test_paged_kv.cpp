#include <iostream>
#include "paged_kv.hpp"

int main() {
    // Tiny test: 28 layers, kv_dim=1024, block_size=4 tokens/block, pool of 8 blocks
    PagedKVCache cache(28, 1024, 4, 8);

    std::cout << "Initial free blocks: " << cache.free_blocks() << "\n";

    // Simulate writing 10 tokens (needs ceil(10/4) = 3 physical blocks)
    for (int pos = 0; pos < 10; ++pos) {
        cache.ensure_slot(pos);
        cache.k_ptr(0, pos)[0] = static_cast<float>(pos * 10);
        cache.v_ptr(0, pos)[0] = static_cast<float>(pos * 100);
    }

    std::cout << "After 10 tokens -> free blocks: " << cache.free_blocks() << "\n";
    std::cout << "BlockTable (logical -> physical): ";
    for (int b : cache.block_table()) std::cout << b << " ";
    std::cout << "\n";

    // Verify reads match
    std::cout << "Check pos=0: K=" << cache.k_ptr(0, 0)[0] << " V=" << cache.v_ptr(0, 0)[0] << "\n";
    std::cout << "Check pos=4: K=" << cache.k_ptr(0, 4)[0] << " V=" << cache.v_ptr(0, 4)[0] << "\n";
    std::cout << "Check pos=9: K=" << cache.k_ptr(0, 9)[0] << " V=" << cache.v_ptr(0, 9)[0] << "\n";
    return 0;
}
