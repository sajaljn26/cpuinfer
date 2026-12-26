#pragma once
#include <cstdint>
#include <stdexcept>
#include <vector>

class PagedKVCache {
public:
    int n_layers;
    int kv_dim;
    int block_size;
    int num_blocks;

    PagedKVCache(int n_layers_, int kv_dim_, int block_size_, int num_blocks_)
        : n_layers(n_layers_),
          kv_dim(kv_dim_),
          block_size(block_size_),
          num_blocks(num_blocks_) {
        const size_t total_floats = static_cast<size_t>(n_layers) * num_blocks * block_size * kv_dim;
        k_pool_.assign(total_floats, 0.0f);
        v_pool_.assign(total_floats, 0.0f);

        free_list_.reserve(num_blocks);
        for (int b = num_blocks - 1; b >= 0; --b) {
            free_list_.push_back(b);
        }
    }

    // Ensure a physical block is allocated for logical position `pos` in a sequence's own block_table
    void ensure_slot(std::vector<int>& block_table, int pos) {
        int logical_block = pos / block_size;
        while (static_cast<int>(block_table.size()) <= logical_block) {
            if (free_list_.empty()) {
                throw std::runtime_error("PagedKVCache: out of physical blocks!");
            }
            int phys_block = free_list_.back();
            free_list_.pop_back();
            block_table.push_back(phys_block);
        }
    }

    // Release all physical blocks owned by a finished sequence back to the free list (O(blocks))
    void free_sequence(std::vector<int>& block_table) {
        while (!block_table.empty()) {
            free_list_.push_back(block_table.back());
            block_table.pop_back();
        }
    }

    float* k_ptr(const std::vector<int>& block_table, int layer, int pos) {
        return k_pool_.data() + offset(block_table, layer, pos);
    }

    float* v_ptr(const std::vector<int>& block_table, int layer, int pos) {
        return v_pool_.data() + offset(block_table, layer, pos);
    }

    int free_blocks() const { return static_cast<int>(free_list_.size()); }

private:
    std::vector<float> k_pool_;
    std::vector<float> v_pool_;
    std::vector<int> free_list_;

    size_t offset(const std::vector<int>& block_table, int layer, int pos) const {
        int logical_block = pos / block_size;
        int slot = pos % block_size;
        int phys_block = block_table.at(logical_block);
        return ((static_cast<size_t>(layer) * num_blocks + phys_block) * block_size + slot) * kv_dim;
    }
};
