#pragma once
#include <cstdint>
#include <stdexcept>
#include <vector>

class PagedKVCache {
public:
    int n_layers;
    int kv_dim;
    int block_size;   // tokens per physical block
    int num_blocks;   // total physical blocks in the pool

    PagedKVCache(int n_layers_, int kv_dim_, int block_size_, int num_blocks_)
        : n_layers(n_layers_),
          kv_dim(kv_dim_),
          block_size(block_size_),
          num_blocks(num_blocks_) {
        const size_t total_floats = static_cast<size_t>(n_layers) * num_blocks * block_size * kv_dim;
        k_pool_.assign(total_floats, 0.0f);
        v_pool_.assign(total_floats, 0.0f);

        // Initialize O(1) free list (push in reverse or forward order)
        free_list_.reserve(num_blocks);
        for (int b = num_blocks - 1; b >= 0; --b) {
            free_list_.push_back(b);
        }
    }

    // Ensure a physical block is allocated for logical position `pos`
    void ensure_slot(int pos) {
        int logical_block = pos / block_size;
        while (static_cast<int>(block_table_.size()) <= logical_block) {
            if (free_list_.empty()) {
                throw std::runtime_error("PagedKVCache: out of physical blocks!");
            }
            int phys_block = free_list_.back();
            free_list_.pop_back();
            block_table_.push_back(phys_block);
        }
    }

    float* k_ptr(int layer, int pos) {
        return k_pool_.data() + offset(layer, pos);
    }

    float* v_ptr(int layer, int pos) {
        return v_pool_.data() + offset(layer, pos);
    }

    const std::vector<int>& block_table() const { return block_table_; }
    int free_blocks() const { return static_cast<int>(free_list_.size()); }

private:
    std::vector<float> k_pool_;
    std::vector<float> v_pool_;
    std::vector<int> free_list_;
    std::vector<int> block_table_;

    size_t offset(int layer, int pos) const {
        int logical_block = pos / block_size;
        int slot = pos % block_size;
        int phys_block = block_table_.at(logical_block);
        return ((static_cast<size_t>(layer) * num_blocks + phys_block) * block_size + slot) * kv_dim;
    }
};
