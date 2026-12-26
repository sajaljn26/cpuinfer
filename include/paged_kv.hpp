#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
#include "block_pool.hpp"

class PagedKVCache {
public:
    using BlockId = paged_engine::BlockId;

    int n_layers;
    int kv_dim;
    int block_size;
    int num_blocks;

    PagedKVCache(int n_layers_, int kv_dim_, int block_size_, int num_blocks_)
        : n_layers(n_layers_),
          kv_dim(kv_dim_),
          block_size(block_size_),
          num_blocks(num_blocks_),
          pool_(static_cast<std::size_t>(num_blocks_)) {
        const std::size_t total_floats =
            static_cast<std::size_t>(n_layers) * num_blocks * block_size * kv_dim;
        k_pool_.assign(total_floats, 0.0f);
        v_pool_.assign(total_floats, 0.0f);
    }

    // Share the first `num_shared_blocks` physical blocks from src -> dst with zero KV copy.
    void fork_prefix(const std::vector<BlockId>& src_table,
                     std::vector<BlockId>& dst_table,
                     std::size_t num_shared_blocks) {
        if (num_shared_blocks > src_table.size()) {
            throw std::out_of_range("fork_prefix: num_shared_blocks exceeds src_table size");
        }
        dst_table.clear();
        dst_table.reserve(num_shared_blocks);
        for (std::size_t i = 0; i < num_shared_blocks; ++i) {
            const BlockId id = src_table[i];
            pool_.retain(id);
            dst_table.push_back(id);
        }
    }

    // Ensure logical `pos` has a private, writable physical block (triggers CoW if shared).
    // Returns true if a Copy-on-Write copy actually occurred.
    bool prepare_write(std::vector<BlockId>& block_table, int pos) {
        const std::size_t logical_block = static_cast<std::size_t>(pos / block_size);
        while (block_table.size() <= logical_block) {
            block_table.push_back(pool_.allocate());
        }

        const BlockId current_id = block_table[logical_block];
        const auto res = pool_.cow_if_shared(current_id);
        if (res.copied) {
            copy_block_all_layers(res.old_block_id, res.block_id);
            block_table[logical_block] = res.block_id;
            return true;
        }
        return false;
    }

    // Drop all references held by a sequence; blocks only recycle when ref_count hits 0.
    void free_sequence(std::vector<BlockId>& block_table) noexcept {
        for (BlockId id : block_table) {
            pool_.release(id);
        }
        block_table.clear();
    }

    float* k_ptr(const std::vector<BlockId>& block_table, int layer, int pos) {
        return k_pool_.data() + offset(block_table, layer, pos);
    }

    float* v_ptr(const std::vector<BlockId>& block_table, int layer, int pos) {
        return v_pool_.data() + offset(block_table, layer, pos);
    }

    std::size_t free_blocks() const noexcept { return pool_.free_count(); }
    std::uint32_t ref_count(BlockId id) const noexcept { return pool_.ref_count(id); }

private:
    paged_engine::BlockPool pool_;
    std::vector<float> k_pool_;
    std::vector<float> v_pool_;

    void copy_block_all_layers(BlockId src_block, BlockId dst_block) noexcept {
        const std::size_t block_floats = static_cast<std::size_t>(block_size) * kv_dim;
        const std::size_t block_bytes = block_floats * sizeof(float);
        for (int l = 0; l < n_layers; ++l) {
            const std::size_t layer_base = static_cast<std::size_t>(l) * num_blocks * block_floats;
            const std::size_t src_off = layer_base + static_cast<std::size_t>(src_block) * block_floats;
            const std::size_t dst_off = layer_base + static_cast<std::size_t>(dst_block) * block_floats;
            std::memcpy(k_pool_.data() + dst_off, k_pool_.data() + src_off, block_bytes);
            std::memcpy(v_pool_.data() + dst_off, v_pool_.data() + src_off, block_bytes);
        }
    }

    std::size_t offset(const std::vector<BlockId>& block_table, int layer, int pos) const {
        const std::size_t logical_block = static_cast<std::size_t>(pos / block_size);
        const std::size_t slot = static_cast<std::size_t>(pos % block_size);
        const BlockId phys_block = block_table.at(logical_block);
        return ((static_cast<std::size_t>(layer) * num_blocks + phys_block) * block_size + slot) * kv_dim;
    }
};
