# cpuinfer

A zero-dependency, pure C++20 LLM inference engine running **Qwen3-0.6B (GGUF `Q8_0`)** on CPU with a PagedAttention-style KV cache.

Built from scratch with no PyTorch, no Python, and no `llama.cpp` bindings to study binary model parsing, block quantization, Transformer math, and paged KV-cache execution end-to-end.

## Key Specs

- **Model:** `Qwen3-0.6B-Q8_0.gguf` (28 layers, `d_model = 1024`, `d_ff = 3072`, `head_dim = 128`, 16 Q heads / 8 KV heads)
- **Attention:** 2:1 Grouped-Query Attention (GQA), per-head QK-Norm, NeoX split-half RoPE (`theta = 1,000,000`)
- **KV Cache:** `PagedKVCache` with O(1) free-list slab allocation and logical-to-physical `BlockTable` (`block_size = 4`, verified bit-for-bit logit parity against a flat contiguous cache)
- **Environment:** Windows 11, 8 GB RAM, MSYS2 `g++ 16.2.0 -std=c++20 -O2`

## Verified Output

Running `"The capital of France is"` with `block_size = 4`, `num_blocks = 8`:

| Step (`pos`) | Token ID | Logit | Token | Blocks Used | Free Blocks |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 4 | 12095 | `17.4006` | `" Paris"` | 2 | 6 |
| 5 | 13 | `19.1691` | `"."` | 2 | 6 |
| 6 | 576 | `16.9775` | `" The"` | 2 | 6 |
| 7 | 6722 | `18.2090` | `" capital"` | 2 | 6 |
| 8 | 315 | `19.9919` | `" of"` | **3** | **5** |
| 9 | 9625 | `16.6144` | `" France"` | 3 | 5 |

`Final BlockTable: 0 1 2` (dynamic allocation triggers cleanly when crossing the block boundary at `pos = 8`).

> **Current limitation:** Layer weights are currently streamed from disk per token (`gguf.read_q8_0`) rather than kept resident in RAM. Caching the 28 layers (~639 MB) and recording before/after TTFT and TPOT wall-clock benchmarks are next.

## Architecture

| File | Responsibility |
| :--- | :--- |
| `include/gguf.hpp` | GGUF v3 parser: metadata (`vocab[151936]`, `rope.freq_base`), 32-byte aligned tensor offsets, and `F32`/`Q8_0` streaming |
| `include/ops.hpp` | `fp16_to_fp32`, on-the-fly `matvec_q8_0` (34 bytes per 32 weights), `rmsnorm`, NeoX split-half `rope`, `softmax`, `silu` |
| `include/paged_kv.hpp` | O(1) free-list KV block pool + `BlockTable` mapping logical positions to physical block slots |
| `src/generate.cpp` | End-to-end 28-layer `Qwen3-0.6B` prefill + greedy decode loop |
| `src/test_paged_kv.cpp` | Unit test verifying dynamic block allocation and cross-block reads/writes |

## Quickstart

Place `Qwen3-0.6B-Q8_0.gguf` in `models/` (ignored by `.gitignore`), then compile and run with any C++20 compiler:

```powershell
# Unit test: PagedKVCache allocator & BlockTable
g++ -std=c++20 -O2 -Wall -Wextra -Iinclude src/test_paged_kv.cpp -o test_paged_kv.exe
.\test_paged_kv.exe

# End-to-end Qwen3-0.6B generation
g++ -std=c++20 -O2 -Wall -Wextra -Iinclude src/generate.cpp -o generate.exe
.\generate.exe models\Qwen3-0.6B-Q8_0.gguf
