# cpuinfer

A zero-dependency, pure C++20 LLM inference engine running **Qwen3-0.6B (GGUF `Q8_0`)** on CPU with a PagedAttention-style KV cache, integrated directly with [`paged-engine`](https://github.com/sajaljn26/paged-engine) as its serving control plane.

Built from scratch with no PyTorch, no Python, and no `llama.cpp` bindings to study binary model parsing, block quantization, Transformer math, paged KV-cache execution, Copy-on-Write prefix sharing, and continuous batching end-to-end.

## Control Plane vs. Data Plane

| Layer | Repository | Responsibility |
| :--- | :--- | :--- |
| **Control Plane** | [`paged-engine`](https://github.com/sajaljn26/paged-engine) | Owns `BlockPool` (`BlockId`, `free_list_`, `ref_counts_`, `cow_if_shared`), `Request`, and `Scheduler` (chunked prefill, continuous batching, LIFO preemption). Zero floats, zero model math. |
| **Data Plane** | `cpuinfer` (this repo) | Owns `Q8_0` weights (~639 MB), 28-layer `Qwen3-0.6B` forward pass, and raw `k_pool_` / `v_pool_` float arrays. |

## Single-Request Benchmark Results

**Prompt:** `"The capital of France is"` (5 prefill tokens, 5 generated tokens, `block_size = 4`, `num_blocks = 8`).
**Environment:** Windows 11, 8 GB RAM, MSYS2 `g++ 16.2.0 -std=c++20 -O2`.

| Mode | Preload | TTFT (5 tok) | TPOT | Throughput | KV Blocks | Slot Util |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Disk-Streamed Baseline | — | `2914.28 ms` | `516.81 ms/tok` | `1.93 tok/s` | `3 / 8` | `10 / 12` (2 wasted) |
| **RAM-Cached Weights** | `838.7 ms` | **`1194.99 ms`** | **`252.49 ms/tok`** | **`3.96 tok/s`** | `3 / 8` | `10 / 12` (2 wasted) |

- **2.44x** faster TTFT (`2914.28 ms` → `1194.99 ms`)
- **2.05x** faster TPOT & decode throughput (`516.81 ms/tok` → `252.49 ms/tok`, `1.93` → `3.96 tok/s`)
- Exact logit parity and identical block allocation across both modes

> **Honest limitation:** Single-threaded scalar `Q8_0` matvec with no SIMD (AVX2) or OpenMP yet. With weights cached in RAM (~639 MB), compute is now the bottleneck rather than disk I/O.

## Verified Output (`generate.cpp`)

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

## Multi-Sequence Serving & `paged-engine` Integration

### 1. Interleaved Non-Contiguous BlockTables (`multi_serve.cpp`)

Two concurrent requests stepped round-robin (`"The capital of France is"` vs. `"The capital of Japan is"`, `block_size = 4`, `pool = 12`):

```text
Req A | output: " Paris. The capital of" | BlockTable: 0 2 4
Req B | output: " Tokyo. The capital of" | BlockTable: 1 3 5
Remaining free blocks before cleanup: 6 / 12
Remaining free blocks after cleanup:  12 / 12
# Benchmark: disk-streamed baseline vs. RAM-cached weights
g++ -std=c++20 -O2 -Wall -Wextra -Iinclude src/generate.cpp -o generate.exe
.\generate.exe models\Qwen3-0.6B-Q8_0.gguf
.\generate.exe models\Qwen3-0.6B-Q8_0.gguf --cache
