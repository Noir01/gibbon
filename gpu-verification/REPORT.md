# Independent Verification of Gibbon GPU Backend PRs (#5–#16, #18–#19)

Independent clean-checkout rebuild and benchmark verification on **Triton** (AMD Threadripper PRO 7965WX 24-core / 48-thread CPU, 2× NVIDIA RTX 6000 Ada Generation GPUs, CUDA 12.4, GHC 9.10.3). Every timed run (CPU and GPU) was serialized through `flock /local/scratch/a/sriva140/.gibbon-bench.lock` so no two benchmarks overlapped on the shared machine.

Raw JSON measurements and standalone C/OpenMP baselines are included in `gpu-verification/results/` and `gpu-verification/*.c`.

---

## Executive Summary

1. **Synthetic benchmark claims reproduce on warm iterations with exact outputs across all 14 verified PRs (#5–#16, #18–#19).** Every PR builds from a clean checkout and matches the exact reference integer outputs (`7120000`, `11149000`, `990000`, `5996000`, `688000000`, `1125897928166439`, `10995213795954`, `29041500`, `2960000`, etc.).
2. **What the timings include (UVM vs explicit D2H):** In `dt_batch.hs` and `vmap_math.hs`, `iterate(...)` wraps only the kernel writing the 16 MB output vector `out`; the host read (`sumVec` / `sumCheck`) executes *after* `iterate`. Consequently, UVM PRs (#5, #6, #8, #9, #10, #13, #14, #15, #16, #18) and PR #12 with `GIBBON_GPU_LAZY_D2H=1` **do not** copy the 16 MB output vector back to the host during timed iterations. Fused-reduction benchmarks (`dt_fused_reduce`, `vmap_fused_reduce`) return a single 8-byte scalar and do include full host readback. In **PR #19's sub-warp k-d tree kernel** (`queryAll_subwarp_kernel`), generated code calls synchronous `cudaMemcpy(..., cudaMemcpyDeviceToHost)` on the 10k-element (80 KB) output vector inside every timed iteration, so PR #19's `KDTree.hs` numbers **do** include full output D2H.
3. **Systemic `gib_alloc` weak-symbol + LTO bug found in PRs #5–#13 (fixed in PR #16):** Because `gibbon-rts/rts-c/gibbon_rts.c` is compiled with `-O3 -flto`, GCC inlines `malloc@plt` directly into `gib_vector_alloc` and `gib_alloc_region_on_heap` in `gibbon_rts.o`, bypassing the `__attribute__((weak))` `gib_alloc` override in `gibbon_cuda_rts.cuh` / `gibbon_ptx_rts.h`. Vectors and heap regions were therefore allocated with pageable `malloc()` and only worked on Triton because Linux HMM (CUDA 12.4 + Open Kernel Modules 580.x + RTX 6000 Ada) silently page-faults `malloc()` pages onto the GPU.
   - **Impact on PR #12 `LAZY_D2H=0`:** Because `out->data` was outside `gib_exp_slabs`, `gib_exp_to_dev(h_vec->data)` returned `h_vec->data` itself (`h_dst == d_src`), turning `cudaMemcpyAsync(..., D2H)` into a **31–32 ms** pageable HMM self-copy instead of real 16 MB pinned D2H (independently measured at **0.624 ms / 26.9 GB/s** on Triton).
   - **PR #16, PR #18, and PR #19 fix verified:** `objdump -d` on linked binaries confirms `gib_vector_alloc` calls `<gib_alloc>` (PR #16, PR #19) or `<gib_ptx_slab_alloc>` (PR #18) via `__attribute__((weak, noinline))` rather than inlining `malloc@plt`.
4. **PR #9 (0.040 ms) vs PR #10 (0.110 ms) on `vmap_fused_reduce`:** `cuobjdump` / generated source inspection shows `nvcc -O3` in PR #9 hoists `inp->{lower,elt_size,data}` loads outside the grid-stride loop and fully unrolls all 16 `sqrtf` steps, whereas PR #10's raw PTX reloads the `inp` vector header on every element and calls an un-unrolled `.func` TCO loop.
5. **Against a 24-core OpenMP CPU (Threadripper PRO 7965WX), warm GPU wins vary sharply by workload — and cold iteration 1 is slower than 24-core CPU on every tree workload:**
   - Pure compute (`vmap_math`, `vmap_fused_reduce`): GPU wins **77×–119×** warm.
   - Decision trees & k-d NN (`dt_batch`, `dt_fused_reduce`, `kd_batch`, `kd_deep_batch`): best warm GPU beats 24-core CPU by **2.0×–6.0×** (PR #15 `dt_batch` 0.185 ms vs 1.116 ms; PR #15 `kd_batch` 0.292 ms vs 1.197 ms; PR #16 2-GPU `dt_fused_reduce` 0.187 ms vs 1.061 ms).
   - Divergent / light workloads (`kd_range_batch` 10.67 ms vs 9.50 ms; `tree_fold_light` 0.798 ms vs 0.374 ms): **24-core CPU beats GPU even warm.**
   - **Cold iteration 1:** GPU cold times are **2.3–38 ms** (PRs #5–#14), **10–27 ms** (PR #15 layout conversion), and **0.7–10.7 s** (PR #16 2-GPU UVM first-touch), versus **1.1–9.4 ms** cold on 24-core CPU.
6. **Real benchmarks on the fork (unmodified PR #1 `DecisionTree.hs` and PR #4 `KDTree.hs`):**
   - **PR #1 real scikit-learn decision trees (5 models up to 46,459 nodes / depth 37, 100k rows):** PR #6, PR #10, PR #14, PR #16, **PR #18 (`--ptx`)**, and **PR #19 (`--cuda-layout`)** all compile unmodified `DecisionTree.hs` and produce **0 / 100,000 mismatches** on every model. **PR #18 (`--ptx`) is the fastest GPU backend on deep trees (`0.1085 / 0.1080 / 0.1775 ms` warm on `d12`/`d16`/`unlim`), beating 24-core C AoS (0.167–0.401 ms) by 1.5×–2.8×, Gibbon CPU by 55×–74×, and scikit-learn by 63×–81×** (PR #19 hits `0.209–0.325 ms`, beating 24-core C AoS on `unlim` at `0.281` vs `0.401 ms`). On small trees (`d4`, `d8`), 24-core C AoS (`0.038–0.040 ms`) still beats GPU (`0.0645–0.0915 ms` on PR #18). PR #15 fails to compile `DecisionTree.hs`.
   - **PR #4 real k-d tree (100k uniform float32 points, 10k queries):** PR #6, PR #13, and **PR #19 (`--cuda-layout`)** compile unmodified `KDTree.hs` with **0 / 10,000 index and distance mismatches**. **PR #19's sub-warp cooperative kernel reproduces its claimed `d=3` time at `0.1189 ms` warm (cold `11.12 ms`, including output D2H) — 4.21× faster than `GIBBON_GPU_NO_SUBWARP=1` (`0.5002 ms`) and the first GPU backend to beat 24-core CPU on unmodified `KDTree.hs` at `d=3`.** However, PR #19's description quotes `0.450 ms` for 24-thread `c_kd_omp` at `d=3`; four clean `flock`-serialized rechecks here measured **`0.2340–0.2360 ms` warm** (confirming our earlier `0.2475 ms`), so PR #19's true speedup over 24-core `c_kd_omp` at `d=3` is **1.97×–2.08×** (not 3.8×). At `d=8`, PR #19 hits **`8.500 ms` default / `7.926 ms` `bfs`** (vs claimed `8.345 ms`; `13.645 ms` without sub-warp), cutting PR #13 (`22.64 ms`) by nearly 3× while 24-core CPU (`SciPy 24t` `6.40 ms`, `c_kd_omp 24t` `7.49 ms`) still edges it out by 1.06×–1.33×. PR #15, PR #16, and PR #18 fail to compile `KDTree.hs`.

---

## 1. Environment & Methodology

- **Host:** Triton — AMD Ryzen Threadripper PRO 7965WX (24 cores / 48 threads), 2× NVIDIA RTX 6000 Ada Generation (SM 8.9, 142 SMs, 47.4 GB VRAM, 96 MB L2, 48 KiB SMEM/block).
- **Toolchain:** GHC 9.10.3, GCC (system), CUDA 12.4 (`/usr/local/cuda-12.4/bin/nvcc`), NumPy 2.2.6, SciPy 1.15.3, scikit-learn 1.7.2. (`nvidia-smi` was unavailable due to kernel module 580.196.07 vs driver 580.196.11 mismatch; CUDA runtime initialization succeeded on both GPUs.)
- **Isolation & serialization:** Every PR was checked out into its own detached git worktree, runtime built with `MODE=release GC=nongen CC=gcc AR=/usr/bin/gcc-ar`, compiler built with `cabal build exe:gibbon`, and every timed run executed under `flock /local/scratch/a/sriva140/.gibbon-bench.lock`.
- **Cold vs warm:** `cold` is iteration 1 (`itertime[0]`, or `--iterate 1` `SELFTIMED` when a PR did not emit per-iteration lines); `warm median` and `best` are computed over iterations `2..N`. OpenMP 24-thread runs used `OMP_WAIT_POLICY=ACTIVE` for sub-millisecond kernels so GNU OpenMP's passive wake-up (~6 ms) does not distort CPU numbers.

---

## 2. Synthetic GPU Benchmarks: PRs #5–#16 vs 1-Thread & 24-Core CPU

### 2.1 Best Warm GPU vs 1-Thread Gibbon CPU vs 24-Core OpenMP CPU

All outputs matched exact reference values (`EXACT`).

| Benchmark | 1-thr Gibbon CPU (warm) | 1-thr C `-O3` (warm) | 24-thr OpenMP C (cold / warm) | Best GPU Warm (PR & config) | GPU vs 1-thr Gibbon | GPU vs 24-thr CPU |
|---|---:|---:|---:|---:|---:|---:|
| `dt_batch` (1M×4, d=10) | 49.53 ms | 24.95 ms | 2.60 / **1.116 ms** | **0.185 ms** (PR #15 `dfs-aos` SMEM=0) | 268× | **6.0×** |
| `dt_fused_reduce` (1M×4) | 80.82 ms | 23.95 ms | 1.55 / **1.061 ms** | **0.187 ms** (PR #16 2-GPU) / 0.245 ms (PR #10 1-GPU) | 432× | **5.7×** |
| `kd_batch` (1M×3, d=10) | 52.78 ms | 26.72 ms | 1.31 / **1.197 ms** | **0.292 ms** (PR #15 `bfs-aos`) / 0.717 ms (PR #13) | 181× | **4.1×** |
| `kd_range_batch` (1M×3) | 267.69 ms | 205.08 ms | 9.35 / **9.500 ms** | **10.674 ms** (PR #13 SMEM=0) | 25× | **0.89× (CPU wins)** |
| `kd_deep_batch` (d=13) | 59.66 ms | 36.13 ms | 1.70 / **1.601 ms** | **0.796 ms** (PR #13 SMEM=1) | 75× | **2.0×** |
| `vmap_math` (4M×16 `sqrt`) | 185.69 ms | 151.59 ms | 6.72 / **6.690 ms** | **0.030 ms** (PR #15) / 0.068 ms (PR #14) / 0.087 ms (PR #8/#10) | 6,108× | **220×** (98× PR #14) |
| `vmap_fused_reduce` (4M) | 92.27 ms | 87.12 ms | 4.09 / **3.864 ms** | **0.033 ms** (PR #12) / 0.040 ms (PR #9) | 2,796× | **117×** |
| `tree_fold` (d=20, heavy) | 96.15 ms | 93.75 ms | 6.20 / **3.813 ms** | **0.690 ms** (PR #11 Graph) | 139× | **5.5×** |
| `tree_fold_light` (d=20) | 12.97 ms | 19.02 ms | 2.86 / **0.374 ms** | **0.798 ms** (PR #11 Graph d=17) | 16× | **0.47× (CPU wins 2.1×)** |

### 2.2 Per-PR Clean-Checkout Verification Table (PRs #5–#16, #18–#19)

| PR | Approach | Benchmark & Config | Cold (ms) | Warm Median (ms) | Best (ms) | Output | Verdict |
|---:|---|---|---:|---:|---:|---|---|
| #5 | `--cuda` L4→CUDA | `dt_batch` | 19.48 | 9.216 | 7.396 | `7120000` | Holds (exact) |
| #5 | `--cuda` L4→CUDA | `kd_batch` | 37.94 | 11.686 | 11.377 | `11149000` | Holds (exact) |
| #5 | `--cuda` L4→CUDA | `vmap_math` | 12.01 | 0.324 | 0.045 | `990000` | Holds (exact) |
| #6 | `--cuda` TCO + SMEM | `dt_batch` (SMEM=1 / SMEM=0) | 16.32 / 18.47 | 0.579 / 0.810 | 0.427 / 0.651 | `7120000` | Holds (exact) |
| #6 | `--cuda` TCO + SMEM | `kd_batch` (SMEM=1 / SMEM=0) | 14.93 / 18.32 | 12.461 / 11.925 | 12.322 / 11.905 | `11149000` | Holds (exact) |
| #6 | `--cuda` TCO + SMEM | `vmap_math` (SMEM=1) | 12.02 | 0.309 | 0.042 | `990000` | Holds (exact) |
| #7 | BFS Frontier Folds | `tree_fold` (d=15) | 15.68 | 3.165 | 3.131 | `1125897928166439` | Holds (exact) |
| #7 | BFS Frontier Folds | `tree_fold_light` (d=15) | 17.63 | 7.358 | 2.277 | `10995213795954` | Holds (exact) |
| #8 | `--ptx` Direct PTX 7.8 | `dt_batch` (15 iters) | 2.65 | 0.306 | 0.257 | `7120000` | Holds (exact) |
| #8 | `--ptx` Direct PTX 7.8 | `vmap_math` (15 iters) | 4.67 | 0.087 | 0.085 | `990000` | Holds (exact) |
| #9 | `--cuda` Fused Reduce | `vmap_fused_reduce` | 0.74 | 0.040 | 0.032 | `688000000` | Holds (exact) |
| #9 | `--cuda` Fused Reduce | `dt_fused_reduce` | 4.22 | 0.767 | 0.498 | `5996000` | Holds (exact) |
| #10 | `--ptx` Fused Reduce | `dt_fused_reduce` | 3.67 | 0.245 | 0.229 | `5996000` | Holds (exact) |
| #10 | `--ptx` Fused Reduce | `vmap_fused_reduce` | 3.42 | 0.110 | 0.105 | `688000000` | Holds; 2.75× slower than PR #9 (see §3.2) |
| #10 | `--ptx` Fused Reduce | `dt_batch` | 3.99 | 0.302 | 0.246 | `7120000` | Holds (exact) |
| #11 | CUDA Graph BFS | `tree_fold` (GRAPH=1 vs 0) | 36.99 / 37.00 | 0.690 / 3.999 | 0.179 / 0.185 | `1125897928166439` | Holds (5.8× graph speedup) |
| #11 | CUDA Graph BFS | `tree_fold_light` (GRAPH=1 vs 0) | 38.36 / 16.41 | 0.809 / 3.165 | 0.293 / 0.354 | `10995213795954` | Holds (slower than 24t CPU 0.374 ms) |
| #12 | Explicit DMA + Slab | `dt_fused_reduce` | 34.49 | 0.361 | 0.342 | `5996000` | Holds (exact) |
| #12 | Explicit DMA + Slab | `vmap_fused_reduce` | 22.07 | 0.033 | 0.032 | `688000000` | Holds (exact) |
| #12 | Explicit DMA + Slab | `dt_batch` (LAZY=0 / LAZY=1) | 154.22 / 15.21 | 32.000 / 0.463 | 30.240 / 0.425 | `7120000` | LAZY=0 hits HMM self-copy bug (see §3.1) |
| #12 | Explicit DMA + Slab | `vmap_math` (LAZY=0 / LAZY=1) | 44.56 / 11.69 | 31.059 / 0.039 | 28.906 / 0.038 | `990000` | LAZY=0 hits HMM self-copy bug (see §3.1) |
| #13 | Continuation Stack | `kd_batch` (SMEM=0) | 6.19 | 0.717 | 0.707 | `11149000` | Holds (17.4× over PR #6) |
| #13 | Continuation Stack | `kd_range_batch` (SMEM=0) | 16.61 | 10.674 | 10.520 | `29041500` | Holds (slower than 24t CPU 9.50 ms) |
| #13 | Continuation Stack | `kd_deep_batch` (SMEM=1 / 0) | 5.98 / 6.64 | 0.796 / 1.162 | 0.773 / 0.773 | `2960000` | Holds (exact) |
| #14 | `--ptx` SMEM + `sqrt.approx` | `dt_fused_reduce` (SMEM=1 / 0) | 2.74 / 2.74 | 0.271 / 0.256 | 0.221 / 0.228 | `5996000` | Holds (exact) |
| #14 | `--ptx` SMEM + `sqrt.approx` | `vmap_math` | 4.44 | 0.068 | 0.065 | `990000` | Holds (exact; 22% faster than PR #10) |
| #14 | `--ptx` SMEM + `sqrt.approx` | `dt_batch` (SMEM=1 / 0) | 2.84 / 2.78 | 0.369 / 0.345 | 0.320 / 0.301 | `7120000` | Holds (SMEM=0 slightly faster) |
| #15 | `--cuda-layout` Flat Trees | `dt_batch` (`dfs-aos` SMEM=0 / `eytzinger`) | 10.36 / 12.09 | 0.185 / 0.213 | — | `7120000` | Holds warm; 10–14 ms cold conversion |
| #15 | `--cuda-layout` Flat Trees | `kd_batch` (`bfs-aos` / `veb` / `dfs-aos`) | 2.63 / 4.23 / 3.75 | 0.292 / 0.299 / 0.317 | — | `11149000` | Holds warm; fastest `kd_batch` |
| #15 | `--cuda-layout` Flat Trees | `dt_deep` (`eytzinger` / `veb`) | 24.64 / 25.33 | 0.284 / 0.293 | — | `6480000` | Holds warm; 25 ms cold conversion |
| #15 | `--cuda-layout` Flat Trees | `kd_deep` (`eytzinger` / `dfs-aos`) | 7.79 / 7.26 | 0.548 / 0.571 | — | `744000` | Holds warm (exact) |
| #15 | `--cuda-layout` Flat Trees | `vmap_math` (`dfs-aos`) | 13.56 | 0.030 | — | `990000` | Holds warm (exact) |
| #16 | 2-GPU Sharding + `noinline` | `dt_batch` (1-GPU / 2-GPU) | 4.34 / 5.41 | 1.042 / 0.533 | 1.039 / 0.491 | `7120000` | 1.95× 2-GPU scaling; `gib_alloc` fixed |
| #16 | 2-GPU Sharding + `noinline` | `dt_fused_reduce` (1-GPU / 2-GPU) | 5.58 / 2429.31 | 1.074 / 0.187 | 0.310 / 0.178 | `5996000` | Fastest warm; 2.43 s 2-GPU cold fault |
| #16 | 2-GPU Sharding + `noinline` | `dt_multi_gpu` (4M, 1-GPU / 2-GPU) | 7.07 / 10668.54 | 1.807 / 0.900 | 1.753 / 0.899 | `46720000` | 2.01× warm scaling; 10.67 s cold fault |
| #16 | 2-GPU Sharding + `noinline` | `vmap_fused_reduce` (1-GPU / 2-GPU) | 0.19 / 691.92 | 0.115 / 0.056 | 0.066 / 0.055 | `688000000` | 2.05× warm scaling; 692 ms cold fault |
| #18 | `--ptx` Hoist/Inline/Unroll | `dt_fused_reduce` (SMEM=1 / 0) | 2.86 / 2.80 | 0.245 / 0.278 | 0.228 / 0.237 | `5996000` | Holds exact (claimed 0.245 / 0.228 ms) |
| #18 | `--ptx` Hoist/Inline/Unroll | `vmap_math` | 4.47 | 0.069 | 0.065 | `990000` | Holds (claimed 0.066 / 0.064 ms) |
| #18 | `--ptx` Hoist/Inline/Unroll | `vmap_fused_reduce` | 2.54 | 0.094 | 0.040 | `688000000` | Holds (claimed 0.105 / 0.040 ms; median still 2.4× behind PR #9) |
| #18 | `--ptx` Hoist/Inline/Unroll | `dt_batch` (SMEM=1 / 0) | 2.83 / 2.71 | 0.355 / 0.329 | 0.301 / 0.292 | `7120000` | Holds (claimed 0.350 / 0.301 ms) |
| #19 | `--cuda-layout` Real + Sub-warp | `dt_batch` (default / `bfs` / `veb`) | 0.96 / 0.98 / 0.94 | 0.380 / 0.385 / 0.362 | — | `7120000` | Exact; slower warm than PR #15 (0.185 ms) but 10× faster cold |
| #19 | `--cuda-layout` Real + Sub-warp | `kd_batch` (default / `bfs` / `NO_SUBWARP`) | 0.56 / 0.59 / 0.60 | 0.415 / 0.419 / 0.418 | — | `11149000` | Exact; slower warm than PR #15 (0.292 ms) |
| #19 | `--cuda-layout` Real + Sub-warp | `dt_deep` / `kd_deep` / `vmap_math` | 14.10 / 5.31 / 0.20 | 0.415 / 0.520 / 0.256 | — | Exact | All exact outputs |

---

## 3. Root-Cause Findings

### 3.1 Systemic `gib_alloc` Weak-Symbol Inlining Bug (PRs #5–#13; Fixed in PR #16)

`gibbon-rts/rts-c/gibbon_rts.c` defined:
```c
__attribute__((weak)) void *gib_alloc(size_t n) { return malloc(n); }
```
Because the runtime Makefile compiles `gibbon_rts.c` with `-O3 -flto`, GCC inlined `malloc@plt` directly into `gib_vector_alloc` and `gib_alloc_region_on_heap` inside `gibbon_rts.o`. As a result, the strong `gib_alloc` override in `gibbon_cuda_rts.cuh` / `gibbon_ptx_rts.h` was never called by vector or region allocations in PRs #5–#13.

- **Why binaries still ran on Triton:** Linux HMM on CUDA 12.4 + NVIDIA Open Kernel Modules 580.x + RTX 6000 Ada transparently page-faults pageable `malloc()` memory onto the GPU. On older drivers or GPUs without HMM, PRs #5–#13 would crash with illegal memory accesses.
- **Why PR #12 `LAZY_D2H=0` took 31–32 ms for 16 MB:** Instrumented execution of `pr12_vmap_math.cu` printed:
  ```
  DBG len=4000000 elt=4 h_data=0x745b8c177010 d_data=0x745b8c177010
  ```
  Because `out->data` was allocated by `malloc()` outside `gib_exp_slabs`, `gib_exp_to_dev(h_vec->data)` fell back to returning `h_vec->data` (`h_dst == d_src`), causing `cudaMemcpyAsync(h_dst, d_src, 16 MB, cudaMemcpyDeviceToHost)` to perform a 31–32 ms pageable HMM self-copy. A standalone pinned-memory microbenchmark on Triton measured true 16 MB D2H at **0.624 ms (26.9 GB/s)**.
- **PR #16, PR #18, and PR #19 verification:** Adding `noinline` (`__attribute__((weak, noinline))`) resolved the inlining; `objdump -d` on linked binaries confirms `gib_vector_alloc` emits `call <gib_alloc>` in PR #16 / PR #19 and `call <gib_ptx_slab_alloc>` in PR #18.

### 3.2 PR #9 (0.040 ms) vs PR #10 (0.110 ms) & PR #18 (0.094 ms warm / 0.040 ms best) on `vmap_fused_reduce`

Inspecting generated CUDA (`pr9_vmap_fused.cu`) vs raw PTX (`pr10_vmap_fused.c`):
- **PR #9 (`nvcc -O3`):** Hoists `inp->{lower, elt_size, data}` loads out of the grid-stride loop and fully unrolls all 16 `sqrtf` iterations of `heavyKernel`.
- **PR #10 (raw PTX):** Reloads `inp->{lower, elt_size, data}` from global memory on every element (`ld.global.nc.s64/u64 [%rd1+0/16/24]`) and executes `heavyKernel` as a non-unrolled `.func` tail-call loop (`sqrt.rn.f32` + `bra $L_tco_loop`).
- **PR #18 (raw PTX + hoisting/inlining/4× unrolling):** Closes part of the gap on warm median (`0.094 ms` vs PR #10's `0.110 ms`, with occasional `0.040 ms` best iterations), though its steady warm median remains ~2.4× slower than PR #9's consistent `0.040 ms`.

---

## 4. Real Benchmarks on the Fork (PR #1 & PR #4)

### 4.1 Compilation Matrix on Unmodified Real Benchmarks

| Backend | PR #1 `DecisionTree.hs` (unmodified) | PR #4 `KDTree.hs` (unmodified) | Failure Cause (if any) |
|---|---|---|---|
| Gibbon `--packed` CPU | Compiles & 0 mism | Compiles & 0 mism | — |
| PR #6 `--cuda` | Compiles & 0 mism | Compiles & 0 mism | — |
| PR #10 `--ptx` | Compiles & 0 mism | N/A (no non-tail rec) | — |
| PR #13 `--cuda` (cont-stack) | (same base as PR #6) | Compiles & 0 mism | — |
| PR #14 `--ptx` (SMEM) | Compiles & 0 mism | N/A (no non-tail rec) | — |
| PR #15 `--cuda-layout` | **FAIL** | **FAIL** | `readArrayFile` var scoping + duplicate `_gib_t0`/`_gib_t1` when `timeit` & `iterate` coexist; `GibCmpFn` cast in `inplacevsort` |
| PR #16 `--cuda` (2-GPU) | Compiles & 0 mism | **FAIL** | `sqdist` missing `__device__` annotation when called from `queryAll_cuda_kernel` |
| PR #18 `--ptx` (Hoist/Inline/Unroll) | Compiles & 0 mism | **FAIL** | `CodegenPTX: unsupported Triv in PTX: ProdTriv` (no tuple-returning non-tail recursion) |
| PR #19 `--cuda-layout` (Real + Sub-warp) | Compiles & 0 mism | Compiles & 0 mism | Fixes PR #15's `ReadArrayFile`, `timeit`/`iterate` scoping, and `inplacevsort` ABI issues |

### 4.2 Real PR #1 Decision-Tree Benchmark (5 scikit-learn Models, 32 Features, 100k Held-Out Rows)

Exact PR #1 setup (`make_classification`, seed 0, 200k train / 100k test, float32 rounded-down thresholds). **Every compiled engine produced 0 / 100,000 mismatches against `clf.predict` across all 5 models.**

Warm median latency in ms (cold iteration 1 in parentheses):

| Model (nodes, depth) | sklearn | C AoS 1-thr | C AoS 24-thr | Gibbon CPU 1-thr | PR #6 `--cuda` | PR #14 `--ptx` | PR #18 `--ptx` | PR #19 `--cuda-layout` (def / `bfs`) | PR #16 1-GPU | PR #16 2-GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `d4` (31, d=4) | 3.594 (3.85) | 1.756 (2.09) | **0.040** (1.10) | 2.249 (4.79) | 0.460 (47.58) | 0.073 (26.26) | 0.0645 (26.59) | 0.233 (2.91) / 0.241 (3.13) | 1.040 (13.08) | 1.042 (21.69) |
| `d8` (511, d=8) | 5.166 (5.42) | 3.194 (3.97) | **0.038** (0.91) | 4.069 (6.39) | 0.607 (49.45) | 0.102 (5.26) | 0.0915 (5.42) | 0.209 (3.19) / 0.351 (3.27) | 1.043 (12.02) | 1.039 (21.68) |
| `d12` (6,631, d=12) | 6.828 (7.25) | 5.328 (6.35) | 0.167 (0.93) | 6.240 (8.86) | 0.514 (47.02) | 0.130 (5.31) | **0.1085** (5.51) | 0.280 (3.69) / 0.271 (3.56) | 1.046 (12.12) | 1.042 (22.79) |
| `d16` (24,607, d=16) | 8.769 (9.68) | 6.729 (8.31) | 0.301 (1.08) | 7.978 (10.38) | 0.621 (47.22) | **0.099** (5.53) | 0.1080 (5.51) | 0.325 (4.84) / 0.364 (4.43) | 1.043 (12.11) | 0.612 (24.90) |
| `unlim` (46,459, d=37) | 11.419 (12.91) | 9.216 (10.93) | 0.401 (1.27) | 9.715 (12.33) | 0.718 (45.91) | 0.189 (6.18) | **0.1775** (5.46) | 0.281 (6.08) / 0.314 (5.81) | 1.049 (12.18) | 1.042 (23.94) |

**Takeaway:** On small real trees (`d4`, `d8`), 24-core C AoS still wins (`0.038–0.040 ms`). On deep real trees (`d12`, `d16`, `unlim`), **PR #18 `--ptx` (`0.1085 / 0.1080 / 0.1775 ms`, best `0.091 / 0.089 / 0.164 ms`) and PR #14 `--ptx` (`0.130 / 0.099 / 0.189 ms`) beat 24-core C AoS by 1.3×–3.0×, Gibbon CPU by 48×–81×, and scikit-learn by 53×–89×** with zero code modifications. **PR #19 `--cuda-layout`** fixes PR #15's compilation failures and runs all 5 real models with 0 mismatches (`0.209–0.325 ms`, beating 24-core C AoS on `unlim` at `0.281` vs `0.401 ms`), though `--ptx` remains 1.6×–3.6× faster on decision trees.

### 4.3 Real PR #4 k-d Tree Benchmark (100k Uniform Float32 Points, 10k Queries)

Exact PR #4 setup (`KDTree.hs.in`, 1-point-per-node packed k-d tree, exact 1-NN). **Every compiled engine produced 0 / 10,000 distance mismatches against scikit-learn.**

Warm median latency in ms (cold iteration 1 in parentheses):

| Dim | sklearn (l=40) | SciPy 1-thr | SciPy 24-thr | C 1-thr | C 24-thr | Gibbon CPU | PR #6 `--cuda` | PR #13 `--cuda` | PR #19 `--cuda-layout` (sub-warp def / `bfs` / `NO_SUBWARP` / 2-GPU) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `d=3` | 11.948 (12.84) | 6.582 (6.36) | 1.823 (2.47) | 4.771 (4.88) | 0.235–0.247 (1.03–3.11) | 5.089 (5.85) | 2.381 (7.62) | 0.903 (6.11) | **0.1189** (11.12) / **0.1188** (11.12) / 0.5002 (11.43) / 0.1179 (102.47) |
| `d=8` | 180.488 (182.72) | 97.401 (97.28) | **6.402** (11.25) | 161.280 (161.19) | 7.484–7.497 (8.31–8.69) | 267.622 (276.85) | 96.286 (102.78) | 22.642 (29.38) | 8.5001 (19.17) / **7.9259** (19.04) / 13.6454 (24.58) / 8.5004 (103.56) |

**Takeaway & `c_kd_omp` baseline discrepancy:**
- **PR #19's sub-warp cooperative kernel is a major breakthrough on unmodified `KDTree.hs`:** With **0 / 10,000 index and distance mismatches** and **synchronous output D2H included on every iteration** (`cudaMemcpy(..., D2H)` of 80 KB inside `queryAll`), PR #19 reproduces its claimed `d=3` time at **`0.1189 ms` warm** (`4.21×` faster than `GIBBON_GPU_NO_SUBWARP=1` at `0.5002 ms`, `7.6×` faster than PR #13, and `100×` faster than scikit-learn) and beats 24-core CPU at `d=3`. At `d=8`, PR #19 hits **`8.500 ms` default / `7.926 ms` `bfs`** (`1.61×–1.72×` faster than `NO_SUBWARP=1` at `13.645 ms` and `2.7×–2.9×` faster than PR #13), while 24-core CPU (`SciPy 24t` `6.402 ms`, `c_kd_omp 24t` `7.484–7.497 ms`) still edges it out by `1.06×–1.33×`. Two-GPU sharding (`GIBBON_GPU_NUM_DEVICES=2`) does not improve warm latency at 10k queries (`0.1179 ms` / `8.5004 ms`) because `d=3` is launch/D2H-bound and `d=8` is tail-query-bound, while raising cold latency ~5×–9× (`102–104 ms`) due to second-GPU initialization and tree conversion.
- **`c_kd_omp` 24-thread `d=3` discrepancy (`0.235–0.247 ms` vs PR #19's quoted `0.450 ms`):** PR #19's description quotes `0.450 ms` for 24-thread `c_kd_omp` at `d=3`. Four clean `flock`-serialized rechecks here (three default OpenMP runs plus `OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=close`, all matching `SUM: 502058006`) consistently measured **`0.2340, 0.2345, 0.2345, and 0.2360 ms` warm** (best `0.230–0.233 ms`, cold `1.02–3.11 ms`), confirming our earlier `0.2475 ms` figure. Against the true `0.235–0.247 ms` 24-core C baseline, PR #19's `0.1189 ms` is a **`1.97×–2.08×`** speedup (still a clear GPU win, rather than PR #19's quoted `3.8×`). At `d=8`, all four `c_kd_omp` rechecks measured `7.484–7.494 ms` warm (`SUM: 499716576`), matching our earlier `7.497 ms`.

---

## 5. Artifacts Included

- `gpu-verification/REPORT.md` — this report
- `gpu-verification/omp_baselines.c` — standalone 1-thread & 24-thread OpenMP C baseline for the synthetic GPU benchmarks
- `gpu-verification/c_dt_omp.c` & `gpu-verification/c_kd_omp.c` — OpenMP C baselines for the real PR #1 and PR #4 benchmarks
- `gpu-verification/run_pr_benchmarks.py` — clean-checkout benchmark runner with `flock` serialization
- `gpu-verification/results/*.json` — raw per-iteration JSON logs for PRs #5–#13, PRs #14–#15, PR #16, PRs #18–#19 (including `c_kd_omp` recheck), real PR #1 decision trees, and real PR #4 k-d trees
