# Boosted tree ensemble inference in Gibbon: benchmark and findings

Question: how does Gibbon's packed tree/forest representation perform on
production-shaped boosted tree ensembles compared to XGBoost, LightGBM, and a C
array-of-structs baseline?

Short answer: **beats LightGBM 1-thread everywhere, beats XGBoost on single-row
latency, loses to XGBoost on batched throughput — and packed still trails
Gibbon's own pointer mode on traversal.** Across 8 models (100 to 1,000 trees,
depths 4 to 8, 2,900 to 439,022 nodes), every compiled engine matches the
reference libraries with **0 routing mismatches** (bit-exact `0.0` error vs
XGBoost). Gibbon beats single-threaded LightGBM by **1.27x to 4.16x** at
batch 100k, and beats both libraries by **2.7x to 78x** at batch 1, but
single-threaded XGBoost (`inplace_predict`) beats Gibbon packed by **3.0x to
4.3x** (and even beats tree-outer C AoS by **2.0x to 2.7x**) at batch 100k
because XGBoost cache-tiles rows into L1-resident blocks.

## What is here

| File | Purpose |
| --- | --- |
| `bench.py` | Trains XGBoost and LightGBM regression ensembles, exports them, compiles and runs every engine, checks exactness on held-out rows + threshold-boundary probes, writes `results/results.json`. |
| `Forest.hs.in` | Hand-written Gibbon inference, **row-outer** (`data Tree = Leaf Float \| Split Int Float Tree Tree`, `data Forest = NilF \| ConsF Tree Forest`). |
| `ForestTreeOuter.hs.in` | Hand-written Gibbon inference, **tree-outer** (streams all rows through one tree at a time so each tree stays in L1 and the `Forest` spine is walked once per batch). |
| `baseline.c` | C array-of-structs baseline (16-byte nodes, iterative loop, `gcc -O3 -flto`; supports 1-thread row-outer, 1-thread tree-outer, and OpenMP multi-thread). |
| `results/results.json` | Full Triton run used below. |

Run (needs Gibbon built with GHC 9.10, `gcc`, NumPy, scikit-learn, XGBoost, LightGBM):

```
python3 bench.py --gibbon /path/to/gibbon          # 8 models x 4 batch sizes, ~4 min on Triton
python3 bench.py --gibbon /path/to/gibbon --quick  # 4 models x 3 batch sizes, ~45 s
```

Setup: 32 features (`make_regression`, 20 informative, seed 0), cast to
`float32` upfront; 200k train rows, 100k held-out test rows. Four ensemble
shapes per library: `100x4` (~3k nodes), `100x6` (~12.6k nodes, XGBoost
default depth), `500x6` (~62k nodes), `1000x8` (329k–439k nodes). Run on
Triton (AMD Ryzen Threadripper PRO 7965WX, 24 cores, 768 KiB L1d / 24 MiB L2 /
128 MiB L3, gcc 11.4 `-O3 -flto`, XGBoost 3.2.0, LightGBM 4.7.0).

Timing: each compiled engine runs as its own process per `(model, batch)`.
Training, export, compilation, file parsing, and `buildForest` are recorded
separately and never inside inference timings. All timings are medians over
`iters` iterations. For XGBoost, we time `booster.inplace_predict(X)` directly
on the contiguous `float32` NumPy array rather than `booster.predict(DMatrix)`
because XGBoost caches predictions per `DMatrix` instance across repeated calls
(calling `predict(dmat)` in a loop drops from ~5 ms on call 0 to ~0.08 ms on
calls 1..N, measuring a cache hit rather than inference).

## Correctness and precision

Every compiled engine was verified on all **100,000 held-out rows** plus
**4,200 to 18,894 threshold-boundary probes** per model (rows crafted at exact
split thresholds and ±1 ULP):

- **XGBoost (float32 splits with `<`, float32 leaves):** converting `x < t32`
  to `x <= nextafter(t32, -inf)` in the exporter is exact for all finite
  float32 inputs. Every compiled engine matched `booster.inplace_predict`
  **bit-for-bit (`0.0` max abs error across all 4 models, 0 mismatches)**.
  Using naive `<= t32` without `nextafter` misses **635 to 2,035** boundary
  probes per model.
- **LightGBM (float64 splits with `<=`, float64 leaves):** rounding split
  thresholds down to the largest `float32 <= t64` gives **0 routing mismatches**
  (`0.0` max abs error when combining float32 routing with float64 leaf sums).
  Naive round-to-nearest `float32(t64)` misses **601 to 2,227** boundary probes
  per model. Summing float32 leaf values instead of LightGBM's float64 leaves
  matches the float32 reference **bit-for-bit (`0.0`)** and differs from
  LightGBM's float64 output by at most `2.5e-4` (`100x4`) to `1.65e-3`
  (`1000x8`) across 100k rows (targets span roughly ±500).
- **Printing floats in Gibbon:** `printfloat` hardcodes `printf("%.2f", ...)`,
  which truncates to 2 decimal places. The benchmark prints exact float32
  values as `(trunc(x), trunc((x - trunc(x)) * 2^40))` via `floatToInt`.

## Performance (ns per row, median)

### XGBoost ensembles (1-thread apples-to-apples, plus 24-thread reference)

| Model (nodes) | Batch | `xgb_1t` | `c_row_1t` | `c_tree_1t` | `gib_pack_row` | `gib_ptr_row` | `gib_pack_tree` | `gib_ptr_tree` | `xgb_24t` | `c_row_24t` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `100x4` (3,100) | 1 | 70,979 | 470 | 440 | 912 | 551 | 1,122 | 832 | 99,592 | 4,998 |
| | 10k | 499 | 1,870 | 1,335 | 2,212 | 1,958 | 2,035 | 1,501 | 46 | 87 |
| | 100k | 488 | 1,866 | 1,307 | 2,227 | 1,963 | 2,085 | 1,489 | 28 | 221 |
| `100x6` (12,696) | 1 | 77,549 | 842 | 771 | 1,382 | 982 | 1,522 | 1,232 | 101,665 | 5,117 |
| | 10k | 730 | 2,917 | 1,953 | 3,557 | 3,109 | 2,802 | 2,088 | 60 | 136 |
| | 100k | 721 | 2,932 | 1,918 | 3,568 | 3,110 | 2,772 | 2,051 | 250 | 136 |
| `500x6` (63,064) | 1 | 139,874 | 4,397 | 3,946 | 6,811 | 4,997 | 7,902 | 6,410 | 162,239 | 8,763 |
| | 10k | 3,654 | 14,674 | 8,181 | 18,122 | 17,452 | 11,975 | 8,471 | 212 | 683 |
| | 100k | 3,638 | 14,713 | 7,998 | 18,244 | 17,770 | 12,128 | 8,278 | 176 | 691 |
| `1000x8` (439,022) | 1 | 560,388 | 18,588 | 17,236 | 20,351 | 24,206 | 24,207 | 30,226 | 268,291 | 25,819 |
| | 10k | 9,755 | 50,646 | 19,923 | 65,732 | 60,022 | 28,509 | 19,936 | 528 | 4,491 |
| | 100k | 9,617 | 50,998 | 19,341 | 64,340 | 61,061 | 28,676 | 19,565 | 900 | 2,219 |

### LightGBM ensembles (1-thread apples-to-apples, plus 24-thread reference)

| Model (nodes) | Batch | `lgb_1t` | `c_row_1t` | `c_tree_1t` | `gib_pack_row` | `gib_ptr_row` | `gib_pack_tree` | `gib_ptr_tree` | `lgb_24t` | `c_row_24t` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `100x4` (2,900) | 1 | 12,720 | 361 | 381 | 1,022 | 551 | 1,072 | 811 | 18,549 | 4,967 |
| | 10k | 2,683 | 1,858 | 1,335 | 2,225 | 1,939 | 2,024 | 1,524 | 316 | 88 |
| | 100k | 2,625 | 1,865 | 1,310 | 2,247 | 1,937 | 2,061 | 1,489 | 279 | 91 |
| `100x6` (12,482) | 1 | 13,341 | 661 | 671 | 1,412 | 991 | 1,452 | 1,242 | 19,350 | 5,098 |
| | 10k | 4,490 | 3,067 | 1,956 | 3,590 | 3,108 | 2,867 | 2,083 | 232 | 143 |
| | 100k | 4,505 | 3,063 | 1,933 | 3,598 | 3,106 | 2,788 | 2,040 | 232 | 142 |
| `500x6` (60,212) | 1 | 26,761 | 4,206 | 4,126 | 7,611 | 4,837 | 8,453 | 6,219 | 32,390 | 8,503 |
| | 10k | 26,000 | 15,452 | 8,092 | 18,618 | 17,375 | 12,100 | 8,705 | 2,697 | 723 |
| | 100k | 25,947 | 15,422 | 7,911 | 18,582 | 17,515 | 11,747 | 8,264 | 1,723 | 726 |
| `1000x8` (328,782) | 1 | 56,116 | 12,058 | 12,438 | 21,142 | 26,219 | 24,867 | 29,885 | 67,363 | 17,597 |
| | 10k | 80,887 | 44,986 | 19,836 | 65,480 | 58,539 | 28,729 | 19,940 | 6,959 | 4,224 |
| | 100k | 81,388 | 45,372 | 19,395 | 65,813 | 60,259 | 28,682 | 19,556 | 4,323 | 2,113 |

Batch-100 numbers are in `results/results.json`.

### Forest construction times (`timeit (buildForest ...)`, ms)

| Model | Nodes | Gibbon packed | Gibbon pointer | Speedup |
| --- | ---: | ---: | ---: | ---: |
| `xgboost_100x4` | 3,100 | 0.03 | 0.08 | 2.7x |
| `xgboost_100x6` | 12,696 | 0.11 | 0.39 | 3.5x |
| `xgboost_500x6` | 63,064 | 0.56 | 1.58 | 2.8x |
| `xgboost_1000x8` | 439,022 | 3.90 | 11.04 | 2.8x |
| `lightgbm_1000x8` | 328,782 | 2.94 | 8.15 | 2.8x |

## What the numbers show

1. **Gibbon beats single-threaded LightGBM across the entire matrix.**
   At batch 100k, `gibbon_packed_tree` is **1.27x to 2.84x faster** than
   `lgb_1t` (`gibbon_pointer_tree` is **1.76x to 4.16x faster**), and even
   unblocked `gibbon_packed_row` beats `lgb_1t` by **1.17x to 1.40x**. At
   batch 1, Gibbon avoids Python/FFI dispatch overhead and is **2.7x to 12.4x**
   faster than `lgb_1t` and **20x to 78x** faster than `xgb_1t`.
2. **XGBoost 1-thread beats every unblocked engine on batched throughput.**
   At batch 100k, `xgb_1t` beats `c_tree_1t` by **2.0x to 2.7x** and beats
   `gibbon_packed_tree` by **3.0x to 4.3x**. XGBoost's CPU predictor tiles rows
   into L1-resident blocks (64 rows) so both the active tree and the feature
   block stay in L1 cache simultaneously.
3. **Tree-outer traversal is a 2.2x–3.1x win on large ensembles.**
   At `1000x8` (batch 100k), flipping from row-outer to tree-outer cuts
   `gibbon_packed` from `64.3 us` to `28.7 us` (**2.24x**), `gibbon_pointer`
   from `61.1 us` to `19.6 us` (**3.12x**, matching `c_tree_1t` at `19.3 us`
   within 1%), and `c_row_1t` from `51.0 us` to `19.3 us` (**2.64x**).
4. **Packed still trails pointer on batched traversal (1.35x–1.48x slower in
   tree-outer), but wins on forest build (2.7x–3.5x) and `1000x8` batch-1
   latency (1.19x–1.24x).**
   Inspecting `forest_row_packed.c` and `objdump -d` explains why:
   - `AddRAN` does emit an O(1) 8-byte tagged pointer in `ConsF` to jump to the
     next tree without traversing skipped subtrees, so `Forest` layout itself
     works as intended.
   - However, both `predictTree` and `predictForest` return
     `GibCursorGibFloatProd` `(end_cursor, float)`, and their
     `GIB_INDIRECTION_TAG` arms return `{end_r, val}` instead of the callee's
     struct. GCC compiles `--pointer` `predictTree` and `predictForest` into
     inlined flat loops (0 recursive calls), but keeps **4 recursive `call
     predictTree`** and **3 recursive `call predictForest`** instructions in
     `--packed` (recursing up to 1,000 frames deep per row in row-outer).
   - At `1000x8` batch 1, packed beats pointer (`20.4 us` vs `24.2 us`) because
     touching 1,000 trees once in a contiguous buffer beats chasing 439k
     individually GC-allocated pointer nodes.

## Recommendation

Same core compiler takeaway as the single-tree benchmark, now confirmed on
production-sized ensembles:

1. **Eliminating unused end-cursor returns on packed read-only traversals**
   would let GCC compile `predictTree` and `predictForest` to loops, closing
   the 1.35x–1.48x gap between `--packed` and `--pointer` (which already
   matches C AoS `19.6 us` vs `19.3 us` at `1000x8`).
2. **To compete with XGBoost on batched CPU inference**, loop tiling (64-row
   blocks × tree-outer) and multi-threading (e.g. OpenMP/Cilk over row blocks,
   or the GPU backend in PR #19) matter far more than packed vs pointer node
   layout, because root-to-leaf traversal skips most of every tree.
3. **Next benchmarks where packed itself should shine:** full-tree passes
   (tree map/fold, AST passes, Barnes-Hut), where every node in the contiguous
   packed buffer is visited sequentially.
