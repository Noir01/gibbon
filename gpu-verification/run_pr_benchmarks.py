#!/usr/bin/env python3
import json
import os
import re
import subprocess
import time

WORK = os.environ.get("GIBBON_VERIFY_WORK", os.path.dirname(os.path.abspath(__file__)))
LOCK = os.environ.get("GIBBON_BENCH_LOCK", "")
BINS = os.path.join(WORK, "bins")

def run_one(label, bin_path, iters=5, env_extra=None):
    env = os.environ.copy()
    env["GIBBON_GPU_DEVICE"] = "0"
    if env_extra:
        env.update(env_extra)
    if LOCK:
        lock_dir = os.path.dirname(os.path.abspath(LOCK))
        if lock_dir:
            os.makedirs(lock_dir, exist_ok=True)
        cmd = ["flock", LOCK, bin_path, "--iterate", str(iters)]
    else:
        cmd = [bin_path, "--iterate", str(iters)]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    out = p.stdout
    err = p.stderr
    itertimes = [float(m) * 1000.0 for m in re.findall(r"itertime:\s*([0-9.eE+-]+)", out)]
    m_self = re.search(r"SELFTIMED:\s*([0-9.eE+-]+)", out)
    selftimed_ms = float(m_self.group(1)) * 1000.0 if m_self else None
    # Output is last non-empty line
    lines = [ln.strip() for ln in out.strip().splitlines() if ln.strip()]
    result_val = lines[-1] if lines else ""
    cold_ms = itertimes[0] if itertimes else None
    warm_times = itertimes[1:] if len(itertimes) > 1 else itertimes
    best_ms = min(itertimes) if itertimes else None
    warm_sorted = sorted(warm_times)
    warm_med_ms = warm_sorted[len(warm_sorted)//2] if warm_sorted else None
    rec = {
        "label": label,
        "bin": bin_path,
        "iters": iters,
        "env": env_extra or {},
        "rc": p.returncode,
        "cold_iter1_ms": round(cold_ms, 4) if cold_ms is not None else None,
        "selftimed_ms": round(selftimed_ms, 4) if selftimed_ms is not None else None,
        "warm_median_ms": round(warm_med_ms, 4) if warm_med_ms is not None else None,
        "best_ms": round(best_ms, 4) if best_ms is not None else None,
        "wall_ms": round(wall_ms, 2),
        "output": result_val,
        "itertimes_ms": [round(x, 4) for x in itertimes],
        "stderr": err.strip()[:300] if err.strip() else "",
    }
    print(f"{label:42s} | cold={str(rec['cold_iter1_ms']):>9s} | med={str(rec['selftimed_ms']):>9s} | best={str(rec['best_ms']):>9s} | wall={rec['wall_ms']:>7.1f} | out={result_val}")
    return rec

runs = [
    # 1-thread CPU baselines
    ("cpu/dt_batch", f"{BINS}/pr5/dt_batch_cpu", 5, {}),
    ("cpu/kd_batch", f"{BINS}/pr5/kd_batch_cpu", 5, {}),
    ("cpu/vmap_math", f"{BINS}/pr5/vmap_math_cpu", 5, {}),
    ("cpu/tree_fold", f"{BINS}/pr7/tree_fold_cpu", 5, {}),
    ("cpu/tree_fold_light", f"{BINS}/pr7/tree_fold_light_cpu", 5, {}),
    ("cpu/vmap_fused_reduce", f"{BINS}/pr9/vmap_fused_reduce_cpu", 5, {}),
    ("cpu/dt_fused_reduce", f"{BINS}/pr9/dt_fused_reduce_cpu", 5, {}),
    ("cpu/kd_range_batch", f"{BINS}/pr13/kd_range_batch_cpu", 5, {}),
    ("cpu/kd_deep_batch", f"{BINS}/pr13/kd_deep_batch_cpu", 5, {}),

    # PR #5 (Approach 1: direct L4->CUDA)
    ("pr5/dt_batch (5)", f"{BINS}/pr5/dt_batch_cuda", 5, {}),
    ("pr5/kd_batch (5)", f"{BINS}/pr5/kd_batch_cuda", 5, {}),
    ("pr5/vmap_math (5)", f"{BINS}/pr5/vmap_math_cuda", 5, {}),

    # PR #6 (Approach 2: TCO + smem)
    ("pr6/dt_batch SMEM=0 (5)", f"{BINS}/pr6/dt_batch_cuda", 5, {"GIBBON_GPU_SMEM": "0"}),
    ("pr6/dt_batch SMEM=1 (5)", f"{BINS}/pr6/dt_batch_cuda", 5, {"GIBBON_GPU_SMEM": "1"}),
    ("pr6/kd_batch SMEM=0 (5)", f"{BINS}/pr6/kd_batch_cuda", 5, {"GIBBON_GPU_SMEM": "0"}),
    ("pr6/kd_batch SMEM=1 (5)", f"{BINS}/pr6/kd_batch_cuda", 5, {"GIBBON_GPU_SMEM": "1"}),
    ("pr6/vmap_math SMEM=1 (5)", f"{BINS}/pr6/vmap_math_cuda", 5, {"GIBBON_GPU_SMEM": "1"}),

    # PR #7 (Approach 3: BFS frontier-parallel)
    ("pr7/tree_fold d=15 (5)", f"{BINS}/pr7/tree_fold_cuda", 5, {"GIBBON_GPU_FRONTIER_DEPTH": "15"}),
    ("pr7/tree_fold d=13 (5)", f"{BINS}/pr7/tree_fold_cuda", 5, {"GIBBON_GPU_FRONTIER_DEPTH": "13"}),
    ("pr7/tree_fold d=17 (5)", f"{BINS}/pr7/tree_fold_cuda", 5, {"GIBBON_GPU_FRONTIER_DEPTH": "17"}),
    ("pr7/tree_fold_light d=15 (5)", f"{BINS}/pr7/tree_fold_light_cuda", 5, {"GIBBON_GPU_FRONTIER_DEPTH": "15"}),

    # PR #8 (Approach 4: Direct PTX 7.8)
    ("pr8/dt_batch (5)", f"{BINS}/pr8/dt_batch_ptx", 5, {}),
    ("pr8/dt_batch (15)", f"{BINS}/pr8/dt_batch_ptx", 15, {}),
    ("pr8/vmap_math (5)", f"{BINS}/pr8/vmap_math_ptx", 5, {}),
    ("pr8/vmap_math (15)", f"{BINS}/pr8/vmap_math_ptx", 15, {}),

    # PR #9 (Approach 5: Warp-shuffle reduce)
    ("pr9/vmap_fused_reduce (15)", f"{BINS}/pr9/vmap_fused_reduce_cuda", 15, {}),
    ("pr9/dt_fused_reduce (15)", f"{BINS}/pr9/dt_fused_reduce_cuda", 15, {}),
    ("pr9/dt_batch (5)", f"{BINS}/pr9/dt_batch_cuda", 5, {}),

    # PR #10 (Approach 6: Direct PTX 7.8 + warp-shuffle reduce)
    ("pr10/dt_fused_reduce (15)", f"{BINS}/pr10/dt_fused_reduce_ptx", 15, {}),
    ("pr10/vmap_fused_reduce (15)", f"{BINS}/pr10/vmap_fused_reduce_ptx", 15, {}),
    ("pr10/dt_batch (15)", f"{BINS}/pr10/dt_batch_ptx", 15, {}),
    ("pr10/vmap_math (15)", f"{BINS}/pr10/vmap_math_ptx", 15, {}),

    # PR #11 (Approach 7: CUDA Graphs)
    ("pr11/tree_fold GRAPH=0 d=15 (15)", f"{BINS}/pr11/tree_fold_cuda", 15, {"GIBBON_GPU_USE_GRAPH": "0", "GIBBON_GPU_FRONTIER_DEPTH": "15"}),
    ("pr11/tree_fold GRAPH=1 d=15 (15)", f"{BINS}/pr11/tree_fold_cuda", 15, {"GIBBON_GPU_USE_GRAPH": "1", "GIBBON_GPU_FRONTIER_DEPTH": "15"}),
    ("pr11/tree_fold_light GRAPH=0 d=15 (15)", f"{BINS}/pr11/tree_fold_light_cuda", 15, {"GIBBON_GPU_USE_GRAPH": "0", "GIBBON_GPU_FRONTIER_DEPTH": "15"}),
    ("pr11/tree_fold_light GRAPH=1 d=15 (15)", f"{BINS}/pr11/tree_fold_light_cuda", 15, {"GIBBON_GPU_USE_GRAPH": "1", "GIBBON_GPU_FRONTIER_DEPTH": "15"}),
    ("pr11/tree_fold_light GRAPH=1 d=17 (15)", f"{BINS}/pr11/tree_fold_light_cuda", 15, {"GIBBON_GPU_USE_GRAPH": "1", "GIBBON_GPU_FRONTIER_DEPTH": "17"}),

    # PR #12 (Approach 8: Zero-UVM explicit DMA)
    ("pr12/dt_fused_reduce (15)", f"{BINS}/pr12/dt_fused_reduce_cuda", 15, {}),
    ("pr12/vmap_fused_reduce (15)", f"{BINS}/pr12/vmap_fused_reduce_cuda", 15, {}),
    ("pr12/dt_batch LAZY=0 (15)", f"{BINS}/pr12/dt_batch_cuda", 15, {"GIBBON_GPU_LAZY_D2H": "0"}),
    ("pr12/dt_batch LAZY=1 (15)", f"{BINS}/pr12/dt_batch_cuda", 15, {"GIBBON_GPU_LAZY_D2H": "1"}),
    ("pr12/vmap_math LAZY=0 (15)", f"{BINS}/pr12/vmap_math_cuda", 15, {"GIBBON_GPU_LAZY_D2H": "0"}),
    ("pr12/vmap_math LAZY=1 (15)", f"{BINS}/pr12/vmap_math_cuda", 15, {"GIBBON_GPU_LAZY_D2H": "1"}),

    # PR #13 (Continuation stack for non-tail recursion)
    ("pr13/kd_batch SMEM=0 (15)", f"{BINS}/pr13/kd_batch_cuda", 15, {"GIBBON_GPU_SMEM": "0"}),
    ("pr13/kd_batch SMEM=1 (15)", f"{BINS}/pr13/kd_batch_cuda", 15, {"GIBBON_GPU_SMEM": "1"}),
    ("pr13/kd_range_batch SMEM=0 (15)", f"{BINS}/pr13/kd_range_batch_cuda", 15, {"GIBBON_GPU_SMEM": "0"}),
    ("pr13/kd_deep_batch SMEM=0 (15)", f"{BINS}/pr13/kd_deep_batch_cuda", 15, {"GIBBON_GPU_SMEM": "0"}),
    ("pr13/kd_deep_batch SMEM=1 (15)", f"{BINS}/pr13/kd_deep_batch_cuda", 15, {"GIBBON_GPU_SMEM": "1"}),
    ("pr13/dt_batch SMEM=0 (15)", f"{BINS}/pr13/dt_batch_cuda", 15, {"GIBBON_GPU_SMEM": "0"}),
    ("pr13/vmap_math SMEM=0 (15)", f"{BINS}/pr13/vmap_math_cuda", 15, {"GIBBON_GPU_SMEM": "0"}),
]

results = []
for label, bpath, iters, env_extra in runs:
    results.append(run_one(label, bpath, iters, env_extra))

out_path = os.path.join(WORK, "results", "prs_5_13.json")
os.makedirs(os.path.dirname(out_path), exist_ok=True)
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved {len(results)} results to {out_path}")
