"""Benchmark boosted tree ensemble inference: Gibbon vs XGBoost, LightGBM, and C AoS.

Trains XGBoost and LightGBM regression ensembles across several sizes, exports
them to a shared node/root format, compiles hand-written Gibbon programs
(--packed and --pointer, row-outer and tree-outer) plus a C array-of-structs
baseline (1-thread row/tree-outer and multi-thread OpenMP), verifies exact
outputs against the reference libraries on held-out rows and threshold-boundary
probes, and times inference with honest boundaries.

    python3 bench.py [--quick] [--gibbon PATH] [--threads 24]
"""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time

import lightgbm as lgb
import numpy as np
from sklearn.datasets import make_regression
import xgboost as xgb

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
WORK = HERE / "work"
RESULTS = HERE / "results"

NUM_FEATURES = 32
NUM_TRAIN = 200_000
NUM_TEST = 100_000
MAX_PROBES = 10_000

# (name, n_estimators, max_depth, num_leaves_lgb)
FULL_SHAPES = [
    ("100x4", 100, 4, 15),
    ("100x6", 100, 6, 63),
    ("500x6", 500, 6, 63),
    ("1000x8", 1000, 8, 255),
]
QUICK_SHAPES = [
    ("100x4", 100, 4, 15),
    ("100x6", 100, 6, 63),
]

FULL_ITERS = {
    "100x4": {1: 2000, 100: 300, 10_000: 15, 100_000: 5},
    "100x6": {1: 1000, 100: 200, 10_000: 11, 100_000: 5},
    "500x6": {1: 300, 100: 50, 10_000: 7, 100_000: 3},
    "1000x8": {1: 150, 100: 25, 10_000: 5, 100_000: 3},
}
QUICK_ITERS = {
    "100x4": {1: 200, 100: 50, 10_000: 5},
    "100x6": {1: 200, 100: 50, 10_000: 5},
}


def dataset():
    X, y = make_regression(
        n_samples=NUM_TRAIN + NUM_TEST,
        n_features=NUM_FEATURES,
        n_informative=20,
        noise=1.0,
        random_state=0,
    )
    # Cast features to float32 upfront so every engine sees bit-identical inputs.
    X = X.astype(np.float32)
    y = y.astype(np.float32)
    return X[:NUM_TRAIN], y[:NUM_TRAIN], X[NUM_TRAIN:]


def threshold_down(t64):
    """Largest float32 <= t64: for float32 x, x <= t64 iff x <= threshold_down(t64)."""
    t32 = np.float32(t64)
    if float(t32) > t64:
        t32 = np.nextafter(t32, np.float32(-np.inf))
    return t32


def threshold_lt_as_le(t32):
    """Largest float32 < t32: for finite float32 x, x < t32 iff x <= nextafter(t32, -inf)."""
    return np.nextafter(np.float32(t32), np.float32(-np.inf))


def format_gibbon_float(val):
    v = float(np.float32(val))
    s = f"{abs(v):.9g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    if v < 0.0:
        return f"(0.0 .-. {s})"
    return s


def write_floats(path, X):
    flat = X.reshape(-1)
    # Fast chunked text write
    with open(path, "w") as f:
        for i in range(0, len(flat), 200_000):
            chunk = flat[i : i + 200_000]
            f.write("\n".join(f"{v:.9g}" for v in chunk.tolist()))
            f.write("\n")


def export_xgboost(model, nodes_path, roots_path):
    raw = json.loads(model.get_booster().save_raw(raw_format="json"))
    bs_str = raw["learner"]["learner_model_param"]["base_score"]
    base_score = np.float32(json.loads(bs_str)[0] if bs_str.startswith("[") else float(bs_str))
    trees = raw["learner"]["gradient_booster"]["model"]["trees"]

    nodes = []  # (feature, value_le, left, right)
    roots = []
    splits_meta = []  # (feature, raw_t32)
    for t in trees:
        offset = len(nodes)
        roots.append(offset)
        lc = t["left_children"]
        rc = t["right_children"]
        feat = t["split_indices"]
        cond = t["split_conditions"]
        for i in range(len(lc)):
            if lc[i] == -1:
                nodes.append((-1, np.float32(cond[i]), -1, -1))
            else:
                t32 = np.float32(cond[i])
                splits_meta.append((int(feat[i]), t32))
                nodes.append((int(feat[i]), threshold_lt_as_le(t32), offset + int(lc[i]), offset + int(rc[i])))

    with open(nodes_path, "w") as f:
        for feat, val, l, r in nodes:
            f.write(f"{feat} {float(val):.9g} {l} {r}\n")
    with open(roots_path, "w") as f:
        for rt in roots:
            f.write(f"{rt}\n")

    return {
        "nodes": nodes,
        "roots": roots,
        "base_score": base_score,
        "splits_meta": splits_meta,
        "num_nodes": len(nodes),
        "num_trees": len(roots),
    }


def export_lightgbm(model, nodes_path, roots_path):
    dump = model.booster_.dump_model()
    trees = [ti["tree_structure"] for ti in dump["tree_info"]]
    base_score = np.float32(0.0)

    nodes = []  # (feature, value_le_f32, left, right)
    nodes_f64 = []  # (feature, raw_t64_or_leaf_f64, left, right)
    roots = []
    splits_meta = []  # (feature, t64)

    def add_node(nd):
        idx = len(nodes)
        if "split_feature" not in nd:
            lv64 = float(nd["leaf_value"])
            nodes.append((-1, np.float32(lv64), -1, -1))
            nodes_f64.append((-1, lv64, -1, -1))
            return idx
        feat = int(nd["split_feature"])
        t64 = float(nd["threshold"])
        splits_meta.append((feat, t64))
        # Reserve slot
        nodes.append(None)
        nodes_f64.append(None)
        li = add_node(nd["left_child"])
        ri = add_node(nd["right_child"])
        nodes[idx] = (feat, threshold_down(t64), li, ri)
        nodes_f64[idx] = (feat, t64, li, ri)
        return idx

    for tr in trees:
        roots.append(add_node(tr))

    with open(nodes_path, "w") as f:
        for feat, val, l, r in nodes:
            f.write(f"{feat} {float(val):.9g} {l} {r}\n")
    with open(roots_path, "w") as f:
        for rt in roots:
            f.write(f"{rt}\n")

    return {
        "nodes": nodes,
        "nodes_f64": nodes_f64,
        "roots": roots,
        "base_score": base_score,
        "splits_meta": splits_meta,
        "num_nodes": len(nodes),
        "num_trees": len(roots),
    }


def traverse_ref_f32(nodes, roots, base_score, X, use_naive_thresholds=None):
    """Exact float32 reference traversal matching Gibbon and C."""
    feat = np.array([n[0] for n in nodes], dtype=np.int32)
    val = np.array([n[1] for n in nodes], dtype=np.float32)
    if use_naive_thresholds is not None:
        val = use_naive_thresholds
    left = np.array([n[2] for n in nodes], dtype=np.int32)
    right = np.array([n[3] for n in nodes], dtype=np.int32)

    acc = np.full(len(X), np.float32(base_score), dtype=np.float32)
    rows = np.arange(len(X))
    for rt in roots:
        node = np.full(len(X), rt, dtype=np.int32)
        while True:
            active = feat[node] >= 0
            if not active.any():
                break
            n = node[active]
            go_left = X[rows[active], feat[n]] <= val[n]
            node[active] = np.where(go_left, left[n], right[n])
        acc = (acc + val[node]).astype(np.float32)
    return acc


def traverse_lgb_route_f32_leaf_f64(nodes, nodes_f64, roots, X):
    """LightGBM routing using float32 threshold_down, summing float64 leaf values."""
    feat = np.array([n[0] for n in nodes], dtype=np.int32)
    val32 = np.array([n[1] for n in nodes], dtype=np.float32)
    val64 = np.array([n[1] for n in nodes_f64], dtype=np.float64)
    left = np.array([n[2] for n in nodes], dtype=np.int32)
    right = np.array([n[3] for n in nodes], dtype=np.int32)

    acc = np.zeros(len(X), dtype=np.float64)
    rows = np.arange(len(X))
    for rt in roots:
        node = np.full(len(X), rt, dtype=np.int32)
        while True:
            active = feat[node] >= 0
            if not active.any():
                break
            n = node[active]
            go_left = X[rows[active], feat[n]] <= val32[n]
            node[active] = np.where(go_left, left[n], right[n])
        acc += val64[node]
    return acc


def make_boundary_probes(lib, splits_meta, X_test, max_probes=MAX_PROBES):
    """Craft rows whose split feature sits at or adjacent to split thresholds."""
    step = max(1, (len(splits_meta) * 3) // max_probes)
    chosen = splits_meta[::step]
    rows = []
    for k, (f, t) in enumerate(chosen):
        if lib == "xgboost":
            t32 = np.float32(t)
            vals = (np.nextafter(t32, np.float32(-np.inf)), t32, np.nextafter(t32, np.float32(np.inf)))
        else:
            td = threshold_down(t)
            vals = (td, np.nextafter(td, np.float32(np.inf)), np.float32(t))
        for j, v in enumerate(vals):
            r = X_test[(k * 7 + j) % len(X_test)].copy()
            r[f] = v
            rows.append(r)
    return np.array(rows, dtype=np.float32)


def run_cmd(cmd, cwd=None, env=None, timeout=1800):
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
    wall = time.perf_counter() - t0
    if proc.returncode:
        raise RuntimeError(f"{cmd} failed ({proc.returncode}):\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
    return proc.stdout, wall


def parse_output(stdout, n_rows):
    lines = stdout.splitlines()
    i = next(k for k, line in enumerate(lines) if line.startswith("ITERS:"))
    build_times = [float(l.split()[1]) for l in lines[:i] if l.startswith("SELFTIMED:")]
    fields = {}
    for line in lines[i : i + 4]:
        k, v = line.split(":", 1)
        fields[k.strip()] = float(v.strip())
    pred_lines = [l for l in lines[i + 4 :] if l and not l.startswith("'#")]
    assert len(pred_lines) == n_rows, f"expected {n_rows} predictions, got {len(pred_lines)}"
    hi = np.empty(n_rows, dtype=np.int64)
    lo = np.empty(n_rows, dtype=np.int64)
    for idx, l in enumerate(pred_lines):
        a, b = l.split()
        hi[idx] = int(a)
        lo[idx] = int(b)
    preds = (hi.astype(np.float64) + lo.astype(np.float64) / 1099511627776.0).astype(np.float32)
    return {
        "build_s": build_times[0] if build_times else None,
        "median_s": fields["SELFTIMED"],
        "batch_s": fields["BATCHTIME"],
        "iters": int(fields["ITERS"]),
        "preds": preds,
    }


def time_python(fn, iters):
    # Warmup
    out = fn()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    times.sort()
    return float(times[len(times) // 2]), float(sum(times)), out


def compile_gibbon(gibbon_bin, template_path, work_dir, name, mode, meta, nodes_path, roots_path, env):
    hs_path = work_dir / f"{name}.hs"
    c_path = work_dir / f"{name}_{mode}.c"
    exe_path = work_dir / f"{name}_{mode}"
    src = template_path.read_text()
    src = (
        src.replace("@NODES_FILE@", str(nodes_path))
        .replace("@NUM_NODES@", str(meta["num_nodes"]))
        .replace("@ROOTS_FILE@", str(roots_path))
        .replace("@NUM_TREES@", str(meta["num_trees"]))
        .replace("@NUM_FEATURES@", str(NUM_FEATURES))
        .replace("@BASE_SCORE@", format_gibbon_float(meta["base_score"]))
    )
    hs_path.write_text(src)
    flag = "--packed" if mode == "packed" else "--pointer"
    cmd = [
        str(gibbon_bin),
        flag,
        "--cc=gcc",
        "--to-exe",
        "-o",
        str(exe_path),
        f"--cfile={c_path}",
        str(hs_path),
    ]
    _, compile_s = run_cmd(cmd, cwd=ROOT, env=env)
    return exe_path, c_path, compile_s


def find_gibbon(explicit):
    if explicit:
        return Path(explicit).resolve()
    env_bin = os.environ.get("GIBBON_BIN")
    if env_bin:
        return Path(env_bin).resolve()
    found = shutil.which("gibbon")
    if found:
        return Path(found).resolve()
    raise RuntimeError("Pass --gibbon PATH or set GIBBON_BIN")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--gibbon", default=None)
    ap.add_argument("--threads", type=int, default=min(24, os.cpu_count() or 1))
    ap.add_argument("--work", default=str(WORK))
    ap.add_argument("--results", default=str(RESULTS))
    args = ap.parse_args()

    gibbon_bin = find_gibbon(args.gibbon)
    work_dir = Path(args.work).resolve()
    results_dir = Path(args.results).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    shapes = QUICK_SHAPES if args.quick else FULL_SHAPES
    iters_map = QUICK_ITERS if args.quick else FULL_ITERS
    verify_rows = 10_000 if args.quick else NUM_TEST

    print(f"Generating dataset ({NUM_TRAIN} train, {NUM_TEST} test, {NUM_FEATURES} features)...", flush=True)
    X_train, y_train, X_test = dataset()

    # Compile C baseline once (1-thread and OpenMP)
    baseline_c = HERE / "baseline.c"
    c_bin_1t = work_dir / "baseline_1t"
    c_bin_omp = work_dir / "baseline_omp"
    _, c_compile_1t = run_cmd(["gcc", "-std=gnu11", "-O3", "-flto", str(baseline_c), "-o", str(c_bin_1t), "-lm"])
    _, c_compile_omp = run_cmd(
        ["gcc", "-std=gnu11", "-O3", "-flto", "-fopenmp", str(baseline_c), "-o", str(c_bin_omp), "-lm"]
    )

    # Pre-write shared feature files per batch size (avoids Gibbon readArrayFile overflow)
    all_batches = sorted({b for shape, *_ in shapes for b in iters_map[shape].keys()})
    feat_files = {}
    for b in all_batches:
        p = work_dir / f"features_{b}.txt"
        write_floats(p, X_test[:b])
        feat_files[b] = p

    gibbon_env = os.environ.copy()
    gibbon_env["GIBBONDIR"] = str(ROOT)

    results = {
        "meta": {
            "host": platform.node(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "threads": args.threads,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "xgboost": xgb.__version__,
            "lightgbm": lgb.__version__,
            "num_features": NUM_FEATURES,
            "num_train": NUM_TRAIN,
            "num_test": NUM_TEST,
            "verify_rows": verify_rows,
            "quick": args.quick,
            "c_compile_1t_s": c_compile_1t,
            "c_compile_omp_s": c_compile_omp,
        },
        "models": [],
    }

    tpl_row = HERE / "Forest.hs.in"
    tpl_tree = HERE / "ForestTreeOuter.hs.in"

    for shape_name, n_est, max_depth, num_leaves in shapes:
        for lib in ("xgboost", "lightgbm"):
            model_id = f"{lib}_{shape_name}"
            print(f"\n=== {model_id} (trees={n_est}, depth={max_depth}) ===", flush=True)
            mdir = work_dir / model_id
            mdir.mkdir(parents=True, exist_ok=True)
            nodes_path = mdir / "nodes.txt"
            roots_path = mdir / "roots.txt"

            # Train
            t0 = time.perf_counter()
            if lib == "xgboost":
                model = xgb.XGBRegressor(
                    n_estimators=n_est,
                    max_depth=max_depth,
                    learning_rate=0.05,
                    tree_method="hist",
                    n_jobs=min(8, args.threads),
                    random_state=0,
                )
                model.fit(X_train, y_train)
            else:
                model = lgb.LGBMRegressor(
                    n_estimators=n_est,
                    max_depth=max_depth,
                    num_leaves=num_leaves,
                    learning_rate=0.05,
                    n_jobs=min(8, args.threads),
                    random_state=0,
                    verbose=-1,
                )
                model.fit(X_train, y_train)
            train_s = time.perf_counter() - t0

            # Export
            t0 = time.perf_counter()
            if lib == "xgboost":
                meta = export_xgboost(model, nodes_path, roots_path)
            else:
                meta = export_lightgbm(model, nodes_path, roots_path)
            export_s = time.perf_counter() - t0
            print(
                f"  trained in {train_s:.2f}s, exported {meta['num_nodes']} nodes ({meta['num_trees']} trees) in {export_s:.2f}s",
                flush=True,
            )

            # Compile Gibbon engines (packed first, then pointer)
            gib_exes = {}
            compile_times = {}
            for variant, tpl in (("row", tpl_row), ("tree", tpl_tree)):
                for mode in ("packed", "pointer"):
                    key = f"gibbon_{mode}_{variant}"
                    exe, _, cs = compile_gibbon(
                        gibbon_bin, tpl, mdir, f"forest_{variant}", mode, meta, nodes_path, roots_path, gibbon_env
                    )
                    gib_exes[key] = exe
                    compile_times[key] = cs
            print(
                f"  compiled Gibbon: " + ", ".join(f"{k}={v:.2f}s" for k, v in compile_times.items()),
                flush=True,
            )

            # Correctness & boundary probes
            probes = make_boundary_probes(lib, meta["splits_meta"], X_test)
            X_verify = np.vstack([X_test[:verify_rows], probes])
            verify_file = mdir / "verify_features.txt"
            write_floats(verify_file, X_verify)

            if lib == "xgboost":
                booster = model.get_booster()
                booster.set_param({"nthread": 1})
                ref_lib = booster.inplace_predict(X_verify)
                ref_f32 = traverse_ref_f32(meta["nodes"], meta["roots"], meta["base_score"], X_verify)
                # Naive <= check on boundary probes
                naive_vals = np.array(
                    [
                        np.nextafter(n[1], np.float32(np.inf)) if n[0] >= 0 else n[1]
                        for n in meta["nodes"]
                    ],
                    dtype=np.float32,
                )
                naive_probes = traverse_ref_f32(
                    meta["nodes"], meta["roots"], meta["base_score"], probes, use_naive_thresholds=naive_vals
                )
                ref_probes = booster.inplace_predict(probes)
                naive_mismatches = int(np.sum(naive_probes != ref_probes))
                routing_err = float(np.max(np.abs(ref_f32 - ref_lib)))
            else:
                booster = model.booster_
                ref_lib = booster.predict(X_verify, num_threads=1)
                ref_f32 = traverse_ref_f32(meta["nodes"], meta["roots"], meta["base_score"], X_verify)
                route_f32_leaf_f64 = traverse_lgb_route_f32_leaf_f64(
                    meta["nodes"], meta["nodes_f64"], meta["roots"], X_verify
                )
                routing_err = float(np.max(np.abs(route_f32_leaf_f64 - ref_lib)))
                # Naive round-to-nearest float32 threshold routing check on probes
                naive_nodes = [
                    (n[0], np.float32(n[1]), n[2], n[3]) if n[0] >= 0 else n for n in meta["nodes_f64"]
                ]
                naive_route_probes = traverse_lgb_route_f32_leaf_f64(
                    naive_nodes, meta["nodes_f64"], meta["roots"], probes
                )
                ref_probes = booster.predict(probes, num_threads=1)
                naive_mismatches = int(np.sum(naive_route_probes != ref_probes))

            assert routing_err == 0.0, f"{model_id}: routing_err={routing_err}"

            # Verify every compiled engine on X_verify (held-out + boundary probes)
            verify_results = {
                "held_out_rows": verify_rows,
                "boundary_probes": len(probes),
                "routing_max_abs_err": routing_err,
                "naive_threshold_probe_mismatches": naive_mismatches,
                "engines": {},
            }

            def record_verify(eng_name, preds):
                diff_f32 = np.abs(preds.astype(np.float64) - ref_f32.astype(np.float64))
                diff_lib = np.abs(preds.astype(np.float64) - ref_lib.astype(np.float64))
                rel_lib = diff_lib / np.maximum(np.abs(ref_lib.astype(np.float64)), 1e-6)
                exact_f32 = int(np.sum(preds == ref_f32))
                max_f32 = float(np.max(diff_f32))
                max_lib = float(np.max(diff_lib))
                max_rel = float(np.max(rel_lib))
                # Every compiled engine must match float32 reference bit-for-bit (or 0.0)
                assert max_f32 == 0.0, f"{model_id} {eng_name}: max_f32={max_f32} (exact={exact_f32}/{len(preds)})"
                if lib == "xgboost":
                    assert max_lib == 0.0, f"{model_id} {eng_name}: max_lib={max_lib}"
                verify_results["engines"][eng_name] = {
                    "exact_vs_f32": exact_f32,
                    "total_rows": len(preds),
                    "max_abs_err_vs_f32": max_f32,
                    "max_abs_err_vs_lib": max_lib,
                    "max_rel_err_vs_lib": max_rel,
                }

            # Verify C engines
            for cname, cbin, cmode, cth in (
                ("c_row_1t", c_bin_1t, "row", 1),
                ("c_tree_1t", c_bin_1t, "tree", 1),
                (f"c_row_{args.threads}t", c_bin_omp, "row", args.threads),
            ):
                out, _ = run_cmd(
                    [
                        str(cbin),
                        str(nodes_path),
                        str(meta["num_nodes"]),
                        str(roots_path),
                        str(meta["num_trees"]),
                        f"{float(meta['base_score']):.9g}",
                        str(verify_file),
                        str(len(X_verify)),
                        str(NUM_FEATURES),
                        "1",
                        cmode,
                        str(cth),
                    ]
                )
                record_verify(cname, parse_output(out, len(X_verify))["preds"])

            # Verify Gibbon engines
            for gname, gexe in gib_exes.items():
                out, _ = run_cmd(
                    [
                        str(gexe),
                        "--array-input",
                        str(verify_file),
                        "--array-input-length",
                        str(len(X_verify) * NUM_FEATURES),
                        "--size-param",
                        str(len(X_verify)),
                        "--iterate",
                        "1",
                    ]
                )
                record_verify(gname, parse_output(out, len(X_verify))["preds"])

            print(
                f"  verified {len(X_verify)} rows ({verify_rows} held-out + {len(probes)} probes): "
                f"0 mismatches (naive threshold would miss {naive_mismatches} probes)",
                flush=True,
            )

            # Timed runs per batch size
            timings = {}
            build_times_by_engine = {}
            for batch, n_iters in iters_map[shape_name].items():
                Xb = np.ascontiguousarray(X_test[:batch], dtype=np.float32)
                f_file = feat_files[batch]
                bt = {}

                # Reference library timings (1-thread and N-thread)
                # Note: XGBoost caches predictions per DMatrix instance, so we use
                # booster.inplace_predict(Xb) which runs uncached inference directly
                # on the contiguous float32 NumPy array with no DMatrix copy overhead.
                if lib == "xgboost":
                    booster = model.get_booster()
                    for th in (1, args.threads):
                        booster.set_param({"nthread": th})
                        med, tot, _ = time_python(lambda: booster.inplace_predict(Xb), n_iters)
                        bt[f"xgb_{th}t"] = {"median_s": med, "ns_per_row": med * 1e9 / batch, "iters": n_iters}
                else:
                    booster = model.booster_
                    for th in (1, args.threads):
                        med, tot, _ = time_python(lambda: booster.predict(Xb, num_threads=th), n_iters)
                        bt[f"lgb_{th}t"] = {"median_s": med, "ns_per_row": med * 1e9 / batch, "iters": n_iters}

                # C AoS timings
                for cname, cbin, cmode, cth in (
                    ("c_row_1t", c_bin_1t, "row", 1),
                    ("c_tree_1t", c_bin_1t, "tree", 1),
                    (f"c_row_{args.threads}t", c_bin_omp, "row", args.threads),
                ):
                    out, _ = run_cmd(
                        [
                            str(cbin),
                            str(nodes_path),
                            str(meta["num_nodes"]),
                            str(roots_path),
                            str(meta["num_trees"]),
                            f"{float(meta['base_score']):.9g}",
                            str(f_file),
                            str(batch),
                            str(NUM_FEATURES),
                            str(n_iters),
                            cmode,
                            str(cth),
                        ]
                    )
                    res = parse_output(out, batch)
                    bt[cname] = {"median_s": res["median_s"], "ns_per_row": res["median_s"] * 1e9 / batch, "iters": n_iters}

                # Gibbon timings
                for gname, gexe in gib_exes.items():
                    out, _ = run_cmd(
                        [
                            str(gexe),
                            "--array-input",
                            str(f_file),
                            "--array-input-length",
                            str(batch * NUM_FEATURES),
                            "--size-param",
                            str(batch),
                            "--iterate",
                            str(n_iters),
                        ]
                    )
                    res = parse_output(out, batch)
                    bt[gname] = {
                        "median_s": res["median_s"],
                        "ns_per_row": res["median_s"] * 1e9 / batch,
                        "build_s": res["build_s"],
                        "iters": n_iters,
                    }
                    if gname not in build_times_by_engine and res["build_s"] is not None:
                        build_times_by_engine[gname] = res["build_s"]

                timings[str(batch)] = bt
                summary_str = " | ".join(f"{k}={v['ns_per_row']:.0f}ns" for k, v in bt.items())
                print(f"  batch={batch:>6}: {summary_str}", flush=True)

            results["models"].append(
                {
                    "id": model_id,
                    "library": lib,
                    "shape": shape_name,
                    "n_estimators": n_est,
                    "max_depth": max_depth,
                    "num_nodes": meta["num_nodes"],
                    "num_trees": meta["num_trees"],
                    "train_s": train_s,
                    "export_s": export_s,
                    "compile_s": compile_times,
                    "forest_build_s": build_times_by_engine,
                    "verify": verify_results,
                    "timings": timings,
                }
            )

            # Save incrementally (keep --quick output separate from full results.json)
            results_file = results_dir / ("results_quick.json" if args.quick else "results.json")
            with open(results_file, "w") as f:
                json.dump(results, f, indent=2)

    print(f"\nSaved results to {results_file}", flush=True)


if __name__ == "__main__":
    main()
