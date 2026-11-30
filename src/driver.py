import os
import json
import subprocess
from pathlib import Path
from datetime import datetime

FOLD_RES = "results/"

# If True, also run N-ESPRESSO-R "as is" (default degree bound B) alongside the
# matched-B run, in the SAME pass, under a distinct label. This captures both the
# same-objective comparison AND the standalone scalable setup without a second
# (expensive) run of the exact/Adam algorithms. Set False to do matched-B only.
RUN_R_ASIS = True

# Full per-edge p_final is only saved for these (alpha, lambd) cells -- saving
# it for every cell in the type_id=1 grid (6x9x3 datasets x 5 runs x 4 methods)
# produces massive JSON logs even on small graphs. These points must match
# run_experiments.py's OPERATING_ALPHA/OPERATING_LAMBDA (and any extra points
# driver_gd_vs_exact.py/gradient_convergence.py need reused) -- every OTHER
# cell still logs a compact p_summary (histogram/decisiveness), just not the
# full m-length vector.
SAVE_P_FINAL_POINTS = {(1.0, 0.25), (0.1, 0.05)}

def run_experiments(type_id=1):
    # --- EXPERIMENT CONFIGURATION ---
    if type_id == 1:
        print("Running Standard Experiments (Type 1)")
        datasets = ["bitcoin_otc", "college_msg", "eu_email"]
        alphas = [0.001, 0.1, 1.0, 10.0, 100, 1000]
        lambdas = [0.00005, 0.0005, 0.005, 0.05, 0.5, 5, 50, 500, 5000]
        runs_per_algo = 3
        p0 = 0.05
        output_dir = os.path.join(FOLD_RES, "hyperparam_sensitivity")
    elif type_id == 2:
        print("Running Scalability Tests (Type 2)")
        datasets = ["pokec"]
        alphas = [10] # Selected alpha/lambda for scalability
        lambdas = [0.1]
        runs_per_algo = 1
        p0 = 0.05
        output_dir = os.path.join(FOLD_RES, "largedata")
    else:
        print(f"Unknown type_id: {type_id}")
        return

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Check for datasets and download if missing
    for ds in datasets:
        ds_file = Path(f"data/{ds}.txt")
        if not ds_file.exists():
            print(f"Dataset {ds} not found. Downloading...")
            subprocess.run(["python", "download_datasets.py", ds], check=True)
            if not ds_file.exists():
                print(f"Error: Failed to download {ds}")
                continue

    # NEW PARAMETER: Maximum allowed iterations for n-espresso-r
    app_max_iterations = 20
    
    tmp_json = os.path.join(FOLD_RES, "tmp_run_metrics.json")

    # Unique per-invocation stamp so reruns never overwrite previous results.
    run_stamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    for ds in datasets:
        ds_flag = "--dataset" if not ds.endswith(".txt") else "--input"
        ds_results_dir = os.path.join(output_dir, ds)
        Path(ds_results_dir).mkdir(parents=True, exist_ok=True)
        master_json_path = os.path.join(ds_results_dir, f"results_type{type_id}_{run_stamp}.json")
        master_log = []
        
        for alpha in alphas:
            for lambd in lambdas:
                print(f"\n{'='*50}")
                print(f"EXPERIMENT: Dataset={ds} | Alpha={alpha} | Lambda={lambd}")
                print(f"{'='*50}")

                save_p_final = type_id == 1 and (alpha, lambd) in SAVE_P_FINAL_POINTS

                # ----------------------------------------------------
                # 1. Exact N-ESPRESSO
                # ----------------------------------------------------
                print(f">>> Running Exact N-ESPRESSO ({runs_per_algo} runs)")
                cmd = [
                    "python", "n-espresso.py", 
                    ds_flag, ds, 
                    "--alpha", str(alpha), "-l", str(lambd), "--p0", str(p0),
                    "--runs", str(runs_per_algo), "--json_log", tmp_json,
                    "-i", str(app_max_iterations),
                    "-q"
                ]
                # Type 1 saves p_final for the first run, Type 2 does not.
                if save_p_final: cmd.append("--save_p_json")
                
                subprocess.run(cmd, check=True)
                
                with open(tmp_json, "r") as f:
                    runs_data = json.load(f)
                
                gamma_found = runs_data[0]["parameters"]["gamma"]
                wmax_found = runs_data[0]["parameters"]["W_max"]
                print(f"    -> Extracted theoretical Gamma: {gamma_found:.4f} (W_max={wmax_found})")
                master_log.extend(runs_data)
                os.remove(tmp_json)

                # --- NEW LOGIC: Calculate Nesp Iterations ---
                nesp_iters = int(sum(r["metrics"]["iterations"] for r in runs_data) / len(runs_data))

                # CAP ADAM ITERATIONS: 1.5x the N-espresso iterations
                adam_iters = max(1, app_max_iterations)
                

                # ----------------------------------------------------
                # 2. ADAM GD METHOD
                # ----------------------------------------------------
                print(f">>> Running ADAM ESPRESSO ({runs_per_algo} runs | Forced Gamma={gamma_found:.4f})")
                cmd = [
                    "python", "espresso.py", 
                    ds_flag, ds,
                    "--alpha_wk", str(alpha), "-l", str(lambd), "-g", str(gamma_found),
                    "--p0", str(p0),
                    "--runs", str(runs_per_algo), "--json_log", tmp_json,
                    "-i", str(adam_iters),
                    "-q"
                ]
                if save_p_final: cmd.append("--save_p_json")
                
                subprocess.run(cmd, check=True)
                
                with open(tmp_json, "r") as f:
                    runs_data = json.load(f)
                master_log.extend(runs_data)
                os.remove(tmp_json)

                # Type 2 specific app_iters logic
                if type_id == 2:
                    app_iters = nesp_iters
                else:
                    app_iters = max(1, int(min(app_max_iterations, nesp_iters)))

                # ----------------------------------------------------
                # 3. N-ESPRESSO-R (RISTRETTO) — the scalable variant we evaluate
                # ----------------------------------------------------
                # Matched-B: B = |W_max| from the exact run above, so R optimizes the
                # SAME objective (same gamma, L) as n-espresso and Adam.
                # As-is: default degree bound B = 2*(d_max-1), the standalone scalable
                # setup. Distinct labels keep the two separable at aggregation time.
                r_configs = [("n-espresso-r", str(wmax_found))]   # (label, B; "" = default bound)
                if RUN_R_ASIS:
                    r_configs.append(("n-espresso-r-asis", ""))

                for r_label, r_B in r_configs:
                    print(f">>> Running {r_label} ({runs_per_algo} runs)")
                    cmd = [
                        "python", "n-espresso-r.py",
                        ds_flag, ds,
                        "--alpha", str(alpha), "-l", str(lambd), "--p0", str(p0),
                        "--runs", str(runs_per_algo), "--json_log", tmp_json,
                        "-i", str(app_iters),
                        "--label", r_label,
                        "-q"
                    ]
                    if r_B:
                        cmd.extend(["--B", r_B])
                    if type_id == 2:
                        cmd.extend(["-s", "20", "--phi", "10"])
                    if save_p_final:
                        cmd.append("--save_p_json")

                    subprocess.run(cmd, check=True)

                    with open(tmp_json, "r") as f:
                        runs_data = json.load(f)
                    master_log.extend(runs_data)
                    os.remove(tmp_json)

                # IMMEDIATELY SAVE THE MASTER LOG TO DISK
                with open(master_json_path, "w") as f:
                    json.dump(master_log, f, indent=4)

    print(f"\nALL EXPERIMENTS COMPLETE! Results saved to: {output_dir}")


# ---------------------------------------------------------------------------
# Iteration-matched convex/non-convex solution comparison (appendix table)
# ---------------------------------------------------------------------------
# For each (dataset, setting) we run n-espresso.py first as the ANCHOR: it
# sets the iteration count (via its own convergence check) and gamma (auto-
# derived for "convex", explicitly overridden for "non-convex"). espresso.py
# and n-espresso-r.py are then run CAPPED to that same iteration count and
# with that SAME gamma passed explicitly, so all three optimize the literal
# same objective and p_final differences measure algorithmic/discretization
# behavior only -- not a gamma mismatch from each algorithm deriving gamma
# independently (n-espresso from W_max, ristretto from the degree-only bound
# B, which differ). Every subprocess runs under the shared wall-budget helper
# since the new large/dense datasets can be slow even to set up.
#
# Adam (espresso.py) is deliberately capped to n-espresso's iteration count
# for computational feasibility -- it would need far more iterations to reach
# its own convergence tolerance. This is a stated experimental choice, not a
# claim that Adam has converged at that cap.
SOLCMP_DATASETS = ["twitch_gamers", "gemsec_facebook", "wiki-talk", "pokec"]
SOLCMP_SETTINGS = {
    "convex": None,        # n-espresso auto-derives gamma (>= convexity threshold)
    "non-convex": 0.1,     # explicit gamma_override, passed identically to all three
}
SOLCMP_ALPHA = 1.0
SOLCMP_LAMBD = 0.05


def _solcmp_read_p_final(json_log_path):
    """Load a --save_p_json log's first run entry + its p_final as a dict
    keyed by sorted (u, v) int tuples (all three scripts write "u,v" string
    keys in the same format)."""
    import json as _json
    with open(json_log_path) as f:
        data = _json.load(f)
    entry = data[0]
    p = {}
    for key, val in entry.get("p_final", {}).items():
        a, b = key.split(",")
        p[tuple(sorted((int(a), int(b))))] = float(val)
    return entry, p


def _solcmp_similarity(p_a, p_b):
    import numpy as np
    from scipy.stats import pearsonr, spearmanr
    edges = sorted(set(p_a) & set(p_b))
    if len(edges) < 2:
        return None
    a = np.array([p_a[e] for e in edges])
    b = np.array([p_b[e] for e in edges])
    pearson_r, _ = pearsonr(a, b)
    spearman_r, _ = spearmanr(a, b)
    return {
        "n_edges_compared": len(edges),
        "pearson_r": float(pearson_r), "spearman_r": float(spearman_r),
        "l1": float(np.abs(a - b).mean()), "l2": float(np.sqrt(((a - b) ** 2).mean())),
    }


def run_solution_comparison(rest):
    """driver.py --type solution-compare -- see module-level comment above
    this function for the full design rationale."""
    import argparse
    from common import ensure_dataset, subprocess_with_wall_budget

    ap = argparse.ArgumentParser(
        prog="driver.py --type solution-compare",
        description="Iteration-matched convex/non-convex 3-way solution "
                    "comparison: n-espresso.py sets the iteration cap + "
                    "gamma, espresso.py/n-espresso-r.py are capped to match.")
    ap.add_argument("--datasets", nargs="+", default=SOLCMP_DATASETS)
    ap.add_argument("--settings", nargs="+", choices=list(SOLCMP_SETTINGS),
                     default=list(SOLCMP_SETTINGS))
    ap.add_argument("--alpha", type=float, default=SOLCMP_ALPHA)
    ap.add_argument("--lambd", type=float, default=SOLCMP_LAMBD)
    ap.add_argument("--p0", type=float, default=0.05)
    ap.add_argument("--n-espresso-iters", type=int, default=50,
                     help="max -i passed to the anchor n-espresso.py run "
                          "(iteration cap; use a small value for a smoke test)")
    ap.add_argument("--budget-s", type=float, default=3600.0,
                     help="wall-clock budget per subprocess (seconds)")
    ap.add_argument("--r-sample-size", type=int, default=None,
                     help="override n-espresso-r's -s/--sample_size (default: n-espresso-r's own "
                          "default of 10). Lower values cut its per-iteration dense-edge "
                          "resampling cost roughly linearly -- use this on large/dense graphs "
                          "where n-espresso-r's per-iteration cost dominates the iteration count.")
    ap.add_argument("--r-phi", default=None,
                     help="override n-espresso-r's --phi (default: n-espresso-r's own 'auto'). "
                          "Pass an explicit integer to bypass the auto-phi estimate.")
    ap.add_argument("--out-dir", default=os.path.join(FOLD_RES, "solution_comparison"))
    args = ap.parse_args(rest)

    for ds in args.datasets:
        ensure_dataset(ds)

    def ds_flag(ds):
        return "--input" if ds.endswith(".txt") else "--dataset"

    for dataset in args.datasets:
        out_dir = Path(args.out_dir) / dataset
        out_dir.mkdir(parents=True, exist_ok=True)

        for setting in args.settings:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            tag = f"{dataset}_{setting}_{stamp}"
            gamma_override = SOLCMP_SETTINGS[setting]
            print(f"\n{'='*60}\nsolution-compare: {dataset} / {setting}\n{'='*60}", flush=True)

            record = {
                "dataset": dataset, "setting": setting,
                "alpha": args.alpha, "lambd": args.lambd,
                "gamma": None, "gamma_source": None, "iteration_cap": None,
                "runs": {}, "similarity": {}, "objective": {},
            }

            # --- 1. n-espresso.py: the anchor run ---------------------------
            n_log = out_dir / f"nespresso_{tag}.json"
            cmd = ["python", "n-espresso.py", ds_flag(dataset), dataset,
                   "--alpha", str(args.alpha), "-l", str(args.lambd), "--p0", str(args.p0),
                   "-i", str(args.n_espresso_iters), "--runs", "1", "-q",
                   "--save_p_json", "--json_log", str(n_log)]
            if gamma_override is not None:
                cmd += ["--gamma_override", str(gamma_override)]
            res = subprocess_with_wall_budget(cmd, args.budget_s, f"nespresso_{tag}", out_dir)
            record["runs"]["n-espresso"] = {"status": res["status"], "wall_s": res["wall_s"],
                                             "peak_rss_gb": res["peak_rss_gb"]}
            if res["status"] != "success" or not n_log.exists():
                print(f"  n-espresso {res['status'].upper()} -- skipping espresso/ristretto "
                      f"for this cell", flush=True)
                with open(out_dir / f"solcmp_{tag}.json", "w") as f:
                    json.dump(record, f, indent=2)
                continue

            n_entry, p_n = _solcmp_read_p_final(n_log)
            gamma_used = n_entry["parameters"]["gamma"]
            iters_done = n_entry["metrics"]["iterations"]
            record["gamma"] = gamma_used
            record["gamma_source"] = "n-espresso auto" if gamma_override is None else "explicit override"
            record["iteration_cap"] = iters_done
            record["runs"]["n-espresso"].update({
                "iterations": iters_done,
                "runtime_optimization": n_entry["metrics"]["runtime_optimization"],
            })
            # n-espresso's history is the EXACT objective every iteration (full CN
            # triangle listing, no sampling) -- history[-1] is F(p_final), no extra
            # evaluation needed. This is the anchor value the other two are judged
            # against.
            record["objective"]["n-espresso"] = n_entry["metrics"]["history"][-1]
            print(f"  n-espresso: {iters_done} iters, gamma={gamma_used:.6g}, "
                  f"F={record['objective']['n-espresso']:.6g}, "
                  f"{n_entry['metrics']['runtime_optimization']:.1f}s", flush=True)

            # --- 2. espresso.py (Adam), capped to iters_done, same gamma ----
            e_log = out_dir / f"espresso_{tag}.json"
            cmd = ["python", "espresso.py", ds_flag(dataset), dataset,
                   "--alpha_wk", str(args.alpha), "-l", str(args.lambd),
                   "-g", str(gamma_used), "--p0", str(args.p0),
                   "-i", str(iters_done), "--force_iters", "--runs", "1", "-q",
                   "--save_p_json", "--json_log", str(e_log)]
            res = subprocess_with_wall_budget(cmd, args.budget_s, f"espresso_{tag}", out_dir)
            record["runs"]["espresso"] = {"status": res["status"], "wall_s": res["wall_s"],
                                           "peak_rss_gb": res["peak_rss_gb"]}
            if res["status"] == "success" and e_log.exists():
                e_entry, p_e = _solcmp_read_p_final(e_log)
                record["runs"]["espresso"].update({
                    "iterations": e_entry["metrics"]["iterations"],
                    "runtime_optimization": e_entry["metrics"]["runtime_optimization"],
                })
                # espresso.py's history is also the exact objective every iteration
                # (same full CN triangle arrays, just Adam steps instead of mirror
                # descent) -- history[-1] = F(p_final) directly, no off-by-one.
                record["objective"]["espresso"] = e_entry["metrics"]["history"][-1]
                record["similarity"]["n_vs_espresso"] = _solcmp_similarity(p_n, p_e)
                print(f"  espresso: {e_entry['metrics']['iterations']} iters "
                      f"(capped at {iters_done}), "
                      f"F={record['objective']['espresso']:.6g} "
                      f"(anchor F={record['objective']['n-espresso']:.6g}), "
                      f"{e_entry['metrics']['runtime_optimization']:.1f}s", flush=True)
            else:
                print(f"  espresso {res['status'].upper()}", flush=True)

            # --- 3. n-espresso-r.py (ristretto) -- DROPPED ------------------
            # Ristretto is too slow on the large solution-compare datasets to
            # finish in a reasonable wall-clock budget; skipped here entirely.
            # parse_solution_comparison_table.py already renders "--" for any
            # algo missing from record["runs"]/record["objective"], so this
            # degrades cleanly for table generation.
            print("  n-espresso-r: SKIPPED (dropped from solution-compare)", flush=True)

            with open(out_dir / f"solcmp_{tag}.json", "w") as f:
                json.dump(record, f, indent=2)

    print(f"\nDONE. Results under {args.out_dir}")


# ---------------------------------------------------------------------------
# Wall-budgeted hard-STC baselines on the large datasets
# ---------------------------------------------------------------------------
STCSCALE_DATASETS = ["twitch_gamers", "gemsec_facebook", "wiki-talk", "pokec"]
STCSCALE_METHODS = ["greedy", "bucketing", "vertex_cover"]


def run_stc_scalability(rest):
    """driver.py --type stc-scalability

    Wall-budgeted hard-STC baselines (greedy/bucketing/vertex_cover) on the
    large datasets, for RQ:hardConsistency/RQ:informedSTC. vertex_cover_stc's
    O(sum deg^2) wedge enumeration and bucketing_stc's networkx Louvain are
    not safe to run unguarded on these -- run_experiments.py's in-process
    path skips anything in common.LARGE_DATASETS and points here instead.
    Non-success cells (timeout/oom/error) still get a row; the parse_*_table
    scripts render them as "timeout"/"oom" rather than failing the whole table
    (consistent with, and reinforcing, the paper's scalability narrative)."""
    import argparse
    from common import ensure_dataset, subprocess_with_wall_budget

    ap = argparse.ArgumentParser(
        prog="driver.py --type stc-scalability",
        description="Wall-budgeted greedy/bucketing/vertex_cover STC "
                    "baselines on the large datasets.")
    ap.add_argument("--datasets", nargs="+", default=STCSCALE_DATASETS)
    ap.add_argument("--methods", nargs="+", choices=STCSCALE_METHODS,
                     default=STCSCALE_METHODS)
    ap.add_argument("--budget-s", type=float, default=3600.0,
                     help="wall-clock budget per (dataset, method) (seconds)")
    ap.add_argument("--out-dir", default=None,
                     help="default: results/largedata/stc_scalability if every "
                          "--datasets entry is in common.LARGE_DATASETS, "
                          "results/smalldata/stc_scalability if none are -- pass "
                          "explicitly for a mixed small/large --datasets list")
    ap.add_argument("--solcmp-dir", default=os.path.join(FOLD_RES, "solution_comparison"),
                     help="where to look for 'solution-compare' p_finals to also run "
                          "p_e-informed greedy/vertex_cover (for RQ:informedSTC) -- "
                          "skipped for a (dataset, algo, setting) combo if none found")
    ap.add_argument("--informed-settings", nargs="+", default=["convex"],
                     choices=list(SOLCMP_SETTINGS),
                     help="which solution-compare setting(s)' p_final to use as the "
                          "informed weight source -- pass both to compare convex vs. "
                          "non-convex informed-STC regimes")
    ap.add_argument("--informed-algos", nargs="+", default=["nespresso"],
                     choices=["nespresso", "espresso"],
                     help="which solution-compare solver's p_final to use as the "
                          "informed weight source -- pass both to also inform STC "
                          "baselines with the Adam (espresso.py) solution, as a "
                          "baseline comparison alongside n-espresso")
    ap.add_argument("--lp1-dir",
                    default=os.path.join(FOLD_RES, "lp1_baseline", "scores"),
                    help="directory containing lp1_<dataset>.json score artifacts; "
                         "when present, run tie-controlled LP1-informed baselines")
    ap.add_argument("--lp1-tie-seeds", nargs="+", type=int,
                    default=list(range(130, 160)),
                    help="registered tie-breaking seeds for LP1's tied levels")
    args = ap.parse_args(rest)

    from common import LARGE_DATASETS

    for ds in args.datasets:
        ensure_dataset(ds)

    if args.out_dir is not None:
        out_dir = Path(args.out_dir)
    elif all(d in LARGE_DATASETS for d in args.datasets):
        out_dir = Path(FOLD_RES, "largedata", "stc_scalability")
    elif not any(d in LARGE_DATASETS for d in args.datasets):
        out_dir = Path(FOLD_RES, "smalldata", "stc_scalability")
    else:
        raise SystemExit("--datasets mixes small and large datasets -- pass "
                          "--out-dir explicitly to pick where results land")
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    summary_path = out_dir / f"stc_scalability_{stamp}.json"

    # methods that participate in RQ:informedSTC (matches run_experiments.py's
    # Q3 block, which also only uses greedy/vertex_cover, not bucketing)
    INFORMED_METHODS = {"greedy", "vertex_cover"}

    def find_p_final(dataset, algo, setting):
        pattern = f"{algo}_{dataset}_{setting}_*.json"
        matches = sorted(Path(args.solcmp_dir, dataset).glob(pattern),
                         key=lambda p: p.stat().st_mtime) if Path(args.solcmp_dir, dataset).exists() else []
        return matches[-1] if matches else None

    # ("nespresso", "convex") keeps the original plain "p_e" weight_src tag
    # (backward compatible with already-synced HPC logs); every other combo
    # gets a qualified "p_e:<algo>:<setting>" tag so it doesn't collide.
    def weight_src_for(algo, setting):
        return "p_e" if (algo, setting) == ("nespresso", "convex") else f"p_e:{algo}:{setting}"

    def run_one(dataset, method, weight_src, weights_json=None, tie_seeds=None):
        tag = f"{dataset}_{method}_{weight_src}_{stamp}"
        label_path = out_dir / f"labels_{tag}.txt"
        metrics_json = out_dir / f"metrics_{tag}.json"
        cmd = ["python", "stc_baselines.py", "--dataset", dataset,
               "--method", method, "--metrics_json", str(metrics_json),
               str(label_path)]
        if weights_json is not None:
            cmd += ["--weights_json", str(weights_json)]
        if tie_seeds:
            cmd += ["--tie-seeds"] + [str(seed) for seed in tie_seeds]
        print(f"\n=== {dataset} / {method} / weight_src={weight_src} ===\n"
              f"    {' '.join(cmd)}", flush=True)
        res = subprocess_with_wall_budget(cmd, args.budget_s, tag, out_dir)

        row = {
            "dataset": dataset, "method": method, "weight_src": weight_src,
            "status": res["status"], "returncode": res["returncode"],
            "wall_s": res["wall_s"], "peak_rss_gb": res["peak_rss_gb"],
            "budget_s": args.budget_s,
            "n_edges": None, "n_strong": None, "prevalence": None, "runtime_s": None,
            "stderr_tail": res["stderr_tail"],
            "labels": str(label_path), "metrics_json": str(metrics_json),
        }
        if res["status"] == "success" and metrics_json.exists():
            with open(metrics_json) as f:
                m = json.load(f)
            row.update({"n_edges": m["n_edges"], "n_strong": m["n_strong"],
                        "prevalence": m["prevalence"], "runtime_s": m["runtime_s"]})
            for field in ("n_strong_mean", "n_strong_std", "n_strong_min",
                          "n_strong_max", "tie_replicates", "precompute_s"):
                if field in m:
                    row[field] = m[field]

        prss = f"{row['peak_rss_gb']:.2f}" if row["peak_rss_gb"] is not None else "  -  "
        print(f"    -> {res['status'].upper():9s} wall={res['wall_s']:.1f}s "
              f"peak_rss={prss} GB", flush=True)
        return row

    rows = []
    for dataset in args.datasets:
        lp1_log = Path(args.lp1_dir) / f"lp1_{dataset}.json"
        if not lp1_log.exists():
            lp1_log = None
        p_final_logs = {}
        for algo in args.informed_algos:
            for setting in args.informed_settings:
                log = find_p_final(dataset, algo, setting)
                if log is None:
                    print(f"\n[{dataset}] no solution-compare '{setting}' p_final "
                          f"found for algo={algo} under {args.solcmp_dir} -- its "
                          f"RQ:informedSTC rows will be skipped for this dataset "
                          f"(run `driver.py --type solution-compare` first for that).",
                          flush=True)
                p_final_logs[(algo, setting)] = log

        for method in args.methods:
            rows.append(run_one(dataset, method, "w"))
            with open(summary_path, "w") as f:      # incremental
                json.dump({"budget_s": args.budget_s, "rows": rows}, f, indent=2)

            if method in INFORMED_METHODS:
                for (algo, setting), log in p_final_logs.items():
                    if log is None:
                        continue
                    rows.append(run_one(dataset, method, weight_src_for(algo, setting),
                                         weights_json=log))
                    with open(summary_path, "w") as f:
                        json.dump({"budget_s": args.budget_s, "rows": rows}, f, indent=2)
                if lp1_log is not None:
                    rows.append(run_one(
                        dataset, method, "lp1", weights_json=lp1_log,
                        tie_seeds=args.lp1_tie_seeds))
                    with open(summary_path, "w") as f:
                        json.dump({"budget_s": args.budget_s, "rows": rows}, f, indent=2)

    from summarize_stc_scalability import summarize as summarize_stc_scalability
    augmented = summarize_stc_scalability(summary_path, args.solcmp_dir)
    with open(summary_path, "w") as f:
        json.dump(augmented, f, indent=2)

    print(f"\nSaved: {summary_path}")


# ---------------------------------------------------------------------------
# Local-only diagnosis + backfill of whatever stc-scalability data has
# already been synced from the cluster, made re-runnable instead of
# hand-executed once per cluster run.
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Wall-budgeted gradient-error runs on the large datasets
# ---------------------------------------------------------------------------
GRADCONV_SCALE_DATASETS = ["twitch_gamers", "gemsec_facebook", "wiki-talk", "pokec"]


def run_grad_convergence_scalability(rest):
    """driver.py --type grad-convergence-scalability

    Wall-budgets `gradient_convergence.py` (Experiment B: sampled-vs-exact
    gradient accuracy for N-ESPRESSO-R) per large dataset, one subprocess
    each. The existing "grad-convergence" mnemonic keeps running the 3 small
    datasets unguarded exactly as before -- this mirrors the existing
    "hyperparam" vs "scalability" split. Each dataset needs a converged p
    from `driver.py --type solution-compare` first (gradient_convergence.py's
    load_converged_p falls back to that when a dataset isn't in the §1a
    hyperparam grid); a missing one is reported as an "error" status row
    rather than crashing the whole sweep."""
    import argparse
    from common import ensure_dataset, subprocess_with_wall_budget

    ap = argparse.ArgumentParser(
        prog="driver.py --type grad-convergence-scalability",
        description="Wall-budgeted gradient_convergence.py runs, one "
                    "subprocess per large dataset.")
    ap.add_argument("--datasets", nargs="+", default=GRADCONV_SCALE_DATASETS)
    ap.add_argument("--sample-sizes", nargs="+", default=["10", "15", "20", "25"])
    ap.add_argument("--seeds", nargs="+", default=[str(s) for s in range(1, 6)])
    ap.add_argument("--budget-s", type=float, default=3600.0,
                     help="wall-clock budget per dataset (seconds)")
    ap.add_argument("--out-dir", default=os.path.join(FOLD_RES, "gradient_convergence"))
    args = ap.parse_args(rest)

    for ds in args.datasets:
        ensure_dataset(ds)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    summary_path = out_dir / f"gradconv_scalability_{stamp}.json"

    rows = []
    for dataset in args.datasets:
        tag = f"{dataset}_{stamp}"
        json_log = out_dir / f"gradconv_{tag}.json"
        cmd = ["python", "gradient_convergence.py", "--datasets", dataset,
               "--sample-sizes", *args.sample_sizes, "--seeds", *args.seeds,
               "--out", str(json_log)]
        print(f"\n=== {dataset} ===\n    {' '.join(cmd)}", flush=True)
        res = subprocess_with_wall_budget(cmd, args.budget_s, tag, out_dir)

        row = {"dataset": dataset, "status": res["status"],
               "wall_s": res["wall_s"], "peak_rss_gb": res["peak_rss_gb"],
               "stderr_tail": res["stderr_tail"], "log": str(json_log)}
        prss = f"{row['peak_rss_gb']:.2f}" if row["peak_rss_gb"] is not None else "  -  "
        print(f"    -> {res['status'].upper():9s} wall={res['wall_s']:.1f}s "
              f"peak_rss={prss} GB", flush=True)
        rows.append(row)

        with open(summary_path, "w") as f:      # incremental
            json.dump({"budget_s": args.budget_s, "rows": rows}, f, indent=2)

    print(f"\nSaved: {summary_path}")


# ---------------------------------------------------------------------------
# --type mnemonic dispatcher
# ---------------------------------------------------------------------------
# Routes short mnemonic names to the script that implements each plan
# experiment, so you don't need to remember which of the many new
# driver-like scripts this plan added corresponds to which analysis.
# "hyperparam" runs inline (it's this module's own type_id=1 grid);
# everything else is a separate script, invoked as a subprocess so each
# script's existing standalone CLI keeps working completely unchanged --
# this dispatcher is additive, not a replacement.
#
# NOTE: the mnemonic "scalability" maps to the separate, actually-evaluated
# driver_scalability.py stress test (pokec/hollywood/bio-mouse-gene under a
# wall-clock budget) -- NOT this module's own legacy type_id=2 branch (an
# older, narrower pokec-only grid). The legacy numeric alias `2` still calls
# this module's own type_id=2 exactly as before.
DISPATCH = {
    "hyperparam": None,  # handled inline below
    "solution-compare": None,  # handled inline below (run_solution_comparison)
    "stc-scalability": None,  # handled inline below (run_stc_scalability)
    "grad-convergence-scalability": None,  # handled inline below (run_grad_convergence_scalability)
    "gamma-free": "sweep.py",
    "q1q3": "run_experiments.py",
    "grad-convergence": "gradient_convergence.py",
    "scalability": "driver_scalability.py",
    # Application: STC-aware densest subgraph. It takes its p from the
    # operating point selected by parse_operating_point.py -- see the
    # "operating-point" note below.
    "stc-den": "driver_stcden.py",
}


# operating-point has no driver step of its own -- it only re-reads the logs
# that existing 'hyperparam' and 'gamma-free' runs already wrote.
NO_DRIVER_STEP = {
    "operating-point": "No driver step for this mnemonic -- it selects the "
        "ESPRESSO operating point by re-reading the existing "
        "results/hyperparam_sensitivity/ and results/gamma_free/ logs, with no "
        "new runs. Use `python parse_operating_point.py [--latex]` directly. "
        "Run it before 'stc-den', which takes its p from the point it selects.",
}

_LEGACY_NUMERIC_ALIAS = {"1": "hyperparam", "2": None}  # "2" keeps old type_id=2 behavior


def main_dispatch(argv):
    if argv and argv[0] in _LEGACY_NUMERIC_ALIAS:
        alias = _LEGACY_NUMERIC_ALIAS[argv[0]]
        if alias is None:
            run_experiments(2)
            return
        argv = ["--type", alias] + argv[1:]

    if not argv or argv[0] != "--type":
        print("Usage: python driver.py --type <mnemonic> [script args...]")
        print(f"Mnemonics: {sorted(list(DISPATCH) + list(NO_DRIVER_STEP))}")
        return

    mnemonic, rest = argv[1], argv[2:]
    if mnemonic in NO_DRIVER_STEP:
        print(NO_DRIVER_STEP[mnemonic])
        return
    if mnemonic not in DISPATCH:
        print(f"Unknown --type {mnemonic!r}. Mnemonics: {sorted(list(DISPATCH) + list(NO_DRIVER_STEP))}")
        return

    if mnemonic == "hyperparam":
        run_experiments(1)
        return

    if mnemonic == "solution-compare":
        run_solution_comparison(rest)
        return

    if mnemonic == "stc-scalability":
        run_stc_scalability(rest)
        return

    if mnemonic == "grad-convergence-scalability":
        run_grad_convergence_scalability(rest)
        return

    script = DISPATCH[mnemonic]
    subprocess.run(["python", script] + rest, check=True)


if __name__ == "__main__":
    import sys
    main_dispatch(sys.argv[1:])
