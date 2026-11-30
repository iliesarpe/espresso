"""
Scalability stress test: exact N-ESPRESSO and the Adam baseline (ESPRESSO) vs the
ristretto variant (N-ESPRESSO-R) on dense graphs.

Each (dataset, method) runs as its own subprocess with:
  * a hard wall-clock budget (default 1 hour) -- the driver KILLS the process
    (whole process group) if it does not finish in time;
  * a fixed, small number of optimisation iterations (default 10).

For every run we record the outcome, classified as one of:
    success      -- finished within budget, wrote its JSON log
    timeout      -- we killed it after the budget elapsed
    oom          -- died with a Python MemoryError (allocation failure)
    oom_killed   -- killed by the OS OOM killer / cgroup (SIGKILL, not by us)
    error        -- exited non-zero for another reason (see stderr tail)
plus peak resident memory (RSS, sampled via psutil over the process tree).

Goal: document that the exact/adam methods cannot process these graphs -- their
exact triangle enumeration exhausts memory or the time budget -- while the
ristretto variant completes. Datasets (hollywood, bio-mouse-gene) are far too
large to run locally; launch this on the cluster (their data must be under ./data/).

Both baselines now load via CSR (common.load_graph_csr), so a failure is squarely
in the exact triangle enumeration / per-iteration exact gradient, not the loader.
"""
import json
from datetime import datetime
from pathlib import Path

from common import subprocess_with_wall_budget

# --- Configuration ---------------------------------------------------------
DATASETS      = ["hollywood", "bio-mouse-gene"]
TIME_BUDGET_S = 3600            # 1 hour hard wall budget per (dataset, method)
ITERATIONS    = 10              # optimisation iterations
ALPHA         = 10.0
LAMBDA        = 0.1
GAMMA         = 0.5             # Adam baseline only (manual learning-rate weight)
P0            = 0.05
SAMPLE_S      = 10              # ristretto sample size
SAMPLE_EVERY  = 2.0            # seconds between RSS samples
HEARTBEAT_S   = 30.0           # seconds between liveness prints
# Methods to run. Each builds its own CLI (the scripts differ in flags).
METHODS = ["n-espresso", "espresso", "n-espresso-r"]
# ---------------------------------------------------------------------------

OUT_DIR = Path("results/largedata/scalability")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_cmd(method, dataset, json_log):
    """CLI for each method; -q keeps child output small, --runs 1, -i ITERATIONS."""
    common = ["--dataset", dataset, "--alpha" if method != "espresso" else "--alpha_wk",
              str(ALPHA), "-l", str(LAMBDA), "--p0", str(P0),
              "-i", str(ITERATIONS), "--runs", "1", "-q", "--json_log", str(json_log)]
    if method == "n-espresso":
        return ["python", "n-espresso.py"] + common
    if method == "espresso":
        return ["python", "espresso.py", "-g", str(GAMMA)] + common
    if method == "n-espresso-r":
        return ["python", "n-espresso-r.py", "-s", str(SAMPLE_S),
                "--phi", "auto", "--skip_exact"] + common
    raise ValueError(f"unknown method {method}")


def run_one(method, dataset):
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    tag = f"{dataset}_{method}_{stamp}"
    json_log = OUT_DIR / f"log_{tag}.json"
    cmd = build_cmd(method, dataset, json_log)

    print(f"\n=== {dataset} / {method} ===")
    print(f"    {' '.join(cmd)}")
    print(f"    budget {TIME_BUDGET_S}s, {ITERATIONS} iters", flush=True)

    result = subprocess_with_wall_budget(
        cmd, budget_s=TIME_BUDGET_S, tag=tag, out_dir=OUT_DIR,
        sample_every=SAMPLE_EVERY, heartbeat_s=HEARTBEAT_S)

    rec = {
        "dataset": dataset, "method": method,
        "status": result["status"], "returncode": result["returncode"],
        "wall_s": result["wall_s"], "peak_rss_gb": result["peak_rss_gb"],
        "budget_s": TIME_BUDGET_S, "iterations_target": ITERATIONS,
        "iterations_done": None, "runtime_setup": None, "runtime_optimization": None,
        "stderr_tail": result["stderr_tail"],
        "log": str(json_log), "stdout": result["stdout"], "stderr": result["stderr"],
    }
    # Pull runtimes from the child's own JSON log on success.
    if rec["status"] == "success" and json_log.exists():
        try:
            r0 = json.load(open(json_log))[0]
            m = r0["metrics"]
            rec["iterations_done"] = m.get("iterations")
            rec["runtime_optimization"] = m.get("runtime_optimization")
            rec["runtime_setup"] = (m.get("runtime_setup")
                                    or m.get("runtime_chiba_nishizeki")
                                    or m.get("runtime_precompute"))
        except (json.JSONDecodeError, KeyError, IndexError):
            pass

    prss = f"{rec['peak_rss_gb']:.2f}" if rec["peak_rss_gb"] is not None else "  -  "
    print(f"    -> {rec['status'].upper():11s} rc={rec['returncode']} "
          f"wall={rec['wall_s']:.1f}s peak_rss={prss} GB", flush=True)
    if rec["status"] != "success" and rec["stderr_tail"]:
        print("       last stderr line: " + rec["stderr_tail"].splitlines()[-1][:140], flush=True)
    return rec


def main():
    # The stress test is configured by the constants at the top of this file
    # rather than by flags; parse anyway so `--help` prints them and exits
    # instead of silently starting a multi-hour run on a fresh clone.
    import argparse
    argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(f"current configuration: datasets={list(DATASETS)} methods={list(METHODS)} "
                f"budget_s={TIME_BUDGET_S} iterations={ITERATIONS} "
                f"alpha={ALPHA} lambda={LAMBDA}"),
    ).parse_args()

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    summary_path = OUT_DIR / f"scalability_{stamp}.json"

    # Download/preprocess any missing dataset up front, before the timed runs,
    # so fetch time never counts against a method's wall budget or peak RSS.
    from common import ensure_dataset
    for dataset in DATASETS:
        ensure_dataset(dataset)

    rows = []
    for dataset in DATASETS:
        for method in METHODS:
            rows.append(run_one(method, dataset))
            with open(summary_path, "w") as f:                 # write incrementally
                json.dump({"budget_s": TIME_BUDGET_S, "iterations": ITERATIONS,
                           "alpha": ALPHA, "lambda": LAMBDA, "rows": rows}, f, indent=2)

    print(f"\nSaved: {summary_path}\n")
    print(f"{'dataset':16s} {'method':13s} {'status':11s} {'wall(s)':>9s} "
          f"{'peakRSS(GB)':>12s} {'iters':>6s}")
    print("-" * 72)
    for r in rows:
        prss = f"{r['peak_rss_gb']:.2f}" if r["peak_rss_gb"] is not None else "-"
        iters = r["iterations_done"] if r["iterations_done"] is not None else "-"
        print(f"{r['dataset']:16s} {r['method']:13s} {r['status']:11s} "
              f"{r['wall_s']:9.1f} {prss:>12s} {str(iters):>6s}")


if __name__ == "__main__":
    main()
