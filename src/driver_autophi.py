"""
Driver for n-espresso-r.py with automatic phi selection (tab:phiAblation).

Runs the ristretto variant on each dataset with phi chosen automatically
(--phi auto: phi = ceil(s / c_hat) from the estimated average edge clustering),
the degree-only bound B (as-is, not matched to |W_max|), a small sample size,
and a fixed small number of gradient iterations. Edit the constants below.
"""
import json
import subprocess
from datetime import datetime
from pathlib import Path

# --- Configuration ---
DATASETS   = ["pokec", "hollywood"]
ALPHA      = 10.0
LAMBDA     = 0.1
SAMPLE_S   = 10          # small sample size
ITERATIONS = 10          # gradient iterations
RUNS       = 2
P0         = 0.05
SKIP_EXACT = True        # both graphs are too large for the O(m*d) exact-objective check
# ---------------------


def main():
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    all_rows = []

    for dataset in DATASETS:
        out_dir = Path("results/largedata") / dataset
        out_dir.mkdir(parents=True, exist_ok=True)
        json_log = out_dir / f"results_autophi_{stamp}.json"

        cmd = [
            "python", "n-espresso-r.py",
            "--dataset", dataset,
            "--alpha", str(ALPHA),
            "-l", str(LAMBDA),
            "-s", str(SAMPLE_S),
            "--phi", "auto",
            "--p0", str(P0),
            "-i", str(ITERATIONS),
            "--runs", str(RUNS),
            "--label", "n-espresso-r",
            "--json_log", str(json_log),
        ]
        if SKIP_EXACT:
            cmd.append("--skip_exact")

        print(f"\n=== {dataset} ===")
        print(f"Running: {' '.join(cmd)}\n", flush=True)
        subprocess.run(cmd, check=True)

        with open(json_log) as f:
            runs = json.load(f)
        print(f"\nResults saved to: {json_log}")
        for r in runs:
            p, m = r["parameters"], r["metrics"]
            print(f"  {dataset} run {r['run_id']}: phi={p['phi']} (c_hat={p['c_hat']})  "
                  f"iters={m['iterations']}  setup={m['runtime_setup']:.2f}s  "
                  f"optimize={m['runtime_optimization']:.2f}s  total={m['runtime_total']:.2f}s")
            all_rows.append({
                "dataset": dataset, "run_id": r["run_id"], "phi": p["phi"],
                "c_hat": p["c_hat"], "s": p["sample_size"], "B": p["B"],
                "iterations": m["iterations"], "setup": m["runtime_setup"],
                "optimize": m["runtime_optimization"], "total": m["runtime_total"],
            })

    print(f"\n{'dataset':10s} {'run':>3s} {'phi':>6s} {'c_hat':>7s} "
          f"{'setup':>9s} {'optimize':>10s} {'total':>9s}")
    print("-" * 60)
    for row in all_rows:
        ch = f"{row['c_hat']:.4f}" if row["c_hat"] is not None else "  -  "
        print(f"{row['dataset']:10s} {row['run_id']:3d} {row['phi']:6d} {ch:>7s} "
              f"{row['setup']:9.2f} {row['optimize']:10.2f} {row['total']:9.2f}")


if __name__ == "__main__":
    main()
