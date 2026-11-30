"""
Parse driver_scalability.py result logs into the paper's scalability table.

Reads one or more scalability_*.json logs (each holding a top-level "rows" list,
one row per (dataset, method) run), keeps the most recent row per (dataset,
method) pair, and emits the booktabs LaTeX table used in the manuscript
(\\Cref{tab:scalability}):

    dataset | method | outcome | wall time (s) | peak RSS (GB)

Peak RSS requires psutil to have been installed in the environment that ran
driver_scalability.py (it is now listed in environment.yml/espresso.def); logs
produced before that will have peak_rss_gb == null for every row.

The point of the table is to show that only n-espresso-r ("ristretto")
completes within the wall-clock budget on large/dense graphs, while the exact
baselines time out or get OOM-killed.

Usage (from src/):
    python parse_scalability_table.py results/largedata/scalability/scalability_*.json
    python parse_scalability_table.py results/largedata/scalability/scalability_*.json --latex

If several logs cover the same (dataset, method) pair, the most recent
(by file mtime) wins — this also means a bad early run (e.g. a missing
dataset file) is silently superseded by a later, real run of the same pair.

The script always reports, on stderr, whether the expected (dataset, method)
grid is fully covered by a *usable* result (status != "error"); if not, it
tells you explicitly to rerun driver_scalability.py or to add the missing
dataset's logs before trusting the table.
"""
import os
import argparse
import glob
import json
import sys
from pathlib import Path

from common import DATASET_LABEL, METHOD_LABEL

RESULTS_GLOB = "results/largedata/scalability/scalability_*.json"
TABLES_DIR = Path(os.environ.get(
    "ESPRESSO_TABLES_DIR", Path(__file__).resolve().parent / "results" / "paper" / "tables"))

# Display order for known datasets and methods.
DATASET_ORDER = ["hollywood", "bio-mouse-gene"]
METHOD_ORDER = [ "espresso", "n-espresso", "n-espresso-r"]
STATUS_LABEL = {
    "success": "Success",
    "timeout": "Timeout",
    "oom": "OOM",
    "oom_killed": "OOM",
    "error": "ERROR",
}
# Statuses that do not represent a usable scalability outcome (setup/infra
# failures rather than the algorithm actually running out of time/memory).
UNUSABLE_STATUSES = {"error"}


def load_rows(paths):
    """Return {(dataset, method): (mtime, row, source_path)}, newest row wins."""
    best = {}
    for p in paths:
        p = Path(p)
        mtime = p.stat().st_mtime
        with open(p) as f:
            log = json.load(f)
        for row in log.get("rows", []):
            key = (row["dataset"], row["method"])
            if key not in best or mtime > best[key][0]:
                best[key] = (mtime, row, p)
    return best


def check_coverage(best):
    """Print gaps/errors to stderr; return True iff the grid is fully usable."""
    ok = True
    for ds in DATASET_ORDER:
        for method in METHOD_ORDER:
            key = (ds, method)
            if key not in best:
                print(f"MISSING: no result for dataset={ds!r} method={method!r}. "
                      f"Rerun driver_scalability.py for this dataset, or add its "
                      f"log file to the input list.", file=sys.stderr)
                ok = False
                continue
            _, row, src = best[key]
            if row["status"] in UNUSABLE_STATUSES:
                print(f"NEEDS RERUN: dataset={ds!r} method={method!r} has status "
                      f"{row['status']!r} in {src} (stderr_tail: "
                      f"{row.get('stderr_tail', '')[:120]!r}). This looks like a "
                      f"setup/infra failure, not a real scalability outcome — "
                      f"rerun it.", file=sys.stderr)
                ok = False
    # Also flag any dataset/method present in the logs but outside the known grid.
    extra = set(best) - {(d, m) for d in DATASET_ORDER for m in METHOD_ORDER}
    for ds, method in sorted(extra):
        print(f"NOTE: extra result for dataset={ds!r} method={method!r} not in "
              f"the expected grid (DATASET_ORDER/METHOD_ORDER) — add it there if "
              f"it should be in the paper table.", file=sys.stderr)
    # Peak RSS is a nice-to-have, not required for the table to be usable, so
    # this is a softer warning that does not flip `ok` to False.
    for ds in DATASET_ORDER:
        for method in METHOD_ORDER:
            key = (ds, method)
            if key not in best:
                continue
            _, row, src = best[key]
            if row["status"] not in UNUSABLE_STATUSES and row.get("peak_rss_gb") is None:
                print(f"NO PEAK RSS: dataset={ds!r} method={method!r} in {src} has "
                      f"peak_rss_gb=null. Either psutil wasn't installed when this "
                      f"ran (add it to environment.yml, rebuild the container) or "
                      f"the process was killed before a sample landed — rerun to "
                      f"get a memory number.", file=sys.stderr)
    return ok


def print_plain(best):
    hdr = (f"{'dataset':16s} {'method':14s} {'status':12s} {'wall_s':>10s} "
           f"{'peak_gb':>8s}  source")
    print(hdr)
    print("-" * len(hdr))
    for ds in DATASET_ORDER:
        for method in METHOD_ORDER:
            key = (ds, method)
            if key not in best:
                print(f"{ds:16s} {method:14s} {'MISSING':12s} {'':>10s} {'':>8s}")
                continue
            _, row, src = best[key]
            prss = row.get("peak_rss_gb")
            prss_s = f"{prss:8.2f}" if prss is not None else f"{'-':>8s}"
            print(f"{ds:16s} {method:14s} {row['status']:12s} "
                  f"{row['wall_s']:10.1f} {prss_s}  {src}")


def to_latex(best):
    lines = [
        r"\begin{table}[t]",
        r"	\centering",
        r"	\caption{Scalability results. OOM denotes > 100GB RAM.}",
        r"	\label{tab:scalability}",
        r"	\resizebox{0.8\columnwidth}{!}{%",
        r"	\begin{tabular}{llcc}",
        r"		\toprule",
        r"		Dataset & Method & Outcome & Runtime (s)\\",
        #r"		Dataset & Method & Outcome & Wall time (s) & Peak RSS (GB) \\",
        r"		\midrule",
    ]
    for ds_idx, ds in enumerate(DATASET_ORDER):
        if ds_idx > 0:
            lines.append(r"		\midrule")
        n = len(METHOD_ORDER)
        for i, method in enumerate(METHOD_ORDER):
            key = (ds, method)
            if key not in best:
                outcome, wall, prss = "?", "?", "?"
            else:
                _, row, _ = best[key]
                outcome = STATUS_LABEL.get(row["status"], row["status"])
                wall = f"{row['wall_s']:,.1f}".replace(",", r"\,")
                peak = row.get("peak_rss_gb")
                prss = f"{peak:,.1f}" if peak is not None else "--"
            label = r"\multirow{" + str(n) + "}{*}{" + DATASET_LABEL[ds] + "}" if i == 0 else ""
            #lines.append(f"		{label} & {METHOD_LABEL[method]} & {outcome} & {wall} & {prss} \\\\")
            lines.append(f"		{label} & {METHOD_LABEL[method]} & {outcome} & {wall} \\\\")
    lines += [
        r"		\bottomrule",
        r"	\end{tabular}}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="*", default=sorted(glob.glob(RESULTS_GLOB)),
                    help="scalability_*.json log files (default: all under results/)")
    ap.add_argument("--latex", action="store_true",
                    help="emit a booktabs LaTeX table into --out-dir")
    ap.add_argument("--out-dir", type=Path, default=TABLES_DIR)
    args = ap.parse_args()

    best = load_rows(args.logs)
    if not best:
        raise SystemExit("No rows found in the given logs.")

    covered = check_coverage(best)
    if not covered:
        print("\n--- Table below is INCOMPLETE / contains unusable results. "
              "Rerun driver_scalability.py for the flagged (dataset, method) "
              "pairs, or pass logs covering the missing datasets, before using "
              "it in the paper. ---\n", file=sys.stderr)

    if args.latex:
        tex = to_latex(best)
        print(tex)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "tab_scalability.tex").write_text(tex + "\n")
        print(f"\n# Saved to {args.out_dir / 'tab_scalability.tex'}")
    else:
        print_plain(best)
        for key, (_, _, src) in best.items():
            print(f"# {key}: {src}")


if __name__ == "__main__":
    main()
