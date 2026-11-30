"""
Parse n-espresso-r auto-phi result logs into the paper's phi-selection table.

Reads one or more results_autophi_*.json logs (each a list of per-run records),
aggregates by dataset (mean over runs), and reports the auto-phi story:

    dataset | c_hat (est. clustering) | phi=ceil(s/c_hat) | setup | optimize | total

The point of the table is to show that a single, tuning-free rule places sparse
(low-c) graphs in the cache-dominated regime with large phi, and dense (high-c)
graphs in the sample-dominated regime with small phi.

Usage (from src/):
    python parse_autophi_table.py results/largedata/*/results_autophi_*.json
    python parse_autophi_table.py results/largedata/*/results_autophi_*.json --latex
    # --latex prints a booktabs LaTeX table matching the manuscript style.

If several logs cover the same dataset, the most recent (by file mtime) wins.
"""
import os
import argparse
import glob
import json
from pathlib import Path
from statistics import mean

from common import DATASET_LABEL

RESULTS_GLOB = "results/largedata/*/results_autophi_*.json"
TABLES_DIR = Path(os.environ.get(
    "ESPRESSO_TABLES_DIR", Path(__file__).resolve().parent / "results" / "paper" / "tables"))

# Display order for known datasets; unknown ones are appended alphabetically.
DATASET_ORDER = ["bitcoin_otc", "college_msg", "eu_email", "pokec", "hollywood"]


def load_records(paths):
    """Return {dataset: (mtime, [records])}, newest log per dataset."""
    by_dataset = {}
    for p in paths:
        p = Path(p)
        mtime = p.stat().st_mtime
        with open(p) as f:
            records = json.load(f)
        if not records:
            continue
        ds = records[0]["dataset"]
        if ds not in by_dataset or mtime > by_dataset[ds][0]:
            by_dataset[ds] = (mtime, records, p)
    return by_dataset


def aggregate(records):
    """Mean over runs of the fields the table needs."""
    p0 = records[0]["parameters"]
    setups = [r["metrics"]["runtime_setup"] for r in records]
    opts = [r["metrics"]["runtime_optimization"] for r in records]
    totals = [r["metrics"]["runtime_total"] for r in records]
    caches = [r["metrics"].get("runtime_cache") for r in records]
    iters = [r["metrics"]["iterations"] for r in records]
    return {
        "runs": len(records),
        "c_hat": p0["c_hat"],
        "phi": p0["phi"],
        "phi_auto": p0.get("phi_auto"),
        "s": p0["sample_size"],
        "B": p0["B"],
        "iterations": mean(iters),
        "setup": mean(setups),
        "cache": mean(c for c in caches if c is not None) if any(c is not None for c in caches) else None,
        "optimize": mean(opts),
        "total": mean(totals),
    }


def sorted_datasets(by_dataset):
    known = [d for d in DATASET_ORDER if d in by_dataset]
    rest = sorted(d for d in by_dataset if d not in DATASET_ORDER)
    return known + rest


def print_plain(by_dataset):
    hdr = (f"{'dataset':12s} {'runs':>4s} {'c_hat':>7s} {'phi':>5s} {'s':>3s} "
           f"{'setup':>9s} {'cache':>9s} {'optimize':>10s} {'total':>9s} {'s/iter':>8s}")
    print(hdr)
    print("-" * len(hdr))
    for ds in sorted_datasets(by_dataset):
        a = aggregate(by_dataset[ds][1])
        cache = f"{a['cache']:9.2f}" if a["cache"] is not None else f"{'-':>9s}"
        s_iter = a["optimize"] / a["iterations"] if a["iterations"] else float("nan")
        print(f"{ds:12s} {a['runs']:4d} {a['c_hat']:7.3f} {a['phi']:5d} {a['s']:3d} "
              f"{a['setup']:9.2f} {cache} {a['optimize']:10.2f} {a['total']:9.2f} "
              f"{s_iter:8.2f}")


def thin(x):
    """One decimal with a thin-space thousands separator: 2879.0 -> 2\\,879.0."""
    return f"{x:,.1f}".replace(",", r"\,")


def to_latex(by_dataset):
    lines = [
        r"\begin{table}[t]",
        r"	\centering",
        r"	\caption{Selection of $\phi$ according to~\Cref{eq:phiSelect}. "
        r"$\phi$: is large on sparse graphs (\pokData) and small on dense graphs (\hollData). "
        r"Runtimes are averaged over two runs and are reported in seconds.}",
        r"	\label{tab:phiAblation}",
        r"	\begin{tabular}{lccccc}",
        r"		\toprule",
        r"		Dataset & $\hat{c}$ & $\phi$ & Setup& Optimize & Total \\",
        r"		\midrule",
    ]
    for ds in sorted_datasets(by_dataset):
        a = aggregate(by_dataset[ds][1])
        label = DATASET_LABEL.get(ds, ds)
        lines.append(
            f"		{label} & {a['c_hat']:.3f} & {a['phi']:d} & "
            f"{thin(a['setup'])} & {thin(a['optimize'])} & {thin(a['total'])} \\\\"
        )
    lines += [
        r"		\bottomrule",
        r"	\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="*", default=sorted(glob.glob(RESULTS_GLOB)),
                    help="results_autophi_*.json log files (default: all under results/)")
    ap.add_argument("--latex", action="store_true",
                    help="emit a booktabs LaTeX table into --out-dir")
    ap.add_argument("--out-dir", type=Path, default=TABLES_DIR)
    args = ap.parse_args()

    by_dataset = load_records(args.logs)
    if not by_dataset:
        raise SystemExit("No records found in the given logs.")

    if args.latex:
        tex = to_latex(by_dataset)
        print(tex)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "tab_phi_ablation.tex").write_text(tex + "\n")
        print(f"\n# Saved to {args.out_dir / 'tab_phi_ablation.tex'}")
    else:
        print_plain(by_dataset)
        for ds in sorted_datasets(by_dataset):
            print(f"# {ds}: {by_dataset[ds][2]}")


if __name__ == "__main__":
    main()
