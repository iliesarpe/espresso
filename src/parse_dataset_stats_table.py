"""
Parse collectdatastats.py's dataset_stats.json into the paper's dataset
statistics table:

    dataset | n | m | degeneracy | d_max | triangles | |Wset| | |Wmax| | c

where |Wset| is the number of induced wedges -- 2-paths (u,v,w) with {u,w}
not in E (the manuscript) -- matching the paper's \\Wset, |Wmax| is the
max wedge-row-sum n-espresso.py derives gamma from, and c is the average
edge clustering coefficient.

Usage (from src/):
    python parse_dataset_stats_table.py
    python parse_dataset_stats_table.py --latex
    python parse_dataset_stats_table.py results/dataset_stats/dataset_stats.json --latex --out-dir output/tables
"""
import argparse
import json
import os
from pathlib import Path

from common import DATASET_LABEL, DATASET_ORDER

DEFAULT_LOG = Path("results/dataset_stats/dataset_stats.json")
# Datasets that appear only in the appendix (informed-STC study); their rows
# are wrapped in \ifshortversion\else ... \fi.
EXTENDED_ONLY = {"twitch_gamers", "gemsec_facebook"}
TABLES_DIR = Path(os.environ.get(
    "ESPRESSO_TABLES_DIR",
    Path(__file__).resolve().parent / "results" / "paper" / "tables"))


def human_format(x):
    """Compact K/M/B notation for large counts, e.g. 1,000,000 -> '1 M',
    1,595,700 -> '1.6 M'. Values under 1000 are left as plain integers."""
    x = float(x)
    for threshold, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if x >= threshold:
            s = f"{x / threshold:.1f}".rstrip("0").rstrip(".")
            return f"{s} ${suffix}$"
    return f"{int(x)}"


def load_records(path):
    with open(path) as f:
        records = json.load(f)
    return {r["dataset"]: r for r in records}


def sorted_datasets(by_dataset):
    known = [d for d in DATASET_ORDER if d in by_dataset]
    rest = sorted(d for d in by_dataset if d not in DATASET_ORDER)
    return known + rest


def print_plain(by_dataset):
    hdr = (f"{'dataset':16s} {'n':>8s} {'m':>9s} {'degen':>6s} {'d_max':>7s} "
           f"{'triangles':>10s} {'|Wset|':>10s} {'|Wmax|':>7s} {'c':>7s}")
    print(hdr)
    print("-" * len(hdr))
    for ds in sorted_datasets(by_dataset):
        r = by_dataset[ds]
        print(f"{ds:16s} {r['n']:8d} {r['m']:9d} {r['degeneracy']:6d} {r['d_max']:7d} "
              f"{r['triangles']:10d} {r['wedges']:10d} {r['w_max']:7d} "
              f"{r['c']:7.2f}")


def to_latex(by_dataset):
    lines = [
        r"\begin{table}[t]",
        r"	\centering",
        r"	\caption{Datasets: nodes ($n$) and edges ($m$), "
        r"degeneracy ($\degen$), maximum degree ($\dMax$), triangle count ($|\triSet|$), "
        r"wedge count ($|\Wset|$), $|\Wmax|$, and average edge clustering "
        r"coefficient ($c$).}",
        r"	\resizebox{\columnwidth}{!}{%",
        r"	\begin{tabular}{lrrrrrrrr}",
        r"		\toprule",
        r"		Dataset & $n$ & $m$ & $\degen$ & $\dMax$ & $|\triSet|$ & $|\Wset|$ & $|\Wmax|$ & $c$ \\",
        r"		\midrule",
    ]
    for ds in sorted_datasets(by_dataset):
        r = by_dataset[ds]
        label = DATASET_LABEL.get(ds, ds)
        row = (
            f"		{label} & {human_format(r['n'])} & {human_format(r['m'])} & "
            f"{human_format(r['degeneracy'])} & {human_format(r['d_max'])} & "
            f"{human_format(r['triangles'])} & {human_format(r['wedges'])} & "
            f"{human_format(r['w_max'])} & {r['c']:.2f} \\\\"
        )
        if ds in EXTENDED_ONLY:
            # Used only in the appendix: hidden in the short (camera-ready)
            # build so that the body lists only datasets it uses (R1-W1).
            row = r"		\ifshortversion\else" + row.lstrip("\t") + r"\fi"
        lines.append(row)
    lines += [
        r"		\bottomrule",
        r"	\end{tabular}}",
        r"	\label{tab:datastats}\vspace{-2mm}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", nargs="?", default=DEFAULT_LOG,
                    help="dataset_stats.json produced by collectdatastats.py")
    ap.add_argument("--latex", action="store_true", help="emit a booktabs LaTeX table")
    ap.add_argument("--out-dir", type=Path, default=TABLES_DIR,
                    help="where to write tab_dataset_stats.tex when --latex is set")
    args = ap.parse_args()

    by_dataset = load_records(args.log)
    if not by_dataset:
        raise SystemExit(f"No records found in {args.log}.")

    if args.latex:
        tex = to_latex(by_dataset)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        out_path = args.out_dir / "tab_dataset_stats.tex"
        out_path.write_text(tex + "\n")
        print(tex)
        print(f"\n# written to {out_path}")
    else:
        print_plain(by_dataset)


if __name__ == "__main__":
    main()
