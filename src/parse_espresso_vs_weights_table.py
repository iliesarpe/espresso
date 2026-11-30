"""
Parse results/q1q3/results_q1q3.csv's `espresso_vs_weights` rows into the
paper's `tab:espresso_vs_weights` table (the manuscript, \\subsection
{Probabilistic strength vs.\\ pairwise weights}, \\label{appsec:weightsVsStructure}):

    Dataset | Spearman rho | AUC-ROC (top-10%) | AUC-PR (top-10%)

The emitted LaTeX matches the manuscript's table verbatim (single-column
`table` + `\\resizebox`). Brier is dropped from the LaTeX --- it is not in the
manuscript table --- but is still shown in the plain-text output as a
diagnostic.

Defaults to p_source == n-espresso (the paper's actual contribution); pass
--include-adam to also emit espresso-adam rows (as extra columns / a second
table, not merged into the same row, so the two signals stay distinguishable).

Usage (from src/):
    python parse_espresso_vs_weights_table.py
    python parse_espresso_vs_weights_table.py --latex
"""
import os
import argparse
import csv
from pathlib import Path

from common import DATASET_LABEL
from common import DATASET_ORDER as _CANONICAL_DATASET_ORDER

DEFAULT_CSV = Path(__file__).parent / "results" / "q1q3" / "results_q1q3.csv"
OUT_DIR = Path(os.environ.get(
    "ESPRESSO_TABLES_DIR", Path(__file__).resolve().parent / "results" / "paper" / "tables"))


def load_rows(csv_path, percentile_label="top-10%"):
    """Return {(dataset, p_source): row} for experiment==espresso_vs_weights
    at the given threshold label."""
    rows = {}
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            if row["experiment"] != "espresso_vs_weights":
                continue
            if row["threshold"] != percentile_label:
                continue
            rows[(row["dataset"], row["p_source"])] = row
    return rows


def _dataset_order(rows):
    present = {ds for ds, _ in rows}
    return [ds for ds in _CANONICAL_DATASET_ORDER if ds in present]


def _f(row, key, fmt="{:.3f}"):
    v = row.get(key, "")
    if v in ("", None):
        return "--"
    return fmt.format(float(v))


def print_plain(rows, p_source):
    hdr = f"{'Dataset':14s} {'Spearman rho':>14s} {'AUC-ROC':>10s} {'AUC-PR':>10s} {'Brier':>10s}"
    print(hdr)
    print("-" * len(hdr))
    for ds in _dataset_order(rows):
        row = rows.get((ds, p_source))
        if row is None:
            print(f"{DATASET_LABEL[ds]:14s} {'MISSING':>14s}")
            continue
        print(f"{DATASET_LABEL[ds]:14s} {_f(row,'spearman_rho'):>14s} "
              f"{_f(row,'auc_roc'):>10s} {_f(row,'auc_pr'):>10s} {_f(row,'brier'):>10s}")


def to_latex(rows, p_source, percentile_label="top-10%"):
    top_pct = percentile_label.replace("%", r"\%")
    lines = [
        r"\begin{table}[t]",
        r"	\centering",
        r"	\caption{Comparison between a solution to \espresso and pairwise weights $w(e)$.}",
        r"	\resizebox{0.5\columnwidth}{!}{%",
        r"	\begin{tabular}{lccc}",
        r"		\toprule",
        f"		Dataset & Spearman $\\rho$ & AUC-ROC ({top_pct}) & AUC-PR ({top_pct}) \\\\",
        r"		\midrule",
    ]
    for ds in _dataset_order(rows):
        row = rows.get((ds, p_source))
        if row is None:
            lines.append(f"		{DATASET_LABEL[ds]} & -- & -- & -- \\\\")
            continue
        rho = float(row["spearman_rho"])
        rho_s = f"${rho:+.3f}$"
        lines.append(f"		{DATASET_LABEL[ds]} & {rho_s} & {_f(row,'auc_roc')} & "
                      f"{_f(row,'auc_pr')} \\\\")
    lines += [
        r"		\bottomrule",
        r"	\end{tabular}}",
        r"	\label{tab:espresso_vs_weights}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=str(DEFAULT_CSV))
    ap.add_argument("--percentile", type=int, default=90,
                     help="Percentile threshold to report (default 90 = top-10%%)")
    ap.add_argument("--include-adam", action="store_true",
                     help="Also print/emit the espresso-adam table")
    ap.add_argument("--latex", action="store_true")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()

    label = f"top-{100-args.percentile:02d}%"
    rows = load_rows(args.csv, label)
    if not rows:
        raise SystemExit(f"No espresso_vs_weights rows at threshold {label} found "
                          f"in {args.csv}. Run run_experiments.py first.")

    sources = ["n-espresso"] + (["espresso-adam"] if args.include_adam else [])

    if args.latex:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        tex = to_latex(rows, "n-espresso", label)
        print(tex)
        (out_dir / "tab_espresso_vs_weights.tex").write_text(tex + "\n")
        print(f"\n# Saved to {out_dir / 'tab_espresso_vs_weights.tex'}")
        if args.include_adam:
            tex_adam = to_latex(rows, "espresso-adam", label)
            (out_dir / "tab_espresso_vs_weights_adam.tex").write_text(tex_adam + "\n")
            print(f"# Saved to {out_dir / 'tab_espresso_vs_weights_adam.tex'}")
    else:
        for src in sources:
            print(f"\n=== p_source={src} ===")
            print_plain(rows, src)


if __name__ == "__main__":
    main()
