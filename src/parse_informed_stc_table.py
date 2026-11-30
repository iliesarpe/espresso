"""
Plan §4 (Q3): parse `driver.py --type stc-scalability`'s w-weighted and
p_e-weighted (RQ:informedSTC) label runs into the paper's "ESPRESSO-Informed
STC Approximation" numbers (the manuscript):

    Dataset | Method | % more strong edges (p_e vs w) | frac strong under p_e

The Jaccard J(strong_w, strong_p) is still computed and shown in the plain-text
output, but is NOT emitted into the paper table. An STC-feasible labeling is far
from unique -- many labelings of very different composition achieve the same or
near-equal strong-edge count, and which one a greedy baseline returns is decided
partly by its tie-break order (see the caveat in the paper's
\\Cref{appsubsec:baselines}: 0.5-4% of edges are settled by edge-enumeration
order alone). A low J between the w-driven and p_e-driven solutions is therefore
the expected outcome even for two runs of equal quality, and supports no
conclusion without a control measuring J between two equally-good solutions. The
paper reports only *quality* metrics of a solution (m+, m_p/m), which are
objective values and are well defined regardless of which optimum is returned.

Convex regime only, reporting only N-ESPRESSO's numbers -- the Adam baseline
is dropped from this table (no convergence guarantees, not the paper's
evaluated variant). Non-convex is intentionally not reported here: it was
only ever run through this pipeline on the small datasets (otc/cm/eu/pok),
never on the large ones (twitch/gemsec/wiki), so a convex/non-convex
comparison would not be evaluated on a consistent set of datasets. We
restrict to convex throughout instead, consistent with RQ:hardConsistency
(\\Cref{subsec:espresso_vs_stc}), where the convex regime already matches or
exceeds non-convex on several datasets while carrying \\espressoNL's linear
convergence guarantee (\\Cref{appsec:solutionComparison}: K=9 iterations in
the convex regime vs. hitting the K=50 cap in the non-convex regime).

Usage (from src/):
    python parse_informed_stc_table.py
    python parse_informed_stc_table.py --latex
"""
import os
import argparse
from pathlib import Path

from common import DATASET_LABEL, METHOD_LABEL, load_edge_labels, load_stc_scalability_rows
from common import DATASET_ORDER as _CANONICAL_DATASET_ORDER
from summarize_stc_scalability import parse_p_e_weight_src

OUT_DIR = Path(os.environ.get(
    "ESPRESSO_TABLES_DIR", Path(__file__).resolve().parent / "results" / "paper" / "tables"))

METHOD_ORDER = ["greedy", "vertex_cover"]
SETTING = "convex"
ALGO = "nespresso"


def load_large_stats():
    """Return {(dataset, method): (pct_more, jaccard, frac)} -- one entry per
    (nespresso, convex) cell that has both a successful "w" and matching p_e
    run (see summarize_stc_scalability.py's REGIMES/parse_p_e_weight_src).
    Non-convex rows are dropped (see module docstring): they only exist for
    the small datasets and would make the table's dataset coverage
    inconsistent across regimes. \\espressoGD (Adam) rows are skipped -- not
    the paper's evaluated variant.
    `pct_more` never needs the labels files (n_strong is already in the summary
    JSON); `jaccard` prefers `summarize_stc_scalability.py`'s precomputed
    row["jaccard"] (the common case), falling back to reading both labels
    files directly for older un-augmented JSON logs. `frac` is n_strong/n_edges
    under p_e-based priority (row_p["prevalence"], falling back to
    n_strong/n_edges for older logs missing that field) -- gives the % more
    strong edges (m^+) column an absolute scale, since m^+ alone can look
    large (e.g. +303%) when both n_w and n_p are a small fraction of all
    edges."""
    stc_rows = load_stc_scalability_rows()
    by_key = {}  # (dataset, method, weight_src) -> row
    for r in stc_rows:
        by_key[(r["dataset"], r["method"], r.get("weight_src", "w"))] = r

    out = {}
    for (dataset, method, weight_src), row_p in by_key.items():
        if method not in METHOD_ORDER:
            continue  # bucketing doesn't participate in informed_stc
        combo = parse_p_e_weight_src(weight_src)
        if combo is None:
            continue  # this is the "w" row itself, not a p_e variant
        algo, setting = combo
        if algo != ALGO or setting != SETTING:
            continue
        row_w = by_key.get((dataset, method, "w"))
        if row_w is None or row_w["status"] != "success" or row_p["status"] != "success":
            continue
        n_w, n_p = row_w["n_strong"], row_p["n_strong"]
        if not n_w:
            continue
        pct_more = 100.0 * (n_p - n_w) / n_w
        frac = row_p.get("prevalence")
        if frac is None:
            frac = n_p / row_p["n_edges"]

        if row_p.get("jaccard") is not None:
            jaccard = row_p["jaccard"]
        else:
            sw = {e for e, l in load_edge_labels(row_w["labels"]).items() if l == 1}
            sp = {e for e, l in load_edge_labels(row_p["labels"]).items() if l == 1}
            u = sw | sp
            jaccard = len(sw & sp) / len(u) if u else 1.0

        out[(dataset, method)] = (pct_more, jaccard, frac)
    return out


def _dataset_order(keys):
    present = {k[0] for k in keys}
    return [ds for ds in _CANONICAL_DATASET_ORDER if ds in present]


def print_plain(stats):
    hdr = (f"{'Dataset':14s} {'Method':14s} {'m+':>10s} {'J':>10s} "
           f"{'p_e^frac':>10s}")
    print(hdr)
    print("-" * len(hdr))
    for ds in _dataset_order(stats):
        for m in METHOD_ORDER:
            entry = stats.get((ds, m))
            if entry is None:
                continue
            pct_more, jaccard, frac = entry
            print(f"{DATASET_LABEL[ds]:14s} {METHOD_LABEL[m]:14s} "
                  f"{pct_more:>+9.1f}% {jaccard:>10.3f} {frac:>10.3f}")


# The author's caption, emitted verbatim. Why only quality metrics are reported
# (an stc-feasible labeling is not unique, so J is a diagnostic and not a
# result) is argued in this module's docstring and in
# `subsec:espresso_informed_stc`, which the caption points at.
CAPTION = (
    r"\espressoNL for hard-STC as informed ranking. Missing configurations did"
    r" not terminate for high resource usage (>1hr of runtime or >100GB of RAM)"
    r" of the hard STC baseline. See~\Cref{appsubsec:informedSTC} for a"
    r" detailed description.")


def to_latex(stats):
    lines = [
        r"\begin{table}[t]",
        r"	\centering",
        r"	\caption{" + CAPTION + r"}",
        # Four narrow columns: at full \columnwidth the type is larger than the
        # body text.
        r"	\resizebox{0.4\columnwidth}{!}{%",
        r"	\begin{tabular}{llcc}",
        r"		\toprule",
        r"		Dataset & Method & $m^+$ & $m_{p}/m$ \\",
        r"		\midrule",
    ]
    for ds_idx, ds in enumerate(_dataset_order(stats)):
        if ds_idx > 0:
            lines.append(r"		\midrule")
        ds_methods = [m for m in METHOD_ORDER if (ds, m) in stats]
        first = True
        for m in ds_methods:
            pct_more, _jaccard, frac = stats[(ds, m)]  # J: diagnostic only
            ds_label = r"\multirow{" + str(len(ds_methods)) + "}{*}{" + DATASET_LABEL[ds] + "}" if first else ""
            pct_str = f"{pct_more:+.1f}\\%"
            frac_str = f"{frac:.3f}"
            lines.append(f"		{ds_label} & {METHOD_LABEL[m]} & "
                          f"{pct_str} & {frac_str} \\\\")
            first = False
    lines += [
        r"		\bottomrule",
        r"	\end{tabular}}",
        r"	\label{tab:informed_stc}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--latex", action="store_true")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()

    stats = load_large_stats()
    if not stats:
        raise SystemExit("No informed-STC rows found. Run `driver.py --type "
                          "stc-scalability --informed-algos nespresso` (and "
                          "--type solution-compare first) for at least one "
                          "dataset.")

    if args.latex:
        tex = to_latex(stats)
        print(tex)
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "tab_informed_stc.tex").write_text(tex + "\n")
        print(f"\n# Saved to {out_dir / 'tab_informed_stc.tex'}")
    else:
        print_plain(stats)


if __name__ == "__main__":
    main()
