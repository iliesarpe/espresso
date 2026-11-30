"""
Parse the verify_hard_stc results into the paper's hard-STC table and the
numbers quoted in the text of the same appendix section.

Default log: results_nespresso/, written by
experiments.verify_hard_stc.run_nespresso (solver: N-ESPRESSO, the paper's
algorithm). The older results/ log of experiments.verify_hard_stc.run (solver:
multi-start L-BFGS-B reference) has the same format; pass --log-dir to read it.


  tab:hardOptimaValidation  (statistical_summary.csv): per stratum of the
      number of exact hard-STC optima, the mean of threshold_exact, top_k_exact,
      marginal_pearson, marginal_spearman and marginal_mae. "Graphs" is the
      stratum size (n of threshold_exact); correlations average over the graphs
      where r is not constant.
  Low-temperature check (runs.csv, run_type == "random_zero_temperature"):
      on the first 30 of the 100 random graphs (by index, not selected by
      outcome), ESPRESSO is also solved at gamma = 0.01 * max(alpha, gamma_c).
      Printed: number of graphs, how many have a unique optimum, gamma/gamma_c
      range, and how many graphs thresholding and top-k give an exact hard
      optimum at that gamma and at the main gamma (random_primary rows).
  Six-node continuation (runs.csv, run_type == "temperature"): printed only,
      gamma_c and the gammas at which thresholding is / is not exact.

Usage (from src/):
    python parse_hard_stc_tables.py            # plain summary
    python parse_hard_stc_tables.py --latex    # writes results/paper/tables/tab_hard_*.tex
"""
import os
import argparse
from pathlib import Path

import pandas as pd

LOG_DIR = Path(__file__).resolve().parent / "results" / "verify_hard_stc" / "results_nespresso"
TABLES_DIR = Path(os.environ.get(
    "ESPRESSO_TABLES_DIR", Path(__file__).resolve().parent / "results" / "paper" / "tables"))
STRATA = [("all", "All"), ("unique", "Unique"), ("multiple", "Multiple"),
          ("2-4 optima", "$2$--$4$"), ("5+ optima", r"$\geq5$")]
METRICS = ["threshold_exact", "top_k_exact", "marginal_pearson", "marginal_spearman",
           "marginal_mae"]


def fmt(x):
    """Three decimals without the leading zero (.480)."""
    return f"{x:.3f}".replace("0.", ".", 1) if abs(x) < 1 else f"{x:.3f}"


def optima_latex(summary):
    mean = summary.pivot(index="stratum", columns="metric", values="mean")
    n = summary.pivot(index="stratum", columns="metric", values="n")
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{",
        r"Comparison of the probabilities {for the objective $\obj$} with exact optimal hard-STC",
        f"labelings on ${int(n.loc['all', 'threshold_exact'])}$ small graphs.",
        r"Rows group the graphs by their number of optimal hard-STC labelings,",
        r"and ``Graphs'' is the number of graphs in each group.",
        r"``Thresh.'' is the fraction of graphs for which labeling as strong the",
        r"edges with $p^*_e>1/2$ gives an optimal hard-STC labeling.",
        r"``Top-$k$'' is the same fraction when labeling as strong the $k$ edges",
        r"with largest $p^*_e$, where $k$ is the number of strong edges in an",
        r"optimal hard-STC labeling.",
        r"$\rho_P$ and $\rho_S$ denote the Pearson and Spearman correlations between",
        r"$p^*_e$ and the hard-optimum marginal $r_e$ {(see \Cref{eq:averageHard})}.",
        r"Correlations are omitted when $\bm r$ is constant.",
        r"}",
        r"\label{tab:hardOptimaValidation}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Optima & Graphs & Thresh. & Top-$k$ & $\rho_P$ & $\rho_S$ & MAE \\",
        r"\midrule",
    ]
    for key, label in STRATA:
        cells = " & ".join(fmt(mean.loc[key, m]) for m in METRICS)
        lines.append(f"{label} & {int(n.loc[key, 'threshold_exact'])} & {cells} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def low_temperature_summary(runs):
    """Numbers quoted in the text for the low-temperature check."""
    low = runs[runs.run_type == "random_zero_temperature"]
    main = runs[(runs.run_type == "random_primary") & runs.graph_id.isin(low.graph_id)]
    ratio = low.gamma / low.gamma_c
    return {
        "graphs": len(low),
        "unique_optimum": int((low.num_hard_optima == 1).sum()),
        "multiple_optima": int((low.num_hard_optima > 1).sum()),
        "gamma_over_gamma_c": (round(ratio.min(), 4), round(ratio.max(), 4)),
        "main_gamma": sorted(main.gamma.unique().tolist()),
        "threshold_exact_main": int(main.threshold_exact.sum()),
        "top_k_exact_main": int(main.top_k_exact.sum()),
        "threshold_exact_low": int(low.threshold_exact.sum()),
        "top_k_exact_low": int(low.top_k_exact.sum()),
        "min_binarization_low": round(low.binarization.min(), 4),
    }


def setup_summary(runs):
    """Solver facts quoted in the setup paragraph (N-ESPRESSO log only)."""
    primary = runs[runs.run_type == "random_primary"]
    out = {"graphs": len(primary),
           "convex": int((primary.regime == "convex").sum()),
           "nonconvex": int((primary.regime == "nonconvex").sum())}
    if "num_starts" in runs:
        out.update({
            "starts_nonconvex": sorted(runs[runs.regime == "nonconvex"].num_starts.unique().tolist()),
            "err_acc": sorted(runs.err_acc.unique().tolist()),
            "max_iter": sorted(runs.max_iter.unique().tolist()),
            "all_starts_converged": bool(runs.all_starts_converged.all()),
            "max_iterations_used": int(runs.max_iterations_over_starts.max()),
            "all_local_minima": bool(runs.is_local_minimum.all()),
        })
    return out


def six_node_summary(runs):
    t = runs[(runs.graph_id == "six_node") & (runs.run_type == "temperature")]
    return {
        "gamma_c": round(t.gamma_c.iloc[0], 4),
        "gammas_exact": sorted(t[t.threshold_exact].gamma.tolist(), reverse=True),
        "gammas_not_exact": sorted(t[~t.threshold_exact].gamma.tolist(), reverse=True),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log-dir", type=Path, default=LOG_DIR)
    ap.add_argument("--latex", action="store_true",
                    help="write tab_hard_optima.tex into --out-dir")
    ap.add_argument("--out-dir", type=Path, default=TABLES_DIR)
    args = ap.parse_args()

    summary = pd.read_csv(args.log_dir / "statistical_summary.csv")
    runs = pd.read_csv(args.log_dir / "runs.csv")
    print(f"log: {args.log_dir}")
    print("setup:", setup_summary(runs))
    print(summary[summary.metric.isin(METRICS)][["stratum", "metric", "n", "mean"]]
          .to_string(index=False))
    print("low-temperature check:", low_temperature_summary(runs))
    print("six-node continuation:", six_node_summary(runs))
    if args.latex:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "tab_hard_optima.tex").write_text(optima_latex(summary) + "\n")
        print(f"wrote {args.out_dir / 'tab_hard_optima.tex'}")


if __name__ == "__main__":
    main()
