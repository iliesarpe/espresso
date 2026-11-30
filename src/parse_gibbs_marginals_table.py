"""
Parse gibbs_marginal_experiment.py's logged CSVs into the paper's exact
Gibbs-marginal table (tab:gibbsMarginals), sized for one column:

    family | tau>=1: mean TV, max TV, Delta, rho | tau<1: mean TV, max TV, Delta, rho

For an edge e, the total-variation distance between Bernoulli(p_e) and
Bernoulli(mu_e) is |p_e - mu_e|. For one graph G with m edges at one
temperature (one logged condition), define

    TV(G, gamma)    = (1/m) sum_e |p_e - mu_e|
    Delta(G, gamma) = (1/m) sum_e (|p_e - 1/2| - |mu_e - 1/2|)

Both are computed from the per-edge log gibbs_marginal_edges.csv. "Mean TV"
and Delta in the table are the averages of TV(G, gamma) and Delta(G, gamma)
over the graphs and temperatures of a (family, regime) cell, so every graph
counts equally. "Max TV" is the logged pooled_max_error (largest |p_e - mu_e|
in the cell) and rho is the logged pooled Spearman correlation between p_e
and mu_e. For even cycles the exact marginals are all 1/2 (by symmetry), so
rho is undefined and printed as "--". Delta > 0 means the ESPRESSO
probabilities are on average further from 1/2 than the exact marginals
(more confident); Delta(G, gamma) <= TV(G, gamma) always.

Also prints the tau = 4 marginal MAE: the mean over the four random families
of their per-family mean MAE.

Usage (from src/):
    python parse_gibbs_marginals_table.py            # plain summary
    python parse_gibbs_marginals_table.py --latex    # writes results/paper/tables/tab_gibbs_marginals.tex
"""
import os
import argparse
import math
from pathlib import Path

import pandas as pd

LOG_DIR = Path(__file__).resolve().parent / "results" / "gibbs_marginals"
TABLES_DIR = Path(os.environ.get(
    "ESPRESSO_TABLES_DIR", Path(__file__).resolve().parent / "results" / "paper" / "tables"))
FAMILIES = [("er", r"\famER"), ("sbm", r"\famSBM"), ("ba", r"\famBA"),
            ("rgg", r"\famRGG"),
            ("even_cycle", "Even cycle")]
RANDOM_FAMILIES = ["er", "sbm", "ba", "rgg"]
REGIMES = [("convex", r"$\tau\geq1$"), ("nonconvex", r"$\tau<1$")]


def fmt(x):
    """Three decimals without the leading zero (.033); NaN -> '--'."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    x = round(float(x), 3) + 0.0  # + 0.0 turns -0.0 into 0.0, so no "-.000"
    return f"{x:.3f}".replace("0.", ".", 1) if x < 1 else f"{x:.3f}"


def per_graph_means(edges):
    """Mean over (graph, temperature) conditions of TV(G, gamma) and Delta(G, gamma)."""
    edges = edges.assign(
        delta=(edges.p_mean_field - 0.5).abs() - (edges.mu_exact - 0.5).abs())
    per_graph = (edges.groupby(["graph_family", "regime", "graph_id", "tau"])
                 .agg(tv=("abs_error", "mean"), delta=("delta", "mean")))
    return (per_graph.groupby(["graph_family", "regime"])
            .agg(mean_graph_TV=("tv", "mean"), mean_graph_delta=("delta", "mean"))
            .reset_index())


def to_latex(summary):
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{",
        r"Distance between the \espresso probabilities $p_e^*$ and the exact",
        r"Gibbs marginals $\mu_e$ on graphs with at most $20$ edges.",
        r"For each edge, $|p_e^*-\mu_e|$ is the total-variation (TV) distance",
        r"between the Bernoulli distributions with parameters $p_e^*$ and $\mu_e$.",
        r"``Mean'' and $\Delta$ are the averages of $\mathrm{TV}(G,\gamma)$ and",
        r"$\Delta(G,\gamma)$ over the graphs and values of $\gamma$;",
        r"``Max'' is the largest $|p_e^*-\mu_e|$.",
        r"$\Delta>0$ means that $p_e^*$ is on average further from $1/2$ than",
        r"$\mu_e$. $\rho$ is the Spearman correlation",
        r"between $p_e^*$ and $\mu_e$, undefined for even cycles since",
        r"$\mu_e=1/2$ for every edge.",
        r"}",
        r"\label{tab:gibbsMarginals}",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"& \multicolumn{4}{c}{$\tau\geq1$ (convex)}"
        r" & \multicolumn{4}{c}{$\tau<1$ (non-convex)} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"& \multicolumn{2}{c}{TV} & & & \multicolumn{2}{c}{TV} & & \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){6-7}",
        r"Family & Mean & Max & $\Delta$ & $\rho$ & Mean & Max & $\Delta$ & $\rho$ \\",
        r"\midrule",
    ]
    for fam, label in FAMILIES:
        cells = []
        for regime, _ in REGIMES:
            r = summary[(summary.graph_family == fam) & (summary.regime == regime)].iloc[0]
            cells += [r.mean_graph_TV, r.pooled_max_error, r.mean_graph_delta,
                      r.pooled_Spearman]
        lines.append(f"{label} & " + " & ".join(fmt(c) for c in cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def tau4_mae(by_temp):
    t = by_temp[(by_temp.tau == 4.0) & by_temp.graph_family.isin(RANDOM_FAMILIES)]
    return t.mean_MAE.mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log-dir", type=Path, default=LOG_DIR)
    ap.add_argument("--latex", action="store_true",
                    help="write tab_gibbs_marginals.tex into --out-dir")
    ap.add_argument("--out-dir", type=Path, default=TABLES_DIR)
    args = ap.parse_args()

    summary = pd.read_csv(args.log_dir / "gibbs_marginal_summary.csv")
    edges = pd.read_csv(args.log_dir / "gibbs_marginal_edges.csv")
    summary = summary.merge(per_graph_means(edges), on=["graph_family", "regime"], how="left")
    by_temp = pd.read_csv(args.log_dir / "gibbs_marginal_by_temperature.csv")
    print(summary[["graph_family", "regime", "num_graphs", "mean_graph_TV", "pooled_max_error",
                   "mean_graph_delta", "pooled_Spearman"]].to_string(index=False))
    print(f"tau=4 marginal MAE (mean over {', '.join(RANDOM_FAMILIES)}): {tau4_mae(by_temp):.4f}")
    if args.latex:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        out_path = args.out_dir / "tab_gibbs_marginals.tex"
        out_path.write_text(to_latex(summary) + "\n")
        print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
