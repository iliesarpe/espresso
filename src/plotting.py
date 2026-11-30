"""
Single entry point for all paper plots. Add a new plot by:
  1. writing a `plot_<kind>(args)` function that reads its own data source
     and calls the shared style/save helpers below, and
  2. registering it in KINDS at the bottom of this file.

Do NOT create a second plotting script — extend this one.

Usage:
    python plotting.py --kind sweep_metric \
        --dataset eu_email --metric spearman_w --out plots/sweep

Every plot is saved as <out>/<dataname>.pdf, plus a legend saved on its own
as <out>/legend.pdf, per project convention.
"""

import os
import argparse
import glob
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# LaTeX-consistent labels. Keep these in sync with the names used in
# download_datasets.py / driver.py / n-espresso*.py so every figure imported
# into the paper uses the exact same wording as the text.
# ---------------------------------------------------------------------------

DATASET_LABELS = {
    "bitcoin_otc": "\\texttt{BIT}",
    "college_msg": "\\texttt{CM}",
    "eu_email": "\\texttt{EU}",
    "hollywood": "\\texttt{HW}",
    "pokec": "\\texttt{PK}",
    "bio-mouse-gene": "\\texttt{BMG}",
    "twitch_gamers": "\\texttt{TW}",
    "gemsec_facebook": "\\texttt{GS}",
    "wiki-talk": "\\texttt{WT}",
}

ALGO_LABELS = {
    "n-espresso": "$\\mathsf{N\\text{-}ESPRESSO}$",
    "n-espresso-r": "$\\mathsf{N\\text{-}ESPRESSO\\text{-}R}$",
    "espresso": "$\\mathsf{ESPRESSO}$",
    "app-n-espresso": "$\\mathsf{N\\text{-}ESPRESSO\\text{-}S}$",
    "adam": "$\\mathsf{ESPRESSO}$",
    "greedy": "$\\mathsf{Greedy}$",
    "bucketing": "$\\mathsf{Bucketing}$",
    "vertex_cover": "$\\mathsf{VertexCover}$",
}

METRIC_LABELS = {
    "spearman_w": "Spearman $\\rho$",
    "auc_roc_stc": "AUC-ROC (STC)",
    "auc_roc_w25": "AUC-ROC (top-25\\%)",
    "auc_pr_w25": "AUC-PR (top-25\\%)",
    "brier_stc": "Brier score",
    "runtime_s": "Runtime (sec)",
}

MARKERS = [".", "v", "^", "s", "p", "<", "h", "d", "H", ">"]

# Paper symbols for quantities shown on axes and titles. Psi is the normalized
# entropy deficit 1 - H(p)/(m log 2) (logged as `entropy_deficit`); Pi is the
# fraction of edges with p_e < 0.1 or p_e >= 0.9 (_decisiveness_from_counts).
ENTROPY_DEFICIT = r"\Psi(\mathbf{p})"
DECISIVENESS = r"\Pi(\mathbf{p})"
TAU_LABEL = r"$\tau=\gamma/\gamma_c$"

GRAPH_FAMILY_LABELS = {"er": "ER", "sbm": "SBM", "ba": "BA", "rgg": "RGG",
                       "real": "real-world"}


# ---------------------------------------------------------------------------
# Shared style / save helpers
# ---------------------------------------------------------------------------

def apply_latex_style():
    sns.set_theme()
    sns.set_style("whitegrid")
    plt.rc("text", usetex=True)
    plt.rc(
        "text.latex",
        preamble=(
            r"\RequirePackage[T1]{fontenc} "
            r"\RequirePackage[tt=false, type1=true]{libertine} "
            r"\RequirePackage[varqu]{zi4} "
            r"\RequirePackage[libertine]{newtxmath}"
        ),
    )


def get_palette(n):
    """tab10 for small method counts, viridis once it stops being distinguishable."""
    return sns.color_palette("tab10" if n <= 5 else "viridis", n_colors=n)


def style_axis(ax, bottom=True, left=False):
    ax.grid(linestyle="--", alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(bottom)
    ax.spines["left"].set_visible(left)


def save_fig(fig, out_dir, name):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.pdf", format="pdf", bbox_inches="tight")


def _latest_json(glob_pattern):
    """Most recently modified path matching glob_pattern, or None."""
    paths = sorted(glob.glob(glob_pattern), key=lambda p: Path(p).stat().st_mtime)
    return Path(paths[-1]) if paths else None


def save_legend(fig, ax, out_dir, name="legend", ncol=3, handles=None, labels=None):
    """Save the legend as its own standalone PDF, not embedded in the figure.

    By default pulls handles/labels from `ax` (single-axis case, e.g.
    per-method lines). Pass `handles`/`labels` explicitly when the legend
    entries are spread across multiple axes (e.g. one labeled artist per
    subplot) or aren't drawn from an axis at all (e.g. proxy `Patch`es).
    """
    legend = fig.legend(handles=handles, labels=labels, ncol=ncol)
    fig.canvas.draw()
    legend_bbox = legend.get_tightbbox(fig.canvas.get_renderer())
    legend_bbox = legend_bbox.transformed(fig.dpi_scale_trans.inverted())

    if handles is None:
        handles, labels = ax.get_legend_handles_labels()

    legend_fig, legend_ax = plt.subplots(figsize=(legend_bbox.width, legend_bbox.height))
    legend_squared = legend_ax.legend(
        handles, labels,
        bbox_to_anchor=(0, 0.1, 1, 1),
        bbox_transform=legend_fig.transFigure,
        frameon=False,
        fancybox=None,
        shadow=False,
        ncol=ncol,
        mode="expand",
    )
    legend_ax.axis("off")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    legend_fig.savefig(out_dir / f"{name}.pdf", bbox_extra_artists=[legend_squared])
    plt.close(legend_fig)
    legend.remove()


# ---------------------------------------------------------------------------
# Plot kinds
# ---------------------------------------------------------------------------

def plot_sweep_metric(args):
    """Metric vs. lambda for each method, one figure per dataset, from sweep_results.csv."""
    df = pd.read_csv(args.input)
    df = df[df["dataset"] == args.dataset]
    methods = sorted(df["method"].unique())
    clrs = get_palette(len(methods))

    fig, ax = plt.subplots(1, 1, figsize=(3, 2.2))
    for i, method in enumerate(methods):
        sub = df[df["method"] == method].sort_values("lambd")
        ax.plot(
            sub["lambd"], sub[args.metric],
            color=clrs[i], markerfacecolor="none", markeredgecolor=clrs[i],
            marker=MARKERS[i % len(MARKERS)], label=ALGO_LABELS.get(method, method),
        )
    ax.set_xscale("log")
    ax.set_title(DATASET_LABELS.get(args.dataset, args.dataset), fontsize=12)
    ax.set_xlabel("$\\lambda$", fontsize=12)
    ax.set_ylabel(METRIC_LABELS.get(args.metric, args.metric), fontsize=12)
    style_axis(ax)

    save_fig(fig, args.out, args.dataset)
    save_legend(fig, ax, args.out, ncol=min(len(methods), 4))
    plt.close(fig)


# --- p_e histogram families -------------------------------------------------
# These share a results-log shape (results/<sweep_type>/<dataset>/*.json)
# and a bar-chart-per-regime layout, so they share the helpers below.

def _decisiveness_from_counts(bin_edges, counts):
    total = counts.sum()
    if total == 0:
        return float("nan")
    low = counts[bin_edges[:-1] < 0.1].sum()
    high = counts[bin_edges[:-1] >= 0.9].sum()
    return float((low + high) / total)


def _bar_panel(ax, bin_edges, counts, title, color, hatch=None, label=None):
    widths = np.diff(bin_edges)
    ax.bar(bin_edges[:-1], counts, width=widths, align="edge",
           edgecolor="black", color=color, alpha=0.85, hatch=hatch, label=label)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("Probability ($p_e$)", fontsize=9)
    ax.set_xticks(np.arange(0.0, 1.1, 0.2))
    ax.set_xlim(-0.02, 1.02)
    ax.tick_params(labelsize=8)
    style_axis(ax)


# Same (alpha, lambda) / (lambda, gamma) cells recur across all three
# datasets, chosen as representative examples straight out of the grids
# described in the paper.
COLLAPSED_CELL = (0.1, 5e-05)      # decisiveness == 1.0 everywhere in the grid
SPREAD_HIGH_CELL = (1.0, 0.005)    # widest interior span above 0.5 everywhere in the grid
SPREAD_LOW_CELL = (1.0, 5.0)       # representative large-lambda hump below 0.5

BIMODAL_CELL = (0.05, 0.1)         # bimodal on all three datasets
RESOLVED_CELL = (0.05, 15.0)       # single low hump, gamma back above the bound at this lambda

# figure* spans both acmart/sigconf columns, so \includegraphics[width=\linewidth]
# scales the PDF to this width; matching figsize to it keeps fontsize= values
# equal to their actual printed point size instead of being shrunk on inclusion.
# figure (non-starred) sits in a single column instead: \the\columnwidth = 241.15pt.
ACM_SIGCONF_TEXTWIDTH_IN = 7.1
ACM_SIGCONF_COLUMNWIDTH_IN = 3.35

REGIME_STYLES = [
    (COLLAPSED_CELL,   "high",                "//"),
    (SPREAD_HIGH_CELL, "indecisive ($> 0.5$)",  "xx"),
    (SPREAD_LOW_CELL,  "indecisive ($< 0.5$)",   "\\\\"),
]

BIMODAL_STYLES = [
    (BIMODAL_CELL,  "bimodal (small $\\gamma$)",    "//"),
    (RESOLVED_CELL, "unimodal (large $\\gamma$)",   "xx"),
]


def _latex_num(x):
    """Short LaTeX form of a grid value: 0.1 -> 0.1, 5e-05 -> 5\\cdot10^{-5}."""
    if x != 0 and (abs(x) < 1e-3 or abs(x) >= 1e4):
        mantissa, exponent = f"{x:.0e}".split("e")
        return rf"{mantissa}\cdot10^{{{int(exponent)}}}"
    return f"{x:g}"


def plot_collapse_vs_spread(args):
    """Collapsed vs. spread-high vs. spread-low p_e regimes, from the hyperparam grid."""
    grid_dir = Path("results") / "hyperparam_sensitivity" / args.dataset
    path = _latest_json(str(grid_dir / "results_type1_*.json"))
    if path is None:
        raise SystemExit(
            f"No results/hyperparam_sensitivity/{args.dataset}/results_type1_*.json found. "
            f"Run driver.py --type hyperparam first.")
    with open(path) as f:
        data = json.load(f)
    cells = {}
    for x in data:
        if x["algorithm"] != "n-espresso":
            continue
        key = (x["parameters"]["alpha"], x["parameters"]["lambd"])
        cells.setdefault(key, []).append(x["p_summary"])

    colors = get_palette(3)
    fig, axes = plt.subplots(
        1, 3, figsize=(ACM_SIGCONF_TEXTWIDTH_IN, 1.9), sharey=True)
    for ax, (key, tag, hatch), color in zip(axes, REGIME_STYLES, colors):
        if key not in cells:
            raise SystemExit(f"{args.dataset}: cell alpha={key[0]}, lambda={key[1]} not found in grid.")
        summaries = cells[key]
        bin_edges = np.array(summaries[0]["bin_edges"])
        # n-espresso is deterministic, so repeated runs of the same cell are
        # identical; take the first rather than averaging across runs.
        counts = np.array(summaries[0]["counts"])
        dec = _decisiveness_from_counts(bin_edges, counts)
        proportions = counts / counts.sum()
        title = (f"$\\alpha{{=}}{_latex_num(key[0])}$, $\\lambda{{=}}{_latex_num(key[1])}$, "
                 f"${DECISIVENESS}{{=}}{dec:.1f}$")
        _bar_panel(ax, bin_edges, proportions, title, color, hatch=hatch, label=tag)
    axes[0].set_ylabel("Fraction of edges", fontsize=9)
    fig.suptitle(DATASET_LABELS.get(args.dataset, args.dataset), fontsize=12, y=0.85)
    fig.tight_layout()
    #plt.show()
    #exit(0)

    save_fig(fig, args.out, f"collapse_vs_spread_{args.dataset}")
    handles = [Patch(facecolor=c, hatch=h, edgecolor="black", label=tag)
               for (_, tag, h), c in zip(REGIME_STYLES, colors)]
    save_legend(fig, axes[0], args.out, name="legend_collapse_vs_spread",
                ncol=3, handles=handles, labels=[t for _, t, _ in REGIME_STYLES])
    plt.close(fig)


def plot_gamma_free_bimodal(args):
    """Bimodal (de-regularized) vs. resolved p_e regime, from the gamma-free sweep."""
    sweep_dir = Path("results") / "gamma_free" / args.dataset
    path = _latest_json(str(sweep_dir / "sweep_nespresso_hist_*.json"))
    if path is None:
        raise SystemExit(
            f"No results/gamma_free/{args.dataset}/sweep_nespresso_hist_*.json found. "
            f"Run driver.py --type gamma-free --methods nespresso first.")
    with open(path) as f:
        data = json.load(f)
    cells = {}
    for key, summary in data.items():
        lambd_s, gamma_s = key.split(",")
        cells[(float(lambd_s), float(gamma_s))] = summary

    colors = get_palette(2)
    fig, axes = plt.subplots(
        1, 2, figsize=(ACM_SIGCONF_COLUMNWIDTH_IN, 1.7), sharey=True)
    for ax, (key, tag, hatch), color in zip(axes, BIMODAL_STYLES, colors):
        if key not in cells:
            raise SystemExit(f"{args.dataset}: cell lambda={key[0]}, gamma={key[1]} not found in sweep.")
        s = cells[key]
        bin_edges = np.array(s["bin_edges"])
        counts = np.array(s["counts"])
        dec = _decisiveness_from_counts(bin_edges, counts)
        proportions = counts / counts.sum()
        title = (f"$\\lambda{{=}}{_latex_num(key[0])}$, $\\gamma{{=}}{_latex_num(key[1])}$, "
                 f"${DECISIVENESS}{{=}}{dec:.2f}$")
        _bar_panel(ax, bin_edges, proportions, title, color, hatch=hatch, label=tag)
    axes[0].set_ylabel("Fraction of edges", fontsize=9)
    #fig.suptitle(DATASET_LABELS.get(args.dataset, args.dataset), fontsize=10, y=0.85)
    fig.tight_layout()

    save_fig(fig, args.out, f"gamma_free_bimodal_{args.dataset}")
    handles = [Patch(facecolor=c, hatch=h, edgecolor="black", label=tag)
               for (_, tag, h), c in zip(BIMODAL_STYLES, colors)]
    save_legend(fig, axes[0], args.out, name="legend_gamma_free_bimodal",
                ncol=2, handles=handles, labels=[t for _, t, _ in BIMODAL_STYLES])
    plt.close(fig)


def _closest_gamma(cells, lambd, target_gamma, tol_rel=0.01):
    candidates = [g for (l, g) in cells if abs(l - lambd) < 1e-9]
    if not candidates:
        raise SystemExit(f"No sweep cells found for lambd={lambd}.")
    best = min(candidates, key=lambda g: abs(g - target_gamma))
    rel_err = abs(best - target_gamma) / max(target_gamma, 1e-12)
    if rel_err > tol_rel:
        print(f"WARNING: closest available gamma to target {target_gamma:.4f} is "
              f"{best:.4f} ({rel_err*100:.1f}% off). Rerun sweep.py with "
              f"'--extra-gammas {target_gamma:.6f}' to get an exact cell.")
    return best


def plot_gamma_decisiveness(args):
    """Bound-derived vs. spectrally-derived gamma p_e histograms, at a fixed lambda."""
    if args.lambd is None:
        raise SystemExit("--lambd is required for --kind gamma_decisiveness")

    sweep_dir = Path("results") / "gamma_free" / args.dataset
    sweep_path = _latest_json(str(sweep_dir / "sweep_nespresso_[0-9]*.json"))
    if sweep_path is None:
        raise SystemExit(
            f"No results/gamma_free/{args.dataset}/sweep_nespresso_*.json found. "
            f"Run sweep.py --datasets {args.dataset} --methods nespresso first.")
    with open(sweep_path) as f:
        sweep_data = json.load(f)
    cells = {}
    for key, p_dict in sweep_data.items():
        lambd_s, gamma_s = key.split(",")
        cells[(float(lambd_s), float(gamma_s))] = p_dict

    tightness_dir = Path("results") / "gamma_tightness" / args.dataset
    tight_path = _latest_json(str(tightness_dir / "tightness_*.json"))
    if tight_path is None:
        raise SystemExit(
            f"No results/gamma_tightness/{args.dataset}/tightness_*.json found. "
            f"Run gamma_bound_tightness.py --dataset {args.dataset} first.")
    with open(tight_path) as f:
        record = json.load(f)
    delta = record["delta"]
    gamma_bound = args.lambd * record["W_max"] / 4.0 + delta
    gamma_spectral = args.lambd * record["lambda_max"] / 4.0 + delta

    g_bound_actual = _closest_gamma(cells, args.lambd, gamma_bound)
    g_spectral_actual = _closest_gamma(cells, args.lambd, gamma_spectral)
    p_bound = np.array(list(cells[(args.lambd, g_bound_actual)].values()))
    p_spectral = np.array(list(cells[(args.lambd, g_spectral_actual)].values()))

    bins = np.arange(0.0, 1.0 + 0.05, 0.05)
    color = get_palette(1)[0]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, gamma, p_arr, tag in [
        (axes[0], g_bound_actual, p_bound, "current (bound-derived) $\\gamma$"),
        (axes[1], g_spectral_actual, p_spectral, "spectrally-derived $\\gamma$"),
    ]:
        counts, bin_edges = np.histogram(p_arr, bins=bins)
        dec = float(((p_arr <= 0.1) | (p_arr >= 0.9)).mean())
        title = f"{tag}\n$\\gamma$={gamma:.3f}, decisiveness={dec:.1f}"
        _bar_panel(ax, bin_edges, counts, title, color)
    axes[0].set_ylabel("Number of edges")
    fig.suptitle(f"{DATASET_LABELS.get(args.dataset, args.dataset)}: $p_e$ distribution at $\\lambda$={args.lambd} "
                 f"(current vs.\\ spectrally-justified $\\gamma$)")
    fig.tight_layout()

    save_fig(fig, args.out, f"gamma_decisiveness_{args.dataset}_lambd{args.lambd}")
    plt.close(fig)


# The 3 datasets used throughout the paper's regime figures (Figs.
# collapse-vs-spread, gamma-free-bimodal).
REGIME_DATASETS = ["bitcoin_otc", "college_msg", "eu_email"]

# Where the paper figures land; set ESPRESSO_FIGURES_DIR to write them elsewhere.
PAPER_FIGURES_DIR = Path(os.environ.get(
    "ESPRESSO_FIGURES_DIR", Path(__file__).resolve().parent / "results" / "paper" / "figures"))


def plot_regimes(args):
    """Regenerate all 6 regime plots (collapse_vs_spread + gamma_free_bimodal,
    x3 datasets) plus their 2 standalone legends in one shot, straight into
    results/paper/figures/ (or --out, if given)."""
    for dataset in REGIME_DATASETS:
        sub_args = argparse.Namespace(**{**vars(args), "dataset": dataset})
        plot_collapse_vs_spread(sub_args)
        plot_gamma_free_bimodal(sub_args)


def plot_gradient_l1_ceiling(args):
    """L1 gradient error vs. sample size s, for RQ:scalability.

    ||grad_F - grad_F~||_1 = lambd * l1_error_V exactly (the -alpha and
    -gamma*log(...) terms are identical between exact and sampled gradients;
    only the triangle/edPress term T_e differs -- see gradient_convergence.py's
    module docstring). One solid line per --lambdas value (real measured
    error, colored); one flat dashed reference line per --eps-targets value
    at height lambd*eps*m (the theorem's per-iteration ceiling), same color
    as its lambd, differentiated by line style. Both are pure arithmetic on
    the single stored l1_error_V per (dataset, s, seed) -- no re-running the
    optimizer/sampler per lambd or eps.

    Reads all results/gradient_convergence/gradconv_*.json (small-dataset
    unguarded runs and driver.py --type grad-convergence-scalability's
    per-dataset large-dataset runs both land here), filtered to --dataset and
    --p-vector (default "converged", the practically relevant solution --
    "p0" is a fixed synthetic starting point, not what the algorithm
    actually converges to)."""
    if not args.lambdas:
        raise SystemExit("--lambdas is required for --kind gradient_l1_ceiling")
    if not args.eps_targets:
        raise SystemExit("--eps-targets is required for --kind gradient_l1_ceiling")

    paths = sorted(glob.glob(str(Path("results") / "gradient_convergence" / "gradconv_*.json")))
    if not paths:
        raise SystemExit(
            "No results/gradient_convergence/gradconv_*.json found. Run "
            "gradient_convergence.py or "
            "driver.py --type grad-convergence-scalability first.")

    p_vector = args.p_vector or "converged"
    rows = []
    for p in paths:
        with open(p) as f:
            data = json.load(f)
        # The glob above also matches driver.py --type grad-convergence-scalability's
        # own status-summary logs (gradconv_scalability_*.json -- per-dataset
        # success/timeout/error rows, no l1_error_V/p_vector). .get() so those
        # are silently skipped instead of KeyError-ing on a missing p_vector.
        rows.extend(r for r in data.get("rows", [])
                    if r.get("dataset") == args.dataset and r.get("p_vector") == p_vector)
    if not rows:
        raise SystemExit(f"No gradconv rows for dataset={args.dataset}, p_vector={p_vector}.")

    m = rows[0]["m"]
    sample_sizes = sorted({r["sample_size"] for r in rows})

    colors = get_palette(len(args.lambdas))
    line_styles = ["--", ":", "-.", (0, (3, 1, 1, 1))]

    fig, ax = plt.subplots(1, 1, figsize=(4, 3))
    for i, lambd in enumerate(args.lambdas):
        means, stds = [], []
        for s in sample_sizes:
            l1s = [r["l1_error_V"] for r in rows if r["sample_size"] == s]
            means.append(lambd * float(np.mean(l1s)))
            stds.append(lambd * float(np.std(l1s)))
        ax.errorbar(sample_sizes, means, yerr=stds, color=colors[i], marker=MARKERS[i],
                    label=f"$\\lambda$={lambd:g} (actual)")
        for j, eps in enumerate(args.eps_targets):
            ceiling = lambd * eps * m
            labb = r"$\tilde{\varepsilon}$" + f"={eps:g} ceiling"
            ax.axhline(ceiling, color=colors[i],
                       linestyle=line_styles[j % len(line_styles)], alpha=0.7,
                       label=f"$\\lambda$={lambd:g}, {labb}")

    ax.set_xlabel("Sample size $s$", fontsize=12)
    ax.set_ylabel("$\\|\\nabla F - \\tilde{\\nabla} F\\|_1$", fontsize=12)
    ax.set_yscale("log")
    ax.set_title(DATASET_LABELS.get(args.dataset, args.dataset), fontsize=12)
    style_axis(ax)

    save_fig(fig, args.out, f"gradient_l1_ceiling_{args.dataset}")
    save_legend(fig, ax, args.out, name=f"legend_gradient_l1_ceiling_{args.dataset}", ncol=2)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Spectral transition (Q1): data written by gallai_irregularity_experiment.py
# and transition_experiment.py; these kinds only re-plot their saved tables.
# ---------------------------------------------------------------------------

TRANSITION_RESULTS = Path(__file__).resolve().parent / "results"


def _bool_column(frame, column):
    return frame[column].astype(str).str.lower().eq("true")


def plot_transition_irregularity(args):
    """Mean Psi(p) vs tau on near-regular Gallai graphs, binned by R_Gamma (Fig. 2b)."""
    data_dir = Path(args.transition_dir or TRANSITION_RESULTS / "gallai_irregularity")
    runs = pd.read_csv(data_dir / "gallai_irregularity_runs.csv")
    summary = pd.read_csv(data_dir / "gallai_irregularity_summary.csv")
    runs = runs[_bool_column(runs, "best_found") & _bool_column(runs, "converged")]

    # One level for the exactly regular graphs, then 5 quantile bins of R_Gamma;
    # each curve is labelled by the median R_Gamma of its bin.
    exact = summary["residual_field_strength"] <= 1e-12
    summary["level"] = -1
    summary.loc[~exact, "level"] = pd.qcut(
        summary.loc[~exact, "residual_field_strength"], q=5, labels=False, duplicates="drop")
    runs = runs.merge(summary[["graph_id", "level"]], on="graph_id")
    medians = summary.groupby("level")["residual_field_strength"].median().sort_index()
    colors = dict(zip(medians.index, sns.color_palette("viridis", len(medians))))

    fig, ax = plt.subplots(figsize=(3.0, 2.0))
    for level, r_gamma in medians.items():
        pivot = runs[runs["level"] == level].pivot_table(
            index="tau", columns="graph_id", values="entropy_deficit")
        tau = pivot.index.to_numpy(float)
        ax.plot(tau, pivot.mean(axis=1), color=colors[level], linewidth=1.6,
                label=rf"$R_\Gamma={r_gamma:.3f}$")
        ax.fill_between(tau, pivot.quantile(0.1, axis=1), pivot.quantile(0.9, axis=1),
                        color=colors[level], alpha=0.12, linewidth=0)
    ax.axvline(1.0, color="0.25", linestyle="--", linewidth=1.0)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 2, 4])
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel(TAU_LABEL)
    ax.set_ylabel(f"${ENTROPY_DEFICIT}$")
    ax.legend(frameon=False, fontsize=7.5)
    style_axis(ax, left=True)
    save_fig(fig, args.out, "transition_gallai_irregularity")
    plt.close(fig)


def plot_transition_residual(args):
    """Psi(p) at tau=1 vs R_Gamma, one panel per synthetic family (appendix)."""
    data_dir = Path(args.transition_dir or TRANSITION_RESULTS / "transition_designed80")
    residuals = pd.read_csv(data_dir / "transition_synthetic_residuals.csv")
    families = [f for f in ("er", "sbm", "ba", "rgg") if f in set(residuals["graph_family"])]
    colors = dict(zip(families, get_palette(len(families))))

    fig, axes = plt.subplots(1, len(families), figsize=(3.25 * len(families), 3.15),
                             squeeze=False, sharey=True)
    for ax, family in zip(axes[0], families):
        group = residuals[residuals["graph_family"] == family]
        x = group["residual_field_strength"].to_numpy(float)
        y = group["entropy_deficit_at_tau_1"].to_numpy(float)
        for degree, marker in zip(sorted(group["target_mean_degree"].unique()), ("o", "s")):
            sub = group[np.isclose(group["target_mean_degree"], degree)]
            ax.scatter(sub["residual_field_strength"], sub["entropy_deficit_at_tau_1"],
                       s=26, marker=marker, color=colors[family], alpha=0.72,
                       label=rf"$\bar k={degree:g}$")
        coefficients = np.polyfit(x, y, 1)
        grid = np.linspace(x.min(), x.max(), 100)
        ax.plot(grid, np.polyval(coefficients, grid), color="black", linestyle="--",
                linewidth=1)
        pearson = np.corrcoef(x, y)[0, 1]
        spearman = pd.Series(x).corr(pd.Series(y), method="spearman")
        ax.text(0.05, 0.94, rf"$r={pearson:.2f}$" + "\n" + rf"$\rho={spearman:.2f}$",
                transform=ax.transAxes, ha="left", va="top", fontsize=8)
        ax.set_title(f"{GRAPH_FAMILY_LABELS[family]} ({len(group)} graphs)")
        ax.set_xlabel(r"Gallai irregularity $R_\Gamma$")
        style_axis(ax, left=True)
    axes[0, 0].set_ylabel(f"${ENTROPY_DEFICIT}$ at $\\gamma=\\gamma_c$")
    axes[0, -1].legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout(w_pad=1.6)
    save_fig(fig, args.out, "transition_random_residual")
    plt.close(fig)


def plot_transition_onset(args):
    """Theoretical gamma_c vs observed onset hat-gamma_Psi (Fig. 2c).

    Needs the absolute-gamma-grid runs of transition_experiment.py: the
    synthetic summary in --transition-dir and the real-graph summary in
    --real-transition-dir (column gamma_onset_DH = argmax |dPsi/dlog gamma|).
    """
    if not args.transition_dir or not args.real_transition_dir:
        raise SystemExit("--kind transition_onset needs --transition-dir (synthetic, "
                         "absolute grid) and --real-transition-dir (real, absolute grid).")
    frames = []
    for path, keep in ((Path(args.transition_dir), lambda f: f != "real"),
                       (Path(args.real_transition_dir), lambda f: f == "real")):
        summary = pd.read_csv(path / "transition_summary.csv")
        if not summary.get("gamma_grid", pd.Series(dtype=str)).astype(str).eq("absolute").all():
            raise SystemExit(f"{path}: transition_summary.csv is not an absolute-gamma-grid run.")
        summary = summary[summary["graph_family"].map(keep) &
                          (summary["alpha_mode"] == "balanced")]
        frames.append(summary.dropna(subset=["gamma_c_minus", "gamma_onset_DH"]))
    synthetic, real = frames

    fig, ax = plt.subplots(figsize=(3.0, 2.0))
    families = [f for f in ("er", "sbm", "ba", "rgg") if f in set(synthetic["graph_family"])]
    # Opaque markers with a thin white edge: with transparency the overlapping
    # points blend and no longer show the tab10 family colors.
    for family, color in zip(families, get_palette(len(families))):
        group = synthetic[synthetic["graph_family"] == family]
        ax.scatter(group["gamma_c_minus"], group["gamma_onset_DH"], s=24, color=color,
                   edgecolor="white", linewidth=0.3, label=GRAPH_FAMILY_LABELS[family])
    ax.scatter(real["gamma_c_minus"], real["gamma_onset_DH"], s=55, marker="*",
               color="black", edgecolor="white", linewidth=0.35,
               label=GRAPH_FAMILY_LABELS["real"], zorder=5)
    for _, row in real.iterrows():
        ax.annotate(DATASET_LABELS.get(row["graph_id"], row["graph_id"]),
                    (row["gamma_c_minus"], row["gamma_onset_DH"]), xytext=(3, 3),
                    textcoords="offset points", fontsize=7, zorder=6)
    values = pd.concat([synthetic, real])[["gamma_c_minus", "gamma_onset_DH"]].to_numpy(float)
    values = values[values > 0]
    ax.plot([values.min(), values.max()], [values.min(), values.max()], "k--",
            linewidth=1, label="identity")
    ax.set_xscale("log")
    ax.set_yscale("log")
    # Log axes over less than two decades get a single default label (10^0);
    # label 1-2-5 values inside the data range in plain decimals instead.
    lo, hi = values.min(), values.max()
    ticks = [t for t in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10) if lo / 1.5 <= t <= hi * 1.5]
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(plain)
        axis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"$\gamma_c$")
    ax.set_ylabel(r"$\widehat{\gamma}_{\Psi}$")
    ax.tick_params(axis="both", labelsize=8, pad=1)
    style_axis(ax, left=True)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=3,
               frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.12))
    save_fig(fig, args.out, "transition_predicted_vs_empirical_with_real")
    plt.close(fig)


def plot_transition_collapse(args):
    """Psi(p) vs tau = gamma/gamma_c^- for every graph (appendix Fig. 6).

    Uses the same absolute-gamma-grid runs as --kind transition_onset: the
    synthetic runs in --transition-dir and the real-graph runs in
    --real-transition-dir. One thin line per synthetic graph, colored by
    family; one dashed black line per real dataset.
    """
    if not args.transition_dir or not args.real_transition_dir:
        raise SystemExit("--kind transition_collapse needs --transition-dir (synthetic, "
                         "absolute grid) and --real-transition-dir (real, absolute grid).")
    frames = []
    for path, keep in ((Path(args.transition_dir), lambda f: f != "real"),
                       (Path(args.real_transition_dir), lambda f: f == "real")):
        runs = pd.read_csv(path / "transition_runs.csv")
        if not runs["gamma_grid"].astype(str).eq("absolute").all():
            raise SystemExit(f"{path}: transition_runs.csv is not an absolute-gamma-grid run.")
        runs = runs[runs["graph_family"].map(keep) & (runs["alpha_mode"] == "balanced") &
                    _bool_column(runs, "best_found") & _bool_column(runs, "converged")]
        frames.append(runs.assign(tau=runs["gamma"] / runs["gamma_c_minus"]))
    synthetic, real = frames
    tau_max = 4.0

    fig, ax = plt.subplots(figsize=(3.0, 2.0))
    families = [f for f in ("er", "sbm", "ba", "rgg") if f in set(synthetic["graph_family"])]
    for family, color in zip(families, get_palette(len(families))):
        for _, curve in synthetic[synthetic["graph_family"] == family].groupby("graph_id"):
            curve = curve.sort_values("tau")
            ax.plot(curve["tau"], curve["entropy_deficit"], color=color, alpha=0.35,
                    linewidth=0.8)
        ax.plot([], [], color=color, linewidth=1.5, label=GRAPH_FAMILY_LABELS[family])
    # Real-dataset labels go just right of the axis, at the height of each curve
    # at tau_max, pushed apart so that close curves (BIT, CM) stay readable.
    ends = []
    for graph_id, curve in real.groupby("graph_id"):
        curve = curve.sort_values("tau")
        ax.plot(curve["tau"], curve["entropy_deficit"], color="black", linestyle="--",
                linewidth=1.0, zorder=4)
        ends.append([float(np.interp(tau_max, curve["tau"], curve["entropy_deficit"])),
                     graph_id])
    ends.sort()
    min_gap = 0.08
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + min_gap)
    for y, graph_id in ends:
        ax.annotate(DATASET_LABELS.get(graph_id, graph_id), (tau_max, y), xytext=(3, 0),
                    textcoords="offset points", fontsize=7, ha="left", va="center",
                    annotation_clip=False)
    ax.plot([], [], color="black", linestyle="--", linewidth=1.0,
            label=GRAPH_FAMILY_LABELS["real"])
    ax.axvline(1.0, color="0.25", linestyle="--", linewidth=1.0)
    ax.set_xlim(0, tau_max)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel(r"$\tau=\gamma/\gamma_c^-$")
    ax.set_ylabel(f"${ENTROPY_DEFICIT}$")
    ax.tick_params(axis="both", labelsize=8, pad=1)
    style_axis(ax, left=True)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=3,
               frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.12))
    save_fig(fig, args.out, "transition_data_collapse")
    plt.close(fig)


KINDS = {
    "sweep_metric": plot_sweep_metric,
    "transition_irregularity": plot_transition_irregularity,
    "transition_residual": plot_transition_residual,
    "transition_onset": plot_transition_onset,
    "transition_collapse": plot_transition_collapse,
    "collapse_vs_spread": plot_collapse_vs_spread,
    "gamma_free_bimodal": plot_gamma_free_bimodal,
    "gamma_decisiveness": plot_gamma_decisiveness,
    "regimes": plot_regimes,
    "gradient_l1_ceiling": plot_gradient_l1_ceiling,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", required=True, choices=sorted(KINDS.keys()))
    parser.add_argument("--dataset", help="dataset key, e.g. eu_email (ignored by --kind regimes, which loops all 3)")
    parser.add_argument("--metric", help="column name to plot, e.g. spearman_w")
    parser.add_argument("--lambd", type=float, help="lambda value (required for --kind gamma_decisiveness)")
    parser.add_argument("--lambdas", nargs="+", type=float,
                         help="lambda values, one empirical line each (required for --kind gradient_l1_ceiling)")
    parser.add_argument("--eps-targets", nargs="+", type=float,
                         help="target epsilon (errEst) values, one ceiling line each per lambda "
                              "(required for --kind gradient_l1_ceiling)")
    parser.add_argument("--p-vector", choices=["p0", "converged"], default=None,
                         help="which p_vector's rows to plot (--kind gradient_l1_ceiling; default 'converged')")
    parser.add_argument("--input", default="sweep_results.csv", help="path to the results file")
    parser.add_argument("--out", default=None,
                         help="output folder, e.g. plots/sweep (defaults to plots/, or results/paper/figures "
                              "for --kind regimes/gradient_l1_ceiling)")
    parser.add_argument("--transition-dir", default=None,
                         help="saved transition results (--kind transition_*); defaults to the "
                              "run under results/")
    parser.add_argument("--real-transition-dir", default=None,
                         help="real-graph absolute-grid transition results (--kind transition_onset)")
    args = parser.parse_args()
    if args.out is None:
        args.out = (str(PAPER_FIGURES_DIR)
                    if args.kind in ("regimes", "gradient_l1_ceiling") else "plots")

    apply_latex_style()
    KINDS[args.kind](args)


if __name__ == "__main__":
    main()
