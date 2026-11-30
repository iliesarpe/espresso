#!/usr/bin/env python3
"""Make configurable exact-Gibbs versus ESPRESSO figures from saved CSVs."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


FAMILY_LABELS = {
    "even_cycle": "even cycles", "er": "ER", "sbm": "SBM",
    "ba": "BA", "rgg": "RGG",
}


def correlations(frame, x, y):
    if len(frame) < 3 or frame[x].std() == 0 or frame[y].std() == 0:
        return float("nan")
    return float(frame[[x, y]].corr(method="spearman").iloc[0, 1])


def scatter_figure(edges, output, args):
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=tuple(args.scatter_figsize),
                             sharex="row", sharey="row")
    panels = [
        ("nonconvex", r"non-convex ($\tau<1$)"),
        ("convex", r"convex boundary/regime ($\tau\geq1$)"),
    ]
    for column, (regime, title) in enumerate(panels):
        data = edges[edges["regime"] == regime]
        if data.empty:
            raise ValueError(f"no edge rows in {regime} regime")
        marginal_ax = axes[0, column]
        marginal_ax.hexbin(
            data["mu_exact"], data["p_mean_field"], mincnt=1,
            gridsize=args.hexbin_gridsize, extent=(0, 1, 0, 1),
            cmap=args.cmap, linewidths=0)
        marginal_ax.plot([0, 1], [0, 1], "--", color="0.25", linewidth=1)
        marginal_ax.set(title=title, xlim=(-0.02, 1.02), ylim=(-0.02, 1.02),
                        ylabel=r"ESPRESSO $p_e$" if column == 0 else None)
        rho = correlations(data, "mu_exact", "p_mean_field")
        marginal_ax.text(
            0.04, 0.96,
            rf"MAE $={data['abs_error'].mean():.3f}$" + "\n" +
            rf"Spearman $={rho:.3f}$",
            transform=marginal_ax.transAxes, va="top", fontsize=8,
            bbox={"facecolor": "white", "alpha": 0.82, "edgecolor": "none"})

        entropy_ax = axes[1, column]
        entropy_limit = np.log(2)
        entropy_ax.hexbin(
            data["entropy_mu"], data["entropy_p"], mincnt=1,
            gridsize=args.hexbin_gridsize,
            extent=(0, entropy_limit, 0, entropy_limit), cmap=args.cmap,
            linewidths=0)
        entropy_ax.plot([0, entropy_limit], [0, entropy_limit], "--",
                        color="0.25", linewidth=1)
        entropy_ax.set(
            xlim=(-0.015, entropy_limit + 0.015),
            ylim=(-0.015, entropy_limit + 0.015),
            xlabel=r"exact marginal entropy $H(\mu_e)$",
            ylabel=r"ESPRESSO entropy $H(p_e)$" if column == 0 else None)
        entropy_rho = correlations(data, "entropy_mu", "entropy_p")
        entropy_ax.text(
            0.04, 0.96,
            rf"MAE $={data['abs_entropy_error'].mean():.3f}$" + "\n" +
            rf"Spearman $={entropy_rho:.3f}$",
            transform=entropy_ax.transAxes, va="top", fontsize=8,
            bbox={"facecolor": "white", "alpha": 0.82, "edgecolor": "none"})
    axes[0, 0].set_xlabel(r"exact Gibbs marginal $\mu_e$")
    axes[0, 1].set_xlabel(r"exact Gibbs marginal $\mu_e$")
    axes[0, 0].text(-0.18, 1.08, "(a)", transform=axes[0, 0].transAxes,
                    fontweight="bold")
    axes[1, 0].text(-0.18, 1.08, "(b)", transform=axes[1, 0].transAxes,
                    fontweight="bold")
    fig.tight_layout(w_pad=1.5, h_pad=1.4)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)


def temperature_figure(temperature, conditions, output, args):
    sns.set_theme(style="whitegrid")
    families = list(dict.fromkeys(temperature["graph_family"]))
    colors = dict(zip(families, sns.color_palette("colorblind", len(families))))
    fig, axes = plt.subplots(1, 2, figsize=tuple(args.temperature_figsize))
    for family in families:
        data = temperature[temperature["graph_family"] == family].sort_values("tau")
        label = FAMILY_LABELS.get(family, family)
        axes[0].plot(data["tau"], data["mean_MAE"], marker="o", markersize=3,
                     linewidth=1.4, color=colors[family], label=label)
        axes[1].plot(data["tau"], data["mean_entropy_MAE"], marker="o",
                     markersize=3, linewidth=1.4, color=colors[family], label=label)
    for ax in axes:
        ax.axvline(1, color="0.25", linestyle="--", linewidth=1)
        ax.set_xscale(args.xscale)
        ax.set_xlabel(r"normalized temperature $\tau=\gamma/\gamma_c$")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel(r"mean marginal error $|p_e-\mu_e|$")
    axes[1].set_ylabel(r"mean entropy error $|H(p_e)-H(\mu_e)|$")
    axes[0].text(0.02, 0.97, "(a)", transform=axes[0].transAxes,
                 va="top", fontweight="bold")
    axes[1].text(0.02, 0.97, "(b)", transform=axes[1].transAxes,
                 va="top", fontweight="bold")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=args.legend_columns, loc="upper center",
               bbox_to_anchor=(0.5, args.legend_y), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.82), w_pad=1.5)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edges", required=True, type=Path)
    parser.add_argument("--conditions", required=True, type=Path)
    parser.add_argument("--temperature", required=True, type=Path)
    parser.add_argument("--scatter-output", required=True, type=Path)
    parser.add_argument("--temperature-output", required=True, type=Path)
    parser.add_argument("--families", nargs="+", default=[])
    parser.add_argument("--taus", nargs="+", type=float, default=[])
    parser.add_argument("--scatter-figsize", nargs=2, type=float,
                        default=(7.2, 6.4))
    parser.add_argument("--temperature-figsize", nargs=2, type=float,
                        default=(7.2, 3.6))
    parser.add_argument("--hexbin-gridsize", type=int, default=35)
    parser.add_argument("--cmap", default="viridis")
    parser.add_argument("--xscale", choices=("linear", "log"), default="log")
    parser.add_argument("--legend-columns", type=int, default=5)
    parser.add_argument("--legend-y", type=float, default=0.98)
    parser.add_argument("--tex", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args(argv)

    use_tex = args.tex == "on" or (args.tex == "auto" and shutil.which("latex"))
    plt.rc("text", usetex=bool(use_tex))
    edges = pd.read_csv(args.edges)
    conditions = pd.read_csv(args.conditions)
    temperature = pd.read_csv(args.temperature)
    if args.families:
        edges = edges[edges["graph_family"].isin(args.families)]
        conditions = conditions[conditions["graph_family"].isin(args.families)]
        temperature = temperature[temperature["graph_family"].isin(args.families)]
    if args.taus:
        selected = np.asarray(args.taus, float)
        edges = edges[np.any(np.isclose(edges["tau"].to_numpy()[:, None],
                                        selected[None, :]), axis=1)]
        conditions = conditions[np.any(np.isclose(
            conditions["tau"].to_numpy()[:, None], selected[None, :]), axis=1)]
        temperature = temperature[np.any(np.isclose(
            temperature["tau"].to_numpy()[:, None], selected[None, :]), axis=1)]
    if edges.empty or temperature.empty:
        raise ValueError("no Gibbs-marginal rows remain after filtering")
    scatter_figure(edges, args.scatter_output, args)
    temperature_figure(temperature, conditions, args.temperature_output, args)
    print(f"Saved {args.scatter_output.resolve()}")
    print(f"Saved {args.temperature_output.resolve()}")


if __name__ == "__main__":
    main()
