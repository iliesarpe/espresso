#!/usr/bin/env python3
"""Configurable Gallai-irregularity transition figures from saved results.

Panel (a) shows mean entropy-deficit curves by measured Gallai-irregularity
level. Panel (b) shows entropy deficit at tau=1 against a configurable residual
measure; its default is the spectral-normalized residual-field strength.  An
optional diagnostic figure compares relative, absolute, and spectral-normalized
residual measures using only the saved result tables.  The transition and
boundary plots can be saved independently; the historical combined-panel output
remains available for compatibility.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


PREDICTORS = {
    "gallai_irregularity": r"relative irregularity $I_\Gamma$",
    "std_gallai_degree": r"absolute residual $\mathrm{std}(d_\Gamma)$",
    "residual_field_strength": r"$R_\Gamma$",
}

PREDICTOR_SYMBOLS = {
    "gallai_irregularity": r"I_\Gamma",
    "std_gallai_degree": r"\mathrm{std}(d_\Gamma)",
    "residual_field_strength": r"R_\Gamma",
}


def boolean_column(frame, column):
    return frame[column].astype(str).str.lower().eq("true")


def load_data(args):
    runs = pd.read_csv(args.runs)
    summary = pd.read_csv(args.summary)
    runs["best_found"] = boolean_column(runs, "best_found")
    runs["converged"] = boolean_column(runs, "converged")
    runs = runs[runs["best_found"] & runs["converged"]]
    if args.degrees:
        runs = runs[runs["regular_degree"].isin(args.degrees)]
        summary = summary[summary["regular_degree"].isin(args.degrees)]
    if args.swap_fractions:
        runs = runs[np.isclose(runs["swap_fraction"].to_numpy()[:, None],
                               np.asarray(args.swap_fractions)[None, :]).any(axis=1)]
        summary = summary[np.isclose(summary["swap_fraction"].to_numpy()[:, None],
                                     np.asarray(args.swap_fractions)[None, :]).any(axis=1)]
    if runs.empty or summary.empty:
        raise ValueError("no rows remain after filtering")
    if args.level_by in PREDICTORS:
        summary = summary.copy()
        exact = summary[args.level_by] <= args.regularity_tolerance
        summary["plot_level"] = "exact"
        nonzero = summary.loc[~exact, args.level_by]
        if not nonzero.empty:
            bins = min(args.level_bins, int(nonzero.nunique()))
            quantiles = pd.qcut(nonzero, q=bins, labels=False, duplicates="drop")
            summary.loc[~exact, "plot_level"] = [f"bin_{int(value)}" for value in quantiles]
        level_map = summary.set_index("graph_id")["plot_level"]
        runs = runs[runs["graph_id"].isin(level_map.index)].copy()
        runs["plot_level"] = runs["graph_id"].map(level_map)
    else:
        summary = summary.copy()
        summary["plot_level"] = summary["swap_fraction"].map(lambda value: f"r_{value:g}")
        level_map = summary.set_index("graph_id")["plot_level"]
        runs = runs[runs["graph_id"].isin(level_map.index)].copy()
        runs["plot_level"] = runs["graph_id"].map(level_map)
    return runs, summary


def aggregated_curve(group, metric, band):
    pivot = group.pivot_table(index="tau", columns="graph_id", values=metric)
    center = pivot.mean(axis=1)
    if band == "std":
        lower, upper = center - pivot.std(axis=1), center + pivot.std(axis=1)
    elif band == "quantile":
        lower, upper = pivot.quantile(0.1, axis=1), pivot.quantile(0.9, axis=1)
    else:
        lower = upper = None
    return pivot.index.to_numpy(float), center.to_numpy(float), lower, upper


def style_axis(ax, args, panel_label=None):
    if panel_label:
        ax.text(args.panel_label_x, args.panel_label_y, panel_label,
                transform=ax.transAxes, fontweight="bold", va="top")
    ax.grid(True, linestyle=args.grid_style, alpha=args.grid_alpha)
    if args.hide_top_right_spines:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)


def draw_transition(ax, runs, summary, args, levels, colors):
    """Draw transition rounding on one supplied axis."""
    for level, level_value in levels.items():
        group = runs[runs["plot_level"] == level]
        tau, center, lower, upper = aggregated_curve(group, args.metric, args.band)
        if args.level_by in PREDICTORS:
            label = rf"${PREDICTOR_SYMBOLS[args.level_by]}={level_value:.3f}$"
        else:
            label = rf"$r={level_value:g}$"
        ax.plot(tau, center, color=colors[level], linewidth=args.line_width,
                marker=args.marker if args.marker != "none" else None,
                markersize=args.marker_size, label=label)
        if lower is not None:
            ax.fill_between(tau, lower.to_numpy(float), upper.to_numpy(float),
                            color=colors[level], alpha=args.band_alpha, linewidth=0)
    if args.reference_x is not None:
        ax.axvline(args.reference_x, color=args.reference_color,
                   linestyle=args.reference_style, linewidth=args.reference_width)
    ax.set(xlabel=args.transition_xlabel, ylabel=args.metric_label)
    if args.panel_a_xlim:
        ax.set_xlim(*args.panel_a_xlim)
    if args.panel_a_ylim:
        ax.set_ylim(*args.panel_a_ylim)
    if args.transition_legend:
        legend_options = {
            "frameon": args.legend_frame,
            "fontsize": args.transition_legend_size,
            "ncol": args.transition_legend_columns,
            "loc": args.transition_legend_location,
        }
        if args.transition_legend_anchor:
            legend_options["bbox_to_anchor"] = tuple(args.transition_legend_anchor)
        ax.legend(**legend_options)


def draw_boundary(ax, summary, args, degree_colors):
    """Draw uncertainty loss at tau=1 against the selected residual measure."""
    for degree, group in summary.groupby("regular_degree"):
        ax.scatter(group[args.panel_b_x], group[args.at_one_column],
                   color=degree_colors[degree], s=args.scatter_size,
                   alpha=args.scatter_alpha, label=rf"$k={int(degree)}$")
    if args.panel_b_fit != "none":
        x = summary[args.panel_b_x].to_numpy(float)
        y = summary[args.at_one_column].to_numpy(float)
        degree = 2 if args.panel_b_fit == "quadratic" else 1
        coefficients = np.polyfit(x, y, degree)
        grid = np.linspace(x.min(), x.max(), args.fit_grid_points)
        ax.plot(grid, np.polyval(coefficients, grid), color=args.fit_color,
                linestyle=args.fit_style, linewidth=args.fit_width,
                label=f"{args.panel_b_fit} fit")
    if args.show_level_medians:
        medians = (summary.groupby("plot_level")[[args.panel_b_x,
                                                   args.at_one_column]].median()
                   .sort_values(args.panel_b_x))
        ax.plot(medians[args.panel_b_x], medians[args.at_one_column],
                color=args.median_color, linewidth=args.median_width,
                marker=args.median_marker, markersize=args.median_marker_size,
                label="level median")
    ax.set(xlabel=args.panel_b_xlabel or PREDICTORS[args.panel_b_x],
           ylabel=args.at_one_label)
    if args.panel_b_xlim:
        ax.set_xlim(*args.panel_b_xlim)
    if args.panel_b_ylim:
        ax.set_ylim(*args.panel_b_ylim)
    if args.boundary_legend:
        legend_options = {
            "frameon": args.legend_frame,
            "fontsize": args.boundary_legend_size,
            "ncol": args.boundary_legend_columns,
            "loc": args.boundary_legend_location,
        }
        if args.boundary_legend_anchor:
            legend_options["bbox_to_anchor"] = tuple(args.boundary_legend_anchor)
        ax.legend(**legend_options)


def save_figure(fig, output, args, tight_pad=None):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure_options = {"dpi": args.dpi, "bbox_inches": "tight"}
    if tight_pad is not None:
        figure_options["pad_inches"] = tight_pad
    fig.savefig(output, **figure_options)
    plt.close(fig)
    print(f"Saved {output.resolve()}")


def make_plot(args):
    if not any((args.output, args.transition_output, args.boundary_output,
                args.diagnostic_output)):
        raise ValueError("provide --output and/or a separate figure output")
    runs, summary = load_data(args)
    sns.set_theme(style=args.style)
    plt.rc("text", usetex=(args.tex == "on" or
                           (args.tex == "auto" and shutil.which("latex") is not None)))
    level_column = (args.level_by if args.level_by in PREDICTORS
                    else "swap_fraction")
    levels = summary.groupby("plot_level")[level_column].median().sort_values()
    colors = dict(zip(levels.index, sns.color_palette(args.palette, len(levels))))
    degree_values = sorted(summary["regular_degree"].unique())
    degree_colors = dict(zip(degree_values, sns.color_palette("deep", len(degree_values))))

    if args.output:
        fig, axes = plt.subplots(1, 2, figsize=tuple(args.figsize))
        draw_transition(axes[0], runs, summary, args, levels, colors)
        draw_boundary(axes[1], summary, args, degree_colors)
        style_axis(axes[0], args, "(a)")
        style_axis(axes[1], args, "(b)")
        fig.tight_layout(w_pad=args.panel_spacing)
        save_figure(fig, args.output, args)
    if args.transition_output:
        fig, ax = plt.subplots(figsize=tuple(args.figsize))
        draw_transition(ax, runs, summary, args, levels, colors)
        style_axis(ax, args, args.transition_panel_label)
        fig.tight_layout()
        save_figure(fig, args.transition_output, args, args.separate_pad)
    if args.boundary_output:
        fig, ax = plt.subplots(figsize=tuple(args.figsize))
        draw_boundary(ax, summary, args, degree_colors)
        style_axis(ax, args, args.boundary_panel_label)
        fig.tight_layout()
        save_figure(fig, args.boundary_output, args, args.separate_pad)
    if args.diagnostic_output:
        make_diagnostic(summary, args, degree_colors)


def make_diagnostic(summary, args, degree_colors):
    """Compare relative, absolute, and spectral-normalized residual fields."""
    predictors = list(PREDICTORS)
    fig, axes = plt.subplots(1, 3, figsize=tuple(args.figsize), sharey=True)
    for ax, predictor in zip(axes, predictors):
        for degree, group in summary.groupby("regular_degree"):
            ax.scatter(group[predictor], group[args.at_one_column],
                       color=degree_colors[degree], s=args.scatter_size,
                       alpha=args.scatter_alpha, label=rf"$k={int(degree)}$")
        x = summary[predictor].to_numpy(float)
        y = summary[args.at_one_column].to_numpy(float)
        design = np.column_stack([np.ones(len(x)), x, x ** 2])
        coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
        grid = np.linspace(x.min(), x.max(), 200)
        curve = np.column_stack([np.ones(len(grid)), grid, grid ** 2]) @ coefficients
        ax.plot(grid, curve, color="black", linewidth=1.2, label="quadratic fit")
        ax.set_xlabel(PREDICTORS[predictor])
        ax.grid(True, linestyle="--", alpha=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel(args.at_one_label)
    axes[-1].legend(frameon=False, fontsize=args.legend_size, loc="best")
    fig.tight_layout(w_pad=2.0)
    output = Path(args.diagnostic_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output.resolve()}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=None,
                        help="optional historical combined two-panel output")
    parser.add_argument("--transition-output", type=Path, default=None,
                        help="standalone transition-rounding figure")
    parser.add_argument("--boundary-output", type=Path, default=None,
                        help="standalone residual-versus-boundary figure")
    parser.add_argument("--diagnostic-output", type=Path, default=None)
    parser.add_argument("--degrees", nargs="*", type=int, default=[])
    parser.add_argument("--swap-fractions", nargs="*", type=float, default=[])
    parser.add_argument("--level-by", choices=tuple(PREDICTORS) + ("swap_fraction",),
                        default="residual_field_strength",
                        help="quantity used to bin panel-(a) curves")
    parser.add_argument("--level-bins", "--irregularity-bins", dest="level_bins",
                        type=int, default=5,
                        help="number of nonzero measured-value bins in panel (a)")
    parser.add_argument("--regularity-tolerance", type=float, default=1e-12)
    parser.add_argument("--metric", default="entropy_deficit")
    parser.add_argument("--metric-label", default=r"$D_H(\tau)$")
    parser.add_argument("--transition-xlabel",
                        default=r"$\tau=\gamma/\gamma_c^-$")
    parser.add_argument("--at-one-column", default="entropy_deficit_at_tau_1")
    parser.add_argument("--at-one-label", default=r"$D_H(1)$")
    parser.add_argument("--panel-b-x", choices=tuple(PREDICTORS),
                        default="residual_field_strength")
    parser.add_argument("--panel-b-xlabel", default="")
    parser.add_argument("--panel-b-fit", choices=("none", "linear", "quadratic"),
                        default="quadratic")
    parser.add_argument("--fit-grid-points", type=int, default=300)
    parser.add_argument("--fit-color", default="black")
    parser.add_argument("--fit-style", default="-")
    parser.add_argument("--fit-width", type=float, default=1.4)
    parser.add_argument("--band", choices=("none", "std", "quantile"), default="quantile")
    parser.add_argument("--band-alpha", type=float, default=0.12)
    parser.add_argument("--palette", default="viridis")
    parser.add_argument("--line-width", type=float, default=1.6)
    parser.add_argument("--marker", default="none")
    parser.add_argument("--marker-size", type=float, default=3)
    parser.add_argument("--scatter-size", type=float, default=20)
    parser.add_argument("--scatter-alpha", type=float, default=0.65)
    parser.add_argument("--show-level-medians", action=argparse.BooleanOptionalAction,
                        default=False)
    parser.add_argument("--median-color", default="black")
    parser.add_argument("--median-width", type=float, default=1.2)
    parser.add_argument("--median-marker", default="o")
    parser.add_argument("--median-marker-size", type=float, default=3)
    parser.add_argument("--reference-x", type=float, default=1.0)
    parser.add_argument("--reference-color", default="0.25")
    parser.add_argument("--reference-style", default="--")
    parser.add_argument("--reference-width", type=float, default=1.0)
    parser.add_argument("--panel-a-xlim", nargs=2, type=float)
    parser.add_argument("--panel-a-ylim", nargs=2, type=float, default=[0, 1])
    parser.add_argument("--panel-b-xlim", nargs=2, type=float)
    parser.add_argument("--panel-b-ylim", nargs=2, type=float)
    parser.add_argument("--figsize", nargs=2, type=float, default=[5.2, 3.6],
                        help="global figure size used by every requested output")
    parser.add_argument("--separate-pad", type=float, default=0.1)
    parser.add_argument("--panel-spacing", type=float, default=2.0)
    parser.add_argument("--panel-label-x", type=float, default=-0.15)
    parser.add_argument("--panel-label-y", type=float, default=1.08)
    parser.add_argument("--transition-panel-label", default="")
    parser.add_argument("--boundary-panel-label", default="")
    parser.add_argument("--legend-size", type=float, default=7.5)
    parser.add_argument("--legend-columns", type=int, default=1)
    parser.add_argument("--legend-location", default="best")
    parser.add_argument("--legend-frame", action=argparse.BooleanOptionalAction,
                        default=False)
    parser.add_argument("--transition-legend", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--transition-legend-size", type=float, default=None)
    parser.add_argument("--transition-legend-columns", type=int, default=None)
    parser.add_argument("--transition-legend-location", default=None)
    parser.add_argument("--transition-legend-anchor", nargs=2, type=float)
    parser.add_argument("--boundary-legend", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--boundary-legend-size", type=float, default=None)
    parser.add_argument("--boundary-legend-columns", type=int, default=1)
    parser.add_argument("--boundary-legend-location", default=None)
    parser.add_argument("--boundary-legend-anchor", nargs=2, type=float)
    parser.add_argument("--style", default="whitegrid")
    parser.add_argument("--grid-style", default="--")
    parser.add_argument("--grid-alpha", type=float, default=0.7)
    parser.add_argument("--hide-top-right-spines",
                        action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--tex", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args(argv)
    args.transition_legend_size = (args.legend_size if args.transition_legend_size is None
                                   else args.transition_legend_size)
    args.transition_legend_columns = (
        args.legend_columns if args.transition_legend_columns is None
        else args.transition_legend_columns)
    args.transition_legend_location = (
        args.legend_location if args.transition_legend_location is None
        else args.transition_legend_location)
    args.boundary_legend_size = (args.legend_size if args.boundary_legend_size is None
                                 else args.boundary_legend_size)
    args.boundary_legend_location = (
        args.legend_location if args.boundary_legend_location is None
        else args.boundary_legend_location)
    return args


def main(argv=None):
    make_plot(parse_args(argv))


if __name__ == "__main__":
    main()
