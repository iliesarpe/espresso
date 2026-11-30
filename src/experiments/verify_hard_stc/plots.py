"""Figures for the exact-hard-STC verification experiment."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from .exact_hard_stc import GraphStructure


COLORS = {0: "#c44e52", 1: "#4c72b0"}


def _example_positions():
    return {"u": (-1.1, 0.8), "v": (0.0, 0.9), "q": (1.2, 1.1),
            "t": (-0.45, -0.05), "w": (0.65, -0.05), "s": (0.2, -1.0)}


def draw_probabilities(ax, graph: nx.Graph, structure: GraphStructure,
                       probabilities: np.ndarray, title: str,
                       positions=None, hard: bool = False):
    positions = positions or nx.spring_layout(graph, seed=130)
    nx.draw_networkx_nodes(graph, positions, ax=ax, node_size=410,
                           node_color="#f3f3f3", edgecolors="#333333")
    nx.draw_networkx_labels(graph, positions, ax=ax, font_size=9)
    edge_colors = [plt.cm.coolwarm_r(float(probabilities[i]))
                   for i in range(structure.m)]
    widths = [1.1 + 3.2 * float(probabilities[i]) for i in range(structure.m)]
    nx.draw_networkx_edges(graph, positions, edgelist=list(structure.edges), ax=ax,
                           edge_color=edge_colors, width=widths)
    if not hard:
        edge_labels = {edge: f"{probabilities[i]:.2f}"
                       for i, edge in enumerate(structure.edges)}
        nx.draw_networkx_edge_labels(graph, positions, edge_labels=edge_labels,
                                    ax=ax, font_size=6, rotate=False)
    ax.set_title(title, fontsize=9)
    ax.set_axis_off()


def figure_a(graph: nx.Graph, structure: GraphStructure, classical_optima: np.ndarray,
             lambda_edges: pd.DataFrame, approached: np.ndarray, path: Path) -> None:
    shown_lambdas = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
    fig, axes = plt.subplots(2, 6, figsize=(17, 7))
    pos = _example_positions()
    for col in range(6):
        axes[0, col].set_axis_off()
    # Preserve the ordering specified for this illustrative figure. Membership
    # still comes from independent enumeration; this controls display only.
    desired = [
        {"tw", "st", "sw", "qv"},
        {"uv", "tu", "tv", "sw"},
        {"uv", "tv", "tw", "sw"},
        {"uv", "tw", "st", "sw"},
    ]
    def tokens(row):
        return {"".join(sorted((str(edge[0]), str(edge[1]))))
                for bit, edge in zip(row, structure.edges) if bit}
    def display_key(row):
        edge_tokens = tokens(row)
        return desired.index(edge_tokens) if edge_tokens in desired else len(desired)
    displayed = sorted(classical_optima, key=display_key)
    for col, labeling in enumerate(displayed):
        marker = " ← approached" if np.array_equal(labeling, approached) else ""
        draw_probabilities(axes[0, col], graph, structure, labeling,
                           f"hard optimum {col + 1}{marker}", pos, hard=True)
        if marker:
            for spine in axes[0, col].spines.values():
                spine.set_visible(True); spine.set_color("#2a9d55"); spine.set_linewidth(3)
    axes[0, 5].text(0.5, 0.5, "Blue = strong\nRed = weak", ha="center", va="center")
    for col, lambd in enumerate(shown_lambdas):
        rows = lambda_edges[np.isclose(lambda_edges["lambda"], lambd)].sort_values("edge_id")
        draw_probabilities(axes[1, col], graph, structure, rows["p"].to_numpy(),
                           rf"ESPRESSO $\lambda={lambd:g}$", pos)
    fig.suptitle("Figure A — exact violation-free hard optima and λ-continuation (α=0.7, γ=0.5)")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def figure_b(temperature: pd.DataFrame, path: Path) -> None:
    ordered = temperature.sort_values("gamma")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    axes[0].plot(ordered["gamma"], ordered["nearest_eh_normalized"], "o-", lw=2)
    axes[0].set_xscale("log")
    axes[0].set_xlabel(r"temperature $\gamma$")
    axes[0].set_ylabel("normalized expected Hamming distance")
    axes[0].grid(alpha=0.25)
    axes[1].plot(ordered["gamma"], ordered["binarization"], "o-", color="#dd8452", lw=2)
    axes[1].set_xscale("log")
    axes[1].set_xlabel(r"temperature $\gamma$")
    axes[1].set_ylabel(r"binarization $B(p)$")
    axes[1].set_ylim(-0.03, 1.03)
    axes[1].grid(alpha=0.25)
    fig.suptitle("Figure B — temperature continuation on the six-node graph")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def probability_trajectories(temperature_edges: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for edge, group in temperature_edges.groupby("edge", sort=True):
        group = group.sort_values("gamma")
        ax.plot(group["gamma"], group["p"], marker="o", ms=3, label=edge)
    ax.set_xscale("log")
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel(r"temperature $\gamma$")
    ax.set_ylabel(r"$p_e$")
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, fontsize=8, frameon=False)
    ax.set_title("Six-node edge probabilities under temperature continuation")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def temperature_graph_sequence(graph: nx.Graph, structure: GraphStructure,
                               temperature_edges: pd.DataFrame, path: Path) -> None:
    gammas = sorted(temperature_edges["gamma"].unique(), reverse=True)
    selected = np.linspace(0, len(gammas) - 1, min(6, len(gammas))).round().astype(int)
    chosen = [gammas[i] for i in selected]
    fig, axes = plt.subplots(1, len(chosen), figsize=(3.1 * len(chosen), 3.0))
    axes = np.atleast_1d(axes)
    pos = _example_positions()
    for ax, gamma in zip(axes, chosen):
        rows = temperature_edges[np.isclose(temperature_edges["gamma"], gamma)].sort_values("edge_id")
        draw_probabilities(ax, graph, structure, rows["p"].to_numpy(),
                           rf"$\gamma={gamma:.3g}$", pos)
    fig.suptitle("ESPRESSO probabilities become more decisive as temperature falls")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def figure_c(edge_table: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), sharex=True, sharey=True)
    panels = [(edge_table[edge_table["num_hard_optima"] == 1], "unique hard optimum"),
              (edge_table[edge_table["num_hard_optima"] > 1], "multiple hard optima")]
    for ax, (data, title) in zip(axes, panels):
        ax.scatter(data["hard_marginal"], data["p"], s=13, alpha=0.28,
                   color="#4c72b0", linewidths=0)
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_title(f"{title}\n{len(data):,} graph-edge pairs")
        ax.set_xlabel(r"hard-optimum marginal $r_e$")
        ax.grid(alpha=0.18)
    axes[0].set_ylabel(r"ESPRESSO probability $p_e$")
    fig.suptitle("Figure C — ESPRESSO versus uniform marginal over exact hard optima")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def figure_d(baselines: pd.DataFrame, path: Path) -> None:
    methods = ["ESPRESSO", "constant 0.5", "random U(0,1)", "triangle heuristic"]
    arrays = [baselines.loc[baselines["method"] == method, "distance"].dropna().to_numpy()
              for method in methods]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    box = axes[0].boxplot(arrays, tick_labels=methods, showmeans=True, patch_artist=True)
    for patch, color in zip(box["boxes"], ["#4c72b0", "#999999", "#dd8452", "#55a868"]):
        patch.set_facecolor(color); patch.set_alpha(0.65)
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].set_ylabel("normalized distance to nearest hard optimum")
    axes[0].grid(axis="y", alpha=0.22)
    for values, method in zip(arrays, methods):
        x = np.sort(values)
        axes[1].step(x, np.arange(1, len(x) + 1) / len(x), where="post", label=method)
    axes[1].set_xlabel("normalized distance to nearest hard optimum")
    axes[1].set_ylabel("empirical CDF")
    axes[1].grid(alpha=0.22)
    axes[1].legend(fontsize=8, frameon=False)
    fig.suptitle("Figure D — ESPRESSO and null/structural baselines")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
