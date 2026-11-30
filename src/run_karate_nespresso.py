#!/usr/bin/env python3
"""Reproduce the Karate Q2 N-ESPRESSO run and check the TikZ panel of the figure.

The check of panel (b) runs only when the figure exists; generate it with
generate_karate_tikz.py (or pass --figure to check another copy, such as the
paper's).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import re

import networkx as nx
import numpy as np
import scipy
from scipy.special import expit
from scipy.stats import kendalltau

from common import import_hyphenated
from independent_karate_lp2.verify_karate_lp2 import (
    build_graph_data, collapse_numerical_ties,
)


HERE = Path(__file__).resolve().parent
FIGURE = Path(os.environ.get(
    "ESPRESSO_FIGURES_DIR", HERE / "results" / "paper" / "figures")) / "karate_comparison_tikz.tex"
DEFAULT_OUT_DIR = HERE / "results" / "karate_nespresso"
INITIAL_PROBABILITIES = (0.5, 0.05)
ITERATIONS = 2000
RESIDUAL_TOLERANCE = 1e-12
TIE_TOLERANCE = 1e-9
# Values reported in the Karate Q2 section of the paper.
PAPER_METRICS = {
    "distinct_probabilities": 63, "minimum": 0.007,
    "maximum": 0.982, "kendall_tau_b": 0.244,
}
PANEL_EDGE = re.compile(
    r"^\s*\\draw\[color=lg(\d+), line width=([\d.]+)pt, opacity=([\d.]+)\]"
    r" \(b(\d+)\) -- \(b(\d+)\);$", re.MULTILINE,
)


def read_figure_styles(tikz: str) -> dict[tuple[int, int], tuple[int, float, float]]:
    """Read panel (b)'s edge styles, converting TikZ's one-based node IDs."""
    styles = {}
    for color, width, opacity, left, right in PANEL_EDGE.findall(tikz):
        u, v = sorted((int(left) - 1, int(right) - 1))
        if (u, v) in styles:
            raise ValueError(f"Duplicate panel (b) edge {(u, v)}")
        styles[u, v] = (int(color), float(width), float(opacity))
    return styles


COLOR_BINS = 40


def edge_style(probability: float) -> tuple[int, float, float]:
    """Color bin, line width (pt) and opacity of an edge with score `probability`."""
    return (round((COLOR_BINS - 1) * probability), 0.45 + 1.05 * probability,
            0.42 + 0.48 * probability)


def solve_karate_nespresso(data):
    """N-ESPRESSO on Karate from p0 = 0.5 and p0 = 0.05 (gamma = 1.05 gamma_c).

    Returns the probabilities from p0 = 0.5, those from p0 = 0.05, and a dict
    with the parameters and the per-run diagnostics."""
    edges = data.edges
    # Each incidence row has two ones. Its Gram matrix counts wedge partners
    # off the diagonal and gives the Gallai adjacency once the diagonal is zero.
    gallai = data.wedge_matrix.T @ data.wedge_matrix
    np.fill_diagonal(gallai, 0)
    if (len(data.graph), len(edges), len(data.wedges)) != (34, 78, 393):
        raise RuntimeError("Unexpected Karate Club graph topology")
    lambd = 1.0
    alpha = lambd * len(data.wedges) / len(edges)
    minimum_eigenvalue = float(np.linalg.eigvalsh(gallai)[0])
    gamma_c = -lambd * minimum_eigenvalue / 4.0
    gamma = 1.05 * gamma_c

    solver_type = import_hyphenated("karate_nespresso_solver", "n-espresso.py").NESpressoNL
    graph = nx.Graph(edges)  # only topology is passed to the solver
    runs, probabilities = [], []
    for p0 in INITIAL_PROBABILITIES:
        solver = solver_type(graph=graph, alpha=alpha, lambd=lambd,
                             gamma_override=gamma, p0val=p0,
                             max_iter=ITERATIONS, force_iters=True)
        scores, _, history = solver.optimize(verbose=False)
        p = np.array([scores[edge] for edge in edges])
        fixed_point_update = expit((alpha - lambd * (gallai @ p)) / gamma)
        residual = float(np.max(np.abs(p - fixed_point_update)))
        if not residual <= RESIDUAL_TOLERANCE:
            raise RuntimeError(f"Fixed-point residual {residual:.3g} from p0={p0} exceeds tolerance")
        probabilities.append(p)
        runs.append({
            "initial_probability": p0, "iterations": solver.last_iterations,
            "objective": history[-1], "fixed_point_residual": residual,
            "solver_fixed_point_residual": solver.last_fixed_point_residual,
            "solver_gradient_residual": solver.last_gradient_residual,
        })
    primary, second = probabilities
    initialization_difference = float(np.max(np.abs(primary - second)))
    if initialization_difference > RESIDUAL_TOLERANCE:
        raise RuntimeError(f"Initializations disagree by {initialization_difference:.3g}")
    info = {"lambda": lambd, "alpha": alpha, "gallai_smallest_eigenvalue": minimum_eigenvalue,
            "gamma_c": gamma_c, "gamma": gamma, "runs": runs,
            "initialization_max_absolute_difference": initialization_difference}
    return primary, second, info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                        help="directory for edge_scores.csv and summary.json")
    parser.add_argument("--figure", type=Path, default=FIGURE,
                        help="TikZ file whose panel (b) is checked against the run")
    args = parser.parse_args()

    data = build_graph_data()
    edges = data.edges
    graph = nx.Graph(edges)
    primary, second, info = solve_karate_nespresso(data)
    lambd, alpha, gamma_c, gamma = info["lambda"], info["alpha"], info["gamma_c"], info["gamma"]
    minimum_eigenvalue = info["gallai_smallest_eigenvalue"]
    runs = info["runs"]
    initialization_difference = info["initialization_max_absolute_difference"]

    observed = [data.graph[u][v]["weight"] for u, v in edges]
    tied = collapse_numerical_ties(primary, tol=TIE_TOLERANCE)
    metrics = {
        "distinct_probabilities": int(np.unique(tied).size),
        "minimum": float(primary.min()), "maximum": float(primary.max()),
        "kendall_tau_b": float(kendalltau(tied, observed, variant="b").statistic),
    }
    paper_matches = {name: round(metrics[name], 3) == value
                     for name, value in PAPER_METRICS.items()}

    figure_bytes, styles = None, None
    if args.figure.exists():
        figure_bytes = args.figure.read_bytes()
        styles = read_figure_styles(figure_bytes.decode("utf-8"))
        if styles.keys() != set(edges):
            raise ValueError("TikZ panel (b) and the Karate graph have different edge sets")
    rows = []
    for (u, v), weight, p, alternate in zip(edges, observed, primary, second, strict=True):
        probability = float(p)
        row = {"u": u, "v": v, "observed_interaction_count": weight,
               "probability": probability, "probability_from_0_05": float(alternate)}
        if styles is not None:
            color, width, opacity = styles[u, v]
            expected = edge_style(probability)
            # Infer the three linear encodings from the saved figure's style values.
            row.update({
                "tikz_color_bin": color, "expected_color_bin": expected[0],
                "tikz_width_pt": width, "expected_width_pt": round(expected[1], 2),
                "tikz_opacity": opacity, "expected_opacity": round(expected[2], 2),
            })
        rows.append(row)
    figure_matches = None
    if styles is not None:
        figure_matches = {key: sum(row[f"tikz_{key}"] == row[f"expected_{key}"] for row in rows)
                          for key in ("color_bin", "width_pt", "opacity")}
    summary = {
        "graph": {"source": "networkx.karate_club_graph()", "nodes": len(graph),
                  "edges": len(edges), "open_wedges": len(data.wedges)},
        "parameters": {"lambda": lambd, "alpha": alpha,
                       "gallai_smallest_eigenvalue": minimum_eigenvalue,
                       "gamma_c": gamma_c, "gamma": gamma, "force_iters": True},
        "runs": runs,
        "fixed_point_and_initialization_tolerance": RESIDUAL_TOLERANCE,
        "initialization_max_absolute_difference": initialization_difference,
        "probability_tie_tolerance": TIE_TOLERANCE,
        "computed_metrics": metrics,
        "reported_q2_metrics": PAPER_METRICS,
        "q2_matches_at_reported_precision": paper_matches,
        "figure": None if styles is None else {
            "path": str(args.figure), "sha256": hashlib.sha256(figure_bytes).hexdigest(),
            "panel": "b", "matching_edges_by_style": figure_matches, "edges": len(styles)},
        "versions": {"python": platform.python_version(), "networkx": nx.__version__,
                     "numpy": np.__version__, "scipy": scipy.__version__},
    }

    summary_text = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "edge_scores.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.out_dir / "summary.json").write_text(summary_text, encoding="utf-8")
    print(f"Q2 metrics match: {paper_matches}")
    if figure_matches is None:
        print(f"No figure at {args.figure}; skipped the check of TikZ panel (b)")
    else:
        print(f"TikZ panel (b) matching edges out of {len(edges)}: {figure_matches}")
    print(f"Saved results to {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
