#!/usr/bin/env python3
"""Recompute both Karate Q2 panels and generate the paper's TikZ input."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from independent_karate_lp2.verify_karate_lp2 import (
    GraphData, build_graph_data, build_models, chebyshev_center, identify_face, solve,
)
from run_karate_nespresso import COLOR_BINS, FIGURE, edge_style, solve_karate_nespresso


DEFAULT_OUTPUT = FIGURE

# Published layout in zero-based NetworkX node order. Panel (b) uses the
# same coordinates shifted 3.85 cm right.
COORDINATES = (
    (-0.3704, 0.3042), (0.1757, 0.2014), (0.1343, -0.1868), (-0.4991, 0.0712),
    (-1.2249, 0.5446), (-1.0247, 0.8516), (-1.2834, 0.7515), (-0.2270, 0.1449),
    (0.4349, -0.1925), (1.0948, -0.2356), (-0.8819, 0.6700), (-0.2689, 0.8538),
    (-1.1384, 0.1999), (0.0088, -0.0613), (1.6000, -0.6318), (0.7138, -1.0001),
    (-1.6000, 1.1000), (-0.0043, 0.5901), (1.5489, -0.7779), (0.4870, 0.0382),
    (1.3178, -0.8685), (0.3311, 0.5610), (1.5567, -0.4789), (0.3368, -0.8954),
    (-0.6982, -0.8088), (-0.3919, -0.9468), (1.2392, -1.1000), (-0.0491, -0.6883),
    (0.1894, -0.5170), (0.9341, -0.9404), (0.7966, -0.1974), (-0.1434, -0.4640),
    (0.8532, -0.6086), (0.7512, -0.5548),
)

# The ColorBrewer Blues endpoints used in the teaser figure.
BLUES_LOW = (198, 219, 239)
BLUES_HIGH = (8, 48, 107)
FACTION_COLORS = {"Mr. Hi": "karateHi", "Officer": "karateOfficer"}


def draw_panel(data: GraphData, scores: np.ndarray, panel: str, x_shift: float,
               title: str) -> list[str]:
    lines = [
        rf"  \coordinate ({panel}{i}) at ({x + x_shift:.4f},{y:.4f});"
        for i, (x, y) in enumerate(COORDINATES, start=1)
    ]
    lines.append("  % --- edges: Blues(score), width/opacity increase with score ---")
    for (u, v), score in zip(data.edges, scores, strict=True):
        color, width, opacity = edge_style(float(score))
        lines.append(
            rf"  \draw[color=lg{color}, line width={width:.2f}pt, opacity={opacity:.2f}]"
            f" ({panel}{u + 1}) -- ({panel}{v + 1});"
        )
    lines.append("  % --- faction-colored nodes on top ---")
    for node in sorted(data.graph):
        color = FACTION_COLORS[data.graph.nodes[node]["club"]]
        lines.append(rf"  \node[knode,fill={color}] at ({panel}{node + 1}) {{}};")
    lines.append(rf"  \node[paneltitle] at ({x_shift:.4f},-1.58) {{({panel}) {title}}};")
    return lines


def render_tikz(data: GraphData, lp2: np.ndarray, nespresso: np.ndarray) -> str:
    lines = [
        "% Auto-generated TikZ: Karate comparison styled like teaser_tikz.tex",
        r"\definecolor{karateHi}{RGB}{31,119,180}",
        r"\definecolor{karateOfficer}{RGB}{255,127,14}",
    ]
    for index in range(COLOR_BINS):
        midpoint = (index + 0.5) / COLOR_BINS
        rgb = ",".join(
            f"{(lo + midpoint * (hi - lo)) / 255:.4f}"
            for lo, hi in zip(BLUES_LOW, BLUES_HIGH)
        )
        lines.append(rf"\definecolor{{lg{index}}}{{rgb}}{{{rgb}}}")
    lines.extend((
        r"\begin{tikzpicture}[x=1cm,y=1cm,",
        r"  knode/.style={circle,inner sep=0pt,minimum size=3.2pt,draw=black,very thin},",
        r"  paneltitle/.style={font=\scriptsize\bfseries}]",
    ))
    lines.extend(draw_panel(data, lp2, "a", 0.0, "LP2 + Chebyshev"))
    lines.extend(draw_panel(data, nespresso, "b", 3.85, r"\espressoNL"))
    lines.extend((
        r"  \begin{scope}[xshift=1.32cm,yshift=-1.32cm]",
        r"    \node[knode,fill=karateHi] at (0,0) {};",
        r"    \node[anchor=west,font=\tiny] at (0.10,0) {Mr.~Hi};",
        r"    \node[knode,fill=karateOfficer] at (1.05,0) {};",
        r"    \node[anchor=west,font=\tiny] at (1.15,0) {Officer};",
        r"  \end{scope}",
        r"  \begin{scope}[xshift=5.80cm,yshift=-0.68cm]",
        r"    % --- vertical p_e gradient bar (Blues, 0 to 1) ---",
    ))
    bar_height = 1.364
    for index in range(COLOR_BINS):
        bottom = bar_height * index / COLOR_BINS
        top = bar_height * (index + 1) / COLOR_BINS
        lines.append(rf"    \fill[lg{index}] (0,{bottom:.3f}) rectangle (0.16,{top:.3f});")
    lines.extend((
        r"    \draw[black, very thin] (0,0) rectangle (0.16,1.364);",
        r"    \node[anchor=south,font=\scriptsize] at (0.08,1.414) {$p_e$};",
        r"    \node[anchor=west,font=\scriptsize] at (0.21,1.364) {1};",
        r"    \node[anchor=west,font=\scriptsize] at (0.21,0) {0};",
        r"  \end{scope}",
        r"\end{tikzpicture}",
    ))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="TikZ destination (default: results/paper/figures/karate_comparison_tikz.tex)")
    args = parser.parse_args()

    data = build_graph_data()
    nespresso, _, _ = solve_karate_nespresso(data)
    _, model = build_models(data)
    optimum = float(-solve(model, "highs-ds").fun)
    face = identify_face(model, optimum)
    lp2, _, _ = chebyshev_center(model, face, "paper_ambient")
    # Remove solver noise around values that lie on bin boundaries, notably 1/2.
    tikz = render_tikz(data, lp2.round(12), nespresso)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(tikz, encoding="utf-8", newline="\n")
    print(f"Wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
