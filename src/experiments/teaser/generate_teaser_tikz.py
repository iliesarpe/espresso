"""Turn results.json into the teaser figure's TikZ snippet.

Reads results/teaser/results.json (written by run_teaser.py) and emits
results/paper/figures/teaser_tikz.tex: four tikzpicture panels (lambda=0.1, 1, 3, and
the hard-STC optimum) on the SAME hand-placed layout, flanked by two side
legends, ready to \\input into the manuscript's Figure 1. This file
contains ONLY the tikzpicture panels -- the figure*/caption/label wrapper
stays owned by the manuscript, so editing caption prose never requires
rerunning this script.

Do not hand-edit the generated teaser_tikz.tex; edit this script and rerun it.

Color scheme (colorblind-safe by construction -- encodes purely via
lightness, not hue discrimination):
  - The 3 lambda panels use ColorBrewer's sequential "Blues" endpoints
    (#c6dbef at p_e=0 -> #08306b at p_e=1), linearly interpolated in RGB,
    with edge width and opacity also scaling with p_e, and each edge labeled
    with its p_e value.
  - The hard-STC panel drops continuous shading for an explicit binary style:
    strong edges solid dark navy (#08306b), weak edges dashed grey (#999999).
  - Two narrow side-legend columns flank the row of panels (instead of a
    separate legend row, to save vertical space): a vertical p_e gradient bar
    on the left (reproduces the old matplotlib colorbar) and a strong/weak
    key for the hard-STC panel's binary style on the right.

Usage (from src/):
    python experiments/teaser/generate_teaser_tikz.py
"""
import json
import math
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS_PATH = HERE.parents[1] / "results" / "teaser" / "results.json"
# Defaults to results/paper/figures/; set ESPRESSO_FIGURES_DIR to write elsewhere.
OUT_DIR = Path(os.environ.get(
    "ESPRESSO_FIGURES_DIR", HERE.parents[1] / "results" / "paper" / "figures"))
OUT_PATH = OUT_DIR / "teaser_tikz.tex"

# Hand-placed layout (deterministic, no RNG): q is a pendant off v; v-t and
# w-t are the shared hub edges of the two triangles at v and w respectively;
# s continues the chain off the w-t-s triangle. SHRINK compacts the whole
# layout to save vertical space in the two-column paper.
SHRINK = 0.62
_RAW_COORDS = {
    "q": (-1.6, 0.3),
    "v": (0.0, 0.0),
    "u": (0.8, 1.3),
    "t": (2.2, 0.0),
    "w": (0.8, -1.3),
    "s": (3.6, -1.3),
}
COORDS = {n: (x * SHRINK, y * SHRINK) for n, (x, y) in _RAW_COORDS.items()}

BLUES_LO = "c6dbef"
BLUES_HI = "08306b"
STRONG_COLOR = "08306b"
WEAK_COLOR = "999999"

# WIDTH_LO/OPACITY_LO are floors, not the true p_e=0 values: at lambda=3 several
# edges sit at p_e=0, and a 0.4pt line at 15% opacity is effectively invisible in
# print, which reads as a missing edge rather than a weak one.
WIDTH_LO, WIDTH_HI = 0.8, 2.4
OPACITY_LO, OPACITY_HI = 0.35, 0.95

NODE_SIZE = "10pt"
FONT_NODE = r"\footnotesize"      # node letters + panel captions (bumped up)
FONT_EDGE = r"\scriptsize"        # per-edge p_e value labels
EDGE_LABEL_OFFSET = 0.20 * SHRINK  # perpendicular offset from edge midpoint

PANEL_WIDTH = "0.205\\linewidth"
LEGEND_WIDTH = "0.075\\linewidth"


def hex_to_rgb01(hexcode):
    hexcode = hexcode.lstrip("#")
    return tuple(int(hexcode[i:i + 2], 16) / 255 for i in (0, 2, 4))


def blues_color(p):
    lo, hi = hex_to_rgb01(BLUES_LO), hex_to_rgb01(BLUES_HI)
    return tuple(lo[i] + p * (hi[i] - lo[i]) for i in range(3))


def edge_key(u, v):
    return tuple(sorted((u, v)))


def _label_pos(u, v):
    """Point offset perpendicular to (u,v)'s midpoint, to keep the p_e text
    label clear of the edge itself."""
    (x1, y1), (x2, y2) = COORDS[u], COORDS[v]
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy) or 1.0
    px, py = -dy / length, dx / length
    return mx + EDGE_LABEL_OFFSET * px, my + EDGE_LABEL_OFFSET * py


def continuous_panel(p_final, panel_idx, label):
    """One tikzpicture, edges colored/widthed/opacity-scaled by p_e (Blues),
    each edge labeled with its p_e value."""
    lines = [r"\begin{tikzpicture}"]
    lines.append("  % --- coordinates ---")
    for node, (x, y) in COORDS.items():
        lines.append(f"  \\coordinate ({node}) at ({x:.3f}, {y:.3f});")

    lines.append("  % --- edge colors: Blues(p_e), vmin=0, vmax=1 ---")
    edges = sorted(p_final.keys(), key=lambda k: edge_key(*k.split(",")))
    color_names = {}
    for e in edges:
        u, v = e.split(",")
        cname = f"p{panel_idx}e{u}{v}"
        color_names[e] = cname
        r, g, b = blues_color(p_final[e])
        lines.append(f"  \\definecolor{{{cname}}}{{rgb}}{{{r:.4f},{g:.4f},{b:.4f}}}")

    lines.append("  % --- edges (drawn before nodes so node circles sit on top) ---")
    for e in edges:
        u, v = e.split(",")
        p = p_final[e]
        width = WIDTH_LO + p * (WIDTH_HI - WIDTH_LO)
        opacity = OPACITY_LO + p * (OPACITY_HI - OPACITY_LO)
        lines.append(
            f"  \\draw[color={color_names[e]}, line width={width:.2f}pt, "
            f"opacity={opacity:.2f}] ({u}) -- ({v});"
        )

    lines.append("  % --- p_e value labels ---")
    for e in edges:
        u, v = e.split(",")
        lx, ly = _label_pos(u, v)
        lines.append(
            f"  \\node[fill=white, fill opacity=0.75, text opacity=1, "
            f"inner sep=0.5pt, font={FONT_EDGE}] at ({lx:.3f},{ly:.3f}) "
            f"{{{p_final[e]:.2f}}};"
        )

    lines.append(_node_block())
    lines.append(f"  \\node[font={FONT_NODE}] at ({0.85*SHRINK:.2f},{-1.85*SHRINK:.2f}) {{{label}}};")
    lines.append(r"\end{tikzpicture}")
    return "\n".join(lines)


def hard_stc_panel(all_edges, strong_edges, panel_idx, label):
    """One tikzpicture, binary style: strong = solid dark navy, weak = dashed grey."""
    lines = [r"\begin{tikzpicture}"]
    lines.append("  % --- coordinates ---")
    for node, (x, y) in COORDS.items():
        lines.append(f"  \\coordinate ({node}) at ({x:.3f}, {y:.3f});")

    lines.append(f"  \\definecolor{{p{panel_idx}strong}}{{HTML}}{{{STRONG_COLOR.upper()}}}")
    lines.append(f"  \\definecolor{{p{panel_idx}weak}}{{HTML}}{{{WEAK_COLOR.upper()}}}")

    lines.append("  % --- edges: strong = solid dark navy, weak = dashed grey ---")
    for u, v in all_edges:
        if edge_key(u, v) in strong_edges:
            lines.append(
                f"  \\draw[color=p{panel_idx}strong, line width={WIDTH_HI:.2f}pt, "
                f"opacity={OPACITY_HI:.2f}] ({u}) -- ({v});"
            )
        else:
            lines.append(
                f"  \\draw[color=p{panel_idx}weak, line width={WIDTH_LO:.2f}pt, "
                f"opacity=1.00, dash pattern=on 3pt off 2pt] ({u}) -- ({v});"
            )

    lines.append(_node_block())
    lines.append(f"  \\node[font={FONT_NODE}] at ({0.85*SHRINK:.2f},{-1.85*SHRINK:.2f}) {{{label}}};")
    lines.append(r"\end{tikzpicture}")
    return "\n".join(lines)


def _node_block():
    return (
        "  % --- nodes on top, labeled with original letters ---\n"
        "  \\foreach \\n/\\lbl in {q/q, v/v, u/u, t/t, w/w, s/s}\n"
        f"    \\node[circle, draw=black, very thin, fill=white, minimum size={NODE_SIZE},\n"
        f"          inner sep=0pt, font={FONT_NODE}] at (\\n) {{$\\lbl$}};"
    )


def pe_legend_side():
    """Vertical p_e gradient bar (Blues, 0 to 1), reproducing the old
    matplotlib colorbar as a narrow column to the left of the panel row
    instead of a separate row below it."""
    n_steps = 40
    bar_h, bar_w = 2.2 * SHRINK, 0.16
    lines = [r"\begin{tikzpicture}"]
    lines.append("  % --- vertical p_e gradient bar (Blues, 0 to 1) ---")
    for i in range(n_steps):
        p_lo, p_hi = i / n_steps, (i + 1) / n_steps
        r, g, b = blues_color((p_lo + p_hi) / 2)
        lines.append(f"  \\definecolor{{lg{i}}}{{rgb}}{{{r:.4f},{g:.4f},{b:.4f}}}")
        y0, y1 = p_lo * bar_h, p_hi * bar_h
        lines.append(f"  \\fill[lg{i}] (0,{y0:.3f}) rectangle ({bar_w},{y1:.3f});")
    lines.append(f"  \\draw[black, very thin] (0,0) rectangle ({bar_w},{bar_h});")
    lines.append(f"  \\node[anchor=south, font={FONT_EDGE}] at ({bar_w/2},{bar_h+0.05:.3f}) {{$p_e$}};")
    lines.append(f"  \\node[anchor=west, font={FONT_EDGE}] at ({bar_w+0.05},{bar_h:.3f}) {{1}};")
    lines.append(f"  \\node[anchor=west, font={FONT_EDGE}] at ({bar_w+0.05},0) {{0}};")
    lines.append(r"\end{tikzpicture}")
    return "\n".join(lines)


def strong_weak_legend_side():
    """Strong/weak binary key for the hard-STC panel, as a narrow column to
    the right of the panel row."""
    lines = [r"\begin{tikzpicture}"]
    lines.append(f"  \\definecolor{{legstrong}}{{HTML}}{{{STRONG_COLOR.upper()}}}")
    lines.append(f"  \\definecolor{{legweak}}{{HTML}}{{{WEAK_COLOR.upper()}}}")
    swatch = 0.35
    y_strong, y_weak = 0.35 * SHRINK, -0.35 * SHRINK
    lines.append(f"  \\draw[color=legstrong, line width={WIDTH_HI:.2f}pt, opacity={OPACITY_HI:.2f}] "
                 f"(0,{y_strong:.3f}) -- ({swatch},{y_strong:.3f});")
    lines.append(f"  \\node[anchor=north, font={FONT_EDGE}] at ({swatch/2},{y_strong-0.08:.3f}) {{strong}};")
    lines.append(f"  \\draw[color=legweak, line width={WIDTH_LO:.2f}pt, opacity=1.00, "
                 f"dash pattern=on 3pt off 2pt] (0,{y_weak:.3f}) -- ({swatch},{y_weak:.3f});")
    lines.append(f"  \\node[anchor=north, font={FONT_EDGE}] at ({swatch/2},{y_weak-0.08:.3f}) {{weak}};")
    lines.append(r"\end{tikzpicture}")
    return "\n".join(lines)


def main():
    with open(RESULTS_PATH) as f:
        results = json.load(f)

    all_edges = sorted(edge_key(*k.split(",")) for k in results["runs"][0]["p_final"])

    panels = []
    for run in results["runs"]:
        lam = run["lambda"]
        panels.append(continuous_panel(run["p_final"], panel_idx=len(panels),
                                        label=f"\\espresso, $\\lambda={lam}$"))

    hs = results["hard_stc_brute_force"]
    chosen = hs["optima"][hs["chosen_optimum_index"] - 1]
    strong_edges = {edge_key(u, v) for u, v in chosen}
    panels.append(hard_stc_panel(all_edges, strong_edges, panel_idx=len(panels),
                                  label="hard-STC optimum"))

    # One row: [p_e legend] [lambda=0.1] [lambda=1] [lambda=3] [hard-STC] [strong/weak legend].
    # Side legends (instead of a separate row below) save vertical space.
    columns = [(pe_legend_side(), LEGEND_WIDTH)]
    columns += [(p, PANEL_WIDTH) for p in panels]
    columns.append((strong_weak_legend_side(), LEGEND_WIDTH))

    pieces = []
    for content, width in columns:
        pieces.append(f"\\begin{{minipage}}{{{width}}}\\centering\n{content}\n\\end{{minipage}}")
    body = "\\hfill\n".join(pieces)

    out = (
        "% teaser_tikz.tex -- AUTO-GENERATED by\n"
        "% experiments/teaser/generate_teaser_tikz.py -- do not hand-edit\n"
        "% Regenerate (from src/): python experiments/teaser/run_teaser.py &&\n"
        "%   python experiments/teaser/generate_teaser_tikz.py\n"
        f"{body}\n"
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        f.write(out)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
