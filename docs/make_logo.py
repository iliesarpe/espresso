"""Draw the ESPRESSO logo: a cup of coffee holding a small graph whose edges are
labeled by N-ESPRESSO.

The graph has 14 nodes placed inside the cup; its edges are the Delaunay
triangulation of the node positions (no two edges cross). N-ESPRESSO runs on it with
the parameters of Figure 1 of the paper (alpha = 0.7, lambda = 3, gamma = 0.5). Edges
with p_e > 1/2 are drawn solid (strong ties), with width growing with p_e; the others
dashed (weak ties). Triangles are shaded by the mean probability of their edges. The
script checks that the labeling p_e > 1/2 has no STC violation (no two strong edges
u-v, v-w with u-w missing).

Writes docs/logo-light.svg and docs/logo-dark.svg (for GitHub's light and dark
themes). Usage (from the repository root):
    python docs/make_logo.py
"""
import sys
from itertools import combinations
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.spatial import Delaunay

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import import_hyphenated  # noqa: E402

NESpressoNL = import_hyphenated("nespresso_logo", "n-espresso.py").NESpressoNL

ALPHA, LAMBDA, GAMMA, P0 = 0.7, 3.0, 0.5, 0.05

# Node positions inside the cup (viewBox 0 0 512 512), hand-placed.
POS = {"a": (149, 215), "b": (235, 215), "c": (363, 215), "d": (302, 239),
       "e": (193, 248), "f": (328, 264), "g": (256, 274), "h": (160, 301),
       "i": (352, 297), "j": (212, 315), "k": (299, 312), "l": (256, 338),
       "m": (208, 358), "n": (304, 358)}

THEMES = {
    "light": {"ink": "#3b1f1a", "crema": "#c58a4c", "foam": "#d9a46c",
              "cup": "#fbf5ea", "disc": "#f3e6d1", "node": "#c58a4c"},
    "dark": {"ink": "#f1e2cb", "crema": "#c58a4c", "foam": "#a8703f",
             "cup": "#3a281f", "disc": "#24170f", "node": "#d39a5c"},
}


def build_graph():
    names = list(POS)
    tri = Delaunay(np.array([POS[n] for n in names], dtype=float))
    graph = nx.Graph()
    for simplex in tri.simplices:
        for i, j in combinations(simplex, 2):
            graph.add_edge(names[i], names[j])
    return graph


def solve(graph):
    opt = NESpressoNL(graph=graph, alpha=ALPHA, lambd=LAMBDA, gamma_override=GAMMA,
                      p0val=P0, err_acc=1e-6, max_iter=5000)
    p_dict, _, _ = opt.optimize(verbose=False)
    p = {frozenset(e): float(v) for e, v in p_dict.items()}
    strong = {e for e, v in p.items() if v > 0.5}
    violations = [(a, v, b) for v in graph for a, b in combinations(sorted(graph[v]), 2)
                  if frozenset((v, a)) in strong and frozenset((v, b)) in strong
                  and not graph.has_edge(a, b)]
    if violations:
        raise RuntimeError(f"labeling p_e > 1/2 violates STC at {violations}")
    return p


def graph_svg(graph, p, c):
    parts = []
    for tri in (t for t in nx.enumerate_all_cliques(graph) if len(t) == 3):
        mean = sum(p[frozenset(e)] for e in combinations(tri, 2)) / 3
        pts = " ".join(f"{POS[n][0]},{POS[n][1]}" for n in tri)
        parts.append(f'<polygon points="{pts}" fill="{c["foam"]}" '
                     f'fill-opacity="{0.08 + 0.55 * mean:.2f}"/>')
    # weak edges first, so that the strong ones are drawn on top
    for e, pe in sorted(p.items(), key=lambda item: item[1]):
        (x1, y1), (x2, y2) = (POS[n] for n in sorted(e))
        if pe > 0.5:
            style = f'stroke="{c["ink"]}" stroke-width="{2.5 + 4.5 * pe:.1f}"'
        else:
            style = f'stroke="{c["crema"]}" stroke-width="3" stroke-dasharray="6 5"'
        parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" {style} '
                     f'stroke-linecap="round"/>')
    for x, y in POS.values():
        parts.append(f'<circle cx="{x}" cy="{y}" r="8" fill="{c["node"]}" '
                     f'stroke="{c["ink"]}" stroke-width="2.5"/>')
    return "\n    ".join(parts)


def steam(x, c):
    return (f'<path d="M {x + 6} 70 C {x - 14} 92, {x - 12} 104, {x} 122 '
            f'C {x + 12} 140, {x + 10} 152, {x - 4} 166" fill="none" stroke="{c["ink"]}" '
            f'stroke-width="7" stroke-linecap="round"/>')


def logo_svg(graph, p, c):
    cup = "M 120 186 H 392 C 392 292 364 346 318 384 H 194 C 148 346 120 292 120 186 Z"
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512">
  <title>ESPRESSO</title>
  <circle cx="256" cy="256" r="246" fill="{c["disc"]}" stroke="{c["ink"]}" stroke-width="7"/>
  {steam(214, c)}
  {steam(256, c)}
  {steam(298, c)}
  <path d="M 388 222 C 432 204, 456 236, 452 262 C 448 294, 414 316, 366 324"
        fill="none" stroke="{c["ink"]}" stroke-width="13" stroke-linecap="round"/>
  <path d="{cup}" fill="{c["cup"]}" stroke="{c["ink"]}" stroke-width="13" stroke-linejoin="round"/>
  <g>
    {graph_svg(graph, p, c)}
  </g>
  <path d="M 100 394 H 412 Q 414 402 404 404 L 334 418 H 178 L 108 404 Q 98 402 100 394 Z"
        fill="{c["ink"]}"/>
</svg>
"""


def main():
    graph = build_graph()
    p = solve(graph)
    strong = sum(v > 0.5 for v in p.values())
    print(f"{graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges, "
          f"{strong} strong (p_e > 1/2), no STC violation")
    for name, colors in THEMES.items():
        out = ROOT / "docs" / f"logo-{name}.svg"
        out.write_text(logo_svg(graph, p, colors))
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
