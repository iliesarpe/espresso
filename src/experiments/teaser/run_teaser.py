"""Reproduce the teaser figure's (Figure 1) N-ESPRESSO runs.

Builds the letter-labeled toy graph from graph_teaser.txt, runs N-ESPRESSO
in-process (NESpressoNL with graph=nx.Graph, not the CSR/CLI path -- this
avoids the int<->letter round-trip and, since load_graph_csr needs integer
node ids anyway, is the simpler of the two equivalent invocation paths; both
run the identical exact Chiba-Nishizeki triangle listing and mirror-descent
loop) for lambda in {0.1, 1, 3} at alpha=0.7, gamma_override=0.5 (the paper's
fixed teaser settings), checks the hard-STC brute-force optimum, and writes
everything to results/teaser/results.json.

Usage (from src/):
    python experiments/teaser/run_teaser.py
"""
import json
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np

HERE = Path(__file__).resolve().parent
SRC_DIR = HERE.parents[1]
sys.path.insert(0, str(SRC_DIR))

from common import import_hyphenated, env_provenance  # noqa: E402
from hard_stc_check import brute_force_hard_stc_optima  # noqa: E402

NESpressoNL = import_hyphenated("nespresso_teaser_module", "n-espresso.py").NESpressoNL

ALPHA = 0.7
GAMMA = 0.5
LAMBDAS = [0.1, 1, 3]
P0 = 0.05
THRESHOLD = 0.5


class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def load_letter_graph(node_labels_path: Path, graph_path: Path) -> nx.Graph:
    with open(node_labels_path) as f:
        int_to_label = json.load(f)["int_to_label"]

    G = nx.Graph()
    with open(graph_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            u, v, _w = line.split()
            G.add_edge(int_to_label[u], int_to_label[v])
    return G


def main():
    graph_path = HERE / "graph_teaser.txt"
    labels_path = HERE / "node_labels.json"
    out_path = SRC_DIR / "results" / "teaser" / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    G = load_letter_graph(labels_path, graph_path)
    edges = [tuple(sorted(e)) for e in G.edges()]
    print(f"Loaded teaser graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    runs = []
    p_final_by_lambda = {}
    for lambd in LAMBDAS:
        t0 = time.time()
        opt = NESpressoNL(graph=G, alpha=ALPHA, lambd=lambd, gamma_override=GAMMA,
                           p0val=P0, err_acc=1e-6, max_iter=5000)
        p_dict, p_arr, history = opt.optimize(verbose=False)
        runtime = time.time() - t0

        p_final = {f"{u},{v}": float(p) for (u, v), p in p_dict.items()}
        p_final_by_lambda[lambd] = p_final

        runs.append({
            "lambda": lambd,
            "alpha": ALPHA,
            "parameters": {
                "gamma": opt.gamma,
                "gamma_override": True,
                "p0": P0,
                "delta": opt.delta,
                "max_iter": opt.max_iter,
                "err_acc": opt.err_acc,
                "W_max": opt.W_max,
            },
            "metrics": {
                "iterations": len(history),
                "final_objective": history[-1] if history else None,
                "runtime_seconds": runtime,
            },
            "p_final": p_final,
        })
        print(f"  lambda={lambd}: gamma={opt.gamma}, {len(history)} iters, "
              f"p_final={ {k: round(v, 3) for k, v in p_final.items()} }")

    optima = brute_force_hard_stc_optima(edges)
    optimal_size = len(optima[0]) if optima else 0

    p_final_l3 = p_final_by_lambda[3]
    thresholded = frozenset(
        tuple(sorted(k.split(","))) for k, p in p_final_l3.items() if p > THRESHOLD
    )
    matching_idx = None
    for i, opt in enumerate(optima, start=1):
        if opt == thresholded:
            matching_idx = i
            break

    chosen_idx = matching_idx if matching_idx is not None else 1

    hard_stc_result = {
        "feasibility_definition": "no open wedge: for strong edges (u,v),(v,w), "
                                   "edge (u,w) must EXIST in the graph (weak is fine, "
                                   "only a missing edge is a violation) "
                                   "(stc_baselines.py: vertex_cover_stc)",
        "objective": "max |strong edges| (unweighted)",
        "n_edges_total": len(edges),
        "optimal_size": optimal_size,
        "n_optima": len(optima),
        "optima": [sorted(list(o)) for o in optima],
        "chosen_optimum_index": chosen_idx,
        "lambda3_threshold_check": {
            "threshold": THRESHOLD,
            "thresholded_edges": sorted(list(thresholded)),
            "matches_a_brute_force_optimum": matching_idx is not None,
            "matching_optimum_index": matching_idx,
        },
    }

    print(f"\nHard-STC brute force: {len(optima)} optimal labeling(s) of size {optimal_size}")
    print(f"lambda=3 @ p_e>{THRESHOLD} thresholded: {sorted(list(thresholded))}")
    print(f"Matches a brute-force optimum: {matching_idx is not None} "
          f"(index {matching_idx})")

    out = {
        "provenance": {
            **env_provenance(),
            "node_label_map": {str(k): v for k, v in
                                json.load(open(labels_path))["int_to_label"].items()},
            "dataset_file": "graph_teaser.txt",
        },
        "runs": runs,
        "hard_stc_brute_force": hard_stc_result,
    }

    with open(out_path, "w") as f:
        json.dump(out, f, indent=4, cls=NpEncoder)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
