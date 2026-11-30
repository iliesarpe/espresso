#!/usr/bin/env python3
"""
Binary STC baselines for comparison with ESPRESSO probabilities.

Methods
-------
greedy
    Sort edges by decreasing weight, greedily label strong if adding it creates
    no open wedge with two strong edges. Weights act as priority: high-weight
    edges get first pick. Produces a valid STC labeling by construction.

bucketing
    Louvain community detection with dataset weights as edge weights for
    modularity optimisation. Strong = within-community edges, weak = cross-
    community edges. Communities are not necessarily cliques, so this may
    contain STC violations; it captures a community-cohesion notion of tie
    strength rather than strict STC.

vertex_cover
    Enumerate all open wedges. Each open wedge (u-v-w, no edge u-w) is a
    conflict: edges (u,v) and (v,w) cannot both be strong. Resolve every
    conflict by labeling the lower-weight edge weak (weight-priority greedy
    on the wedge-conflict graph). Produces a valid STC labeling.
    Relation to theory: weak edges form a vertex cover of the conflict graph;
    the weight-priority rule biases the cover toward low-weight edges, which
    is equivalent to a weighted matching 2-approximation heuristic.

Output format
-------------
    u v label   (label ∈ {0=weak, 1=strong}), one edge per line

Usage
-----
    python stc_baselines.py --dataset college_msg --method greedy       out.txt
    python stc_baselines.py --dataset college_msg --method bucketing    out.txt
    python stc_baselines.py --dataset college_msg --method vertex_cover out.txt
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np

from common import DATASETS, ensure_dataset


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def load_graph_and_weights(args) -> tuple[nx.Graph, dict]:
    """Load undirected graph + per-undirected-edge weights.

    Directed weights from the dataset are averaged over both directions so that
    w(u,v) == w(v,u), consistent with how espresso.py builds its graph.
    If no weight column is present (KONECT format), all weights default to 1.0.
    """
    path = ensure_dataset(args.dataset) if args.dataset else Path(args.input)

    directed_w = {}
    raw_edges = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("%"):
                continue
            parts = line.split()
            u, v = int(parts[0]), int(parts[1])
            w = float(parts[2]) if len(parts) >= 3 else 1.0
            directed_w[(u, v)] = w
            raw_edges.append((u, v))

    G = nx.Graph()
    G.add_edges_from(raw_edges)
    G.remove_edges_from(nx.selfloop_edges(G))

    acc = defaultdict(list)
    for (u, v), w in directed_w.items():
        acc[tuple(sorted((u, v)))].append(w)
    weights = {e: float(np.mean(ws)) for e, ws in acc.items()}

    return G, weights


def save_labels(path: str, labels: dict) -> None:
    """Write u v label (0/1), one edge per line."""
    with open(path, "w") as f:
        for (u, v), label in sorted(labels.items()):
            f.write(f"{u} {v} {label}\n")
    n_strong = sum(labels.values())
    n_total  = len(labels)
    print(f"  strong: {n_strong:,} / {n_total:,}  ({100 * n_strong / n_total:.1f} %)")
    print(f"  saved  → {Path(path).name}")


def load_score_override(path: str) -> dict:
    """Load generic ``edge_scores`` or legacy ESPRESSO ``p_final`` JSON."""
    with open(path) as f:
        raw = json.load(f)
    entry = raw[0] if isinstance(raw, list) else raw
    payload = entry.get("edge_scores")
    if payload is None:
        payload = entry.get("p_final")
    if not payload:
        raise ValueError(f"{path} has neither edge_scores nor p_final")
    scores = {}
    for key, val in payload.items():
        a, b = key.split(",")
        scores[tuple(sorted((int(a), int(b))))] = float(val)
    return scores


def jitter_tied_weights(weights: dict, seed: int,
                        amplitude: float = 1e-9) -> dict:
    """Reproducibly break ties without reversing any distinct score levels."""
    values = np.asarray(sorted(set(weights.values())), dtype=np.float64)
    if values.size > 1:
        min_gap = float(np.min(np.diff(values)))
        if 2.0 * amplitude >= min_gap:
            raise ValueError(
                f"tie jitter {amplitude} can reverse score levels separated by {min_gap}")
    rng = np.random.default_rng(seed)
    return {
        edge: float(weights[edge] + amplitude * (rng.random() - 0.5))
        for edge in sorted(weights)
    }


# ---------------------------------------------------------------------------
# Method 1 — Greedy (weight-priority)
# ---------------------------------------------------------------------------

def greedy_stc(G: nx.Graph, weights: dict) -> dict:
    """
    Process edges in decreasing weight order; label strong if STC-safe.

    Edge (u,v) is STC-safe iff:
      • every already-strong neighbour of u is also a neighbour of v, and
      • every already-strong neighbour of v is also a neighbour of u.
    This ensures no open wedge ever has both edges labeled strong.
    """
    edges_sorted = sorted(
        [tuple(sorted(e)) for e in G.edges()],
        key=lambda e: -weights.get(e, 0.5),
    )
    strong_nbrs: dict[int, set] = defaultdict(set)
    labels = {}

    for u, v in edges_sorted:
        safe = all(G.has_edge(v, w) for w in strong_nbrs[u]) and \
               all(G.has_edge(u, w) for w in strong_nbrs[v])
        if safe:
            labels[(u, v)] = 1
            strong_nbrs[u].add(v)
            strong_nbrs[v].add(u)
        else:
            labels[(u, v)] = 0

    return labels


# ---------------------------------------------------------------------------
# Method 2 — Bucketing (Louvain community detection)
# ---------------------------------------------------------------------------

def bucketing_stc(G: nx.Graph, weights: dict) -> dict:
    """
    Louvain communities with dataset weights driving modularity optimisation.
    Strong = within-community edges; weak = cross-community edges.

    This is a community-cohesion definition of tie strength, not strict STC:
    communities found by Louvain are not necessarily cliques, so the labeling
    may contain STC violations.  It serves as a structural-clustering baseline.
    """
    for u, v in G.edges():
        G[u][v]["weight"] = weights.get(tuple(sorted((u, v))), 1.0)

    communities = nx.community.louvain_communities(G, weight="weight", seed=42)
    print(f"  communities detected: {len(communities)}")

    node_comm = {node: i for i, comm in enumerate(communities) for node in comm}

    labels = {}
    for u, v in G.edges():
        e = tuple(sorted((u, v)))
        labels[e] = int(node_comm[u] == node_comm[v])

    return labels


# ---------------------------------------------------------------------------
# Method 3 — Vertex-cover approximation (weight-priority conflict resolution)
# ---------------------------------------------------------------------------

def open_wedge_conflicts(G: nx.Graph) -> list:
    """Enumerate the conflict pairs consumed by ``vertex_cover_stc`` once."""
    conflicts = []
    for v in G.nodes():
        nbrs = list(G.neighbors(v))
        for i in range(len(nbrs)):
            for j in range(i + 1, len(nbrs)):
                u, w = nbrs[i], nbrs[j]
                if not G.has_edge(u, w):
                    conflicts.append((tuple(sorted((u, v))),
                                      tuple(sorted((v, w)))))
    return conflicts


def vertex_cover_stc(G: nx.Graph, weights: dict, conflicts=None,
                     verbose: bool = True) -> dict:
    """
    Weight-priority greedy over the wedge-conflict graph.

    Every open wedge (u-v-w, no edge u-w) is a conflict between edges (u,v)
    and (v,w): at most one can be strong.  For each unresolved conflict the
    lower-weight edge is labeled weak, keeping the higher-weight edge strong.

    Validity: every conflict is resolved in a single pass (labeling an edge
    weak can only resolve conflicts, never create new ones), so the result is
    a valid STC labeling.

    Theory: the weak edges form a vertex cover of the wedge-conflict graph.
    The weight-priority rule is a greedy heuristic that approximates the
    minimum *weight* vertex cover — equivalent in structure to a weighted
    matching 2-approximation, biased toward sacrificing low-weight edges.

    Processing order: conflicts sorted by max(w[e1], w[e2]) descending so that
    high-stakes conflicts (involving at least one high-weight edge) are handled
    first, minimising the chance of a high-weight edge being collaterally labeled
    weak by a later step.
    """
    # --- enumerate open-wedge conflicts ---
    if conflicts is None:
        conflicts = open_wedge_conflicts(G)

    if verbose:
        print(f"  open wedges (conflicts): {len(conflicts):,}")

    # sort: high-stakes first (max weight DESC)
    conflicts.sort(key=lambda c: -max(weights.get(c[0], 0.5), weights.get(c[1], 0.5)))

    # --- greedy conflict resolution ---
    weak: set = set()
    for e1, e2 in conflicts:
        if e1 in weak or e2 in weak:
            continue  # already resolved by a previous step
        # label the lower-weight edge weak
        if weights.get(e1, 0.5) <= weights.get(e2, 0.5):
            weak.add(e1)
        else:
            weak.add(e2)

    labels = {tuple(sorted(e)): (0 if tuple(sorted(e)) in weak else 1)
              for e in G.edges()}
    return labels


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

METHODS = {
    "greedy":       greedy_stc,
    "bucketing":    bucketing_stc,
    "vertex_cover": vertex_cover_stc,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute binary STC baseline labelings.")

    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--dataset", choices=list(DATASETS), metavar="NAME",
                     help="Built-in dataset: " + ", ".join(DATASETS))
    src.add_argument("--input", metavar="FILE",
                     help="Custom weighted edge list (u v w) or KONECT file (u v)")

    parser.add_argument("--method", choices=list(METHODS), required=True,
                        help="STC labeling method")
    parser.add_argument("output", metavar="OUTPUT_FILE",
                        help="Output file (u v label)")
    parser.add_argument("--metrics_json", metavar="FILE", default=None,
                        help="If set, also write summary stats (n_edges, "
                             "n_strong, prevalence, runtime_s) as JSON here "
                             "-- lets a subprocess caller avoid stdout-scraping")
    parser.add_argument("--weights_json", metavar="FILE", default=None,
                        help="Override dataset weights with generic edge_scores "
                             "or legacy ESPRESSO p_final JSON")
    parser.add_argument("--tie-seeds", nargs="+", type=int, default=None,
                        help="Repeat with infinitesimal seeded tie-breaking; "
                             "metrics_json records every replicate")
    parser.add_argument("--tie-jitter", type=float, default=1e-9)

    args = parser.parse_args()

    G, weights = load_graph_and_weights(args)
    if args.weights_json:
        override = load_score_override(args.weights_json)
        missing = set(weights) - set(override)
        if missing:
            raise SystemExit(f"--weights_json misses {len(missing)} graph edges")
        weights = {e: override[e] for e in weights}
    print(f"Graph   : {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")
    print(f"Method  : {args.method}")

    t0 = time.time()
    conflicts = (open_wedge_conflicts(G)
                 if args.tie_seeds and args.method == "vertex_cover" else None)
    precompute_s = time.time() - t0
    seeds = args.tie_seeds or [None]
    replicates = []
    labels = None
    run_start = time.time()
    for seed in seeds:
        run_weights = (weights if seed is None else
                       jitter_tied_weights(weights, seed, args.tie_jitter))
        if args.method == "vertex_cover":
            current = vertex_cover_stc(G, run_weights, conflicts=conflicts)
        else:
            current = METHODS[args.method](G, run_weights)
        if labels is None:
            labels = current
        n_strong = sum(current.values())
        replicates.append({
            "tie_seed": seed,
            "n_strong": n_strong,
            "prevalence": n_strong / len(current) if current else None,
        })
    runtime_s = precompute_s + (time.time() - run_start)
    save_labels(args.output, labels)

    if args.metrics_json:
        n_total = len(labels)
        n_strong = sum(labels.values())
        metrics = {
            "dataset": args.dataset, "method": args.method,
            "n_nodes": G.number_of_nodes(), "n_edges": n_total,
            "n_strong": n_strong,
            "prevalence": (n_strong / n_total) if n_total else None,
            "runtime_s": runtime_s,
            "precompute_s": precompute_s,
            "tie_replicates": replicates,
        }
        if args.tie_seeds:
            counts = np.asarray([r["n_strong"] for r in replicates], dtype=float)
            metrics.update({
                "n_strong_mean": float(counts.mean()),
                "n_strong_std": float(counts.std(ddof=1)) if counts.size > 1 else 0.0,
                "n_strong_min": int(counts.min()),
                "n_strong_max": int(counts.max()),
            })
        with open(args.metrics_json, "w") as f:
            json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
