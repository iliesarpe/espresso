"""Hand-designed and seeded random small-graph families."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np


@dataclass
class NamedGraph:
    graph_id: str
    family: str
    graph: nx.Graph
    seed: int


def six_node_example() -> NamedGraph:
    graph = nx.Graph()
    graph.add_nodes_from(["u", "v", "t", "w", "s", "q"])
    graph.add_edges_from([
        ("u", "v"), ("u", "t"), ("v", "t"), ("v", "w"),
        ("t", "w"), ("t", "s"), ("w", "s"), ("v", "q"),
    ])
    return NamedGraph("six_node", "illustrative", graph, 130)


def _ensure_nodes(graph: nx.Graph, n: int) -> nx.Graph:
    graph.add_nodes_from(range(n))
    graph.remove_edges_from(nx.selfloop_edges(graph))
    return graph


def random_candidate(family: str, seed: int) -> NamedGraph:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(7, 10))
    if family == "er":
        probability = float(rng.uniform(0.25, 0.55))
        graph = nx.gnp_random_graph(n, probability, seed=seed)
    elif family == "sbm":
        split = n // 2
        sizes = [split, n - split]
        p_in = float(rng.uniform(0.48, 0.78))
        p_out = float(rng.uniform(0.05, 0.24))
        graph = nx.stochastic_block_model(
            sizes, [[p_in, p_out], [p_out, p_in]], seed=seed,
        )
    elif family == "planted":
        graph = nx.Graph()
        graph.add_nodes_from(range(n))
        # Two overlapping planted triangles plus sparse noisy bridges.
        graph.add_edges_from([(0, 1), (1, 2), (0, 2),
                              (2, 3), (3, 4), (2, 4)])
        for u in range(n):
            for v in range(u + 1, n):
                if not graph.has_edge(u, v) and rng.random() < 0.16:
                    graph.add_edge(u, v)
        for v in range(4, n - 1):
            if rng.random() < 0.7:
                graph.add_edge(v, v + 1)
    elif family == "watts_strogatz":
        n = 8 if n % 2 else n
        k = 2 if rng.random() < 0.65 else 4
        graph = nx.watts_strogatz_graph(n, k, float(rng.uniform(0.15, 0.65)), seed=seed)
    else:
        raise ValueError(f"unknown graph family {family}")
    graph = _ensure_nodes(nx.Graph(graph), n)
    return NamedGraph(f"{family}_{seed:06d}", family, graph, seed)


def candidate_stream(seed: int = 130):
    """Yield family-balanced candidates; filtering is performed by the runner."""
    families = ("er", "sbm", "planted", "watts_strogatz")
    for offset in range(100000):
        family = families[offset % len(families)]
        yield random_candidate(family, seed + offset)
