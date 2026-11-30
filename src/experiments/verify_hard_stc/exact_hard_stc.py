"""Deterministic induced-wedge enumeration and exhaustive penalized hard-STC solver.

This module intentionally does not import the repository ESPRESSO code.  It is
the reference implementation against which optimized implementations are checked.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Hashable, Iterable

import networkx as nx
import numpy as np


Node = Hashable
Edge = tuple[Node, Node]


def _node_key(node: Node) -> tuple[str, str]:
    return type(node).__name__, repr(node)


def canonical_edge(u: Node, v: Node) -> Edge:
    return (u, v) if _node_key(u) <= _node_key(v) else (v, u)


def canonical_edges(graph: nx.Graph) -> tuple[Edge, ...]:
    if graph.is_directed() or nx.number_of_selfloops(graph):
        raise ValueError("hard-STC reference code requires a simple undirected graph")
    return tuple(sorted((canonical_edge(u, v) for u, v in graph.edges()),
                        key=lambda e: (_node_key(e[0]), _node_key(e[1]))))


@dataclass(frozen=True)
class GraphStructure:
    nodes: tuple[Node, ...]
    edges: tuple[Edge, ...]
    wedges: np.ndarray  # shape (|W|, 2), unordered pairs of edge indices
    wedge_triples: tuple[tuple[Node, Node, Node], ...]  # (outer, center, outer)
    matrix: np.ndarray  # symmetric Gallai / wedge-interaction adjacency
    wedge_count_per_edge: np.ndarray
    triangle_count_per_edge: np.ndarray
    fingerprint: str

    @property
    def m(self) -> int:
        return len(self.edges)


def graph_structure(graph: nx.Graph) -> GraphStructure:
    """Enumerate every induced wedge exactly once in deterministic order."""
    edges = canonical_edges(graph)
    nodes = tuple(sorted(graph.nodes(), key=_node_key))
    edge_to_id = {edge: i for i, edge in enumerate(edges)}
    wedge_records: list[tuple[tuple, tuple[int, int], tuple[Node, Node, Node]]] = []
    for center in nodes:
        neighbors = sorted(graph.neighbors(center), key=_node_key)
        for i, left in enumerate(neighbors):
            for right in neighbors[i + 1:]:
                if graph.has_edge(left, right):
                    continue
                a = edge_to_id[canonical_edge(left, center)]
                b = edge_to_id[canonical_edge(center, right)]
                pair = (a, b) if a < b else (b, a)
                outer_left, outer_right = ((left, right)
                                           if _node_key(left) <= _node_key(right)
                                           else (right, left))
                triple = (outer_left, center, outer_right)
                key = (_node_key(center), _node_key(outer_left), _node_key(outer_right))
                wedge_records.append((key, pair, triple))
    wedge_records.sort(key=lambda item: item[0])
    wedge_pairs = [item[1] for item in wedge_records]
    if len(wedge_pairs) != len(set(wedge_pairs)):
        raise AssertionError("an edge pair was enumerated as an induced wedge more than once")
    wedges = (np.asarray(wedge_pairs, dtype=np.int16).reshape(-1, 2)
              if wedge_pairs else np.empty((0, 2), dtype=np.int16))
    matrix = np.zeros((len(edges), len(edges)), dtype=np.float64)
    if len(wedges):
        matrix[wedges[:, 0], wedges[:, 1]] = 1.0
        matrix[wedges[:, 1], wedges[:, 0]] = 1.0
    wedge_counts = matrix.sum(axis=1).astype(np.int32)
    triangle_counts = np.asarray(
        [sum(1 for _ in nx.common_neighbors(graph, u, v)) for u, v in edges],
        dtype=np.int32,
    )
    digest = hashlib.sha256()
    digest.update(json.dumps([[repr(u), repr(v)] for u, v in edges],
                             separators=(",", ":")).encode())
    return GraphStructure(
        nodes=nodes, edges=edges, wedges=wedges,
        wedge_triples=tuple(item[2] for item in wedge_records), matrix=matrix,
        wedge_count_per_edge=wedge_counts, triangle_count_per_edge=triangle_counts,
        fingerprint=digest.hexdigest()[:20],
    )


def hard_components(z: np.ndarray, wedges: np.ndarray) -> tuple[int, int]:
    z = np.asarray(z, dtype=np.int8)
    weak = int(np.sum(1 - z))
    violations = int(np.sum(z[wedges[:, 0]] * z[wedges[:, 1]])) if len(wedges) else 0
    return weak, violations


def hard_cost(z: np.ndarray, wedges: np.ndarray, alpha: float, lambd: float) -> float:
    weak, violations = hard_components(z, wedges)
    return float(alpha * weak + lambd * violations)


@dataclass
class ExactHardResult:
    alpha: float
    lambd: float
    optimum_cost: float
    optima: np.ndarray
    weak_counts: np.ndarray
    violation_counts: np.ndarray
    classical_optima: np.ndarray
    classical_strong_count: int
    labelings_evaluated: int

    @property
    def num_optima(self) -> int:
        return int(len(self.optima))


def _bit_matrix(start: int, stop: int, m: int) -> np.ndarray:
    ids = np.arange(start, stop, dtype=np.uint64)
    shifts = np.arange(m, dtype=np.uint64)
    return ((ids[:, None] >> shifts[None, :]) & 1).astype(np.int8)


def _cache_path(cache_dir: Path, structure: GraphStructure,
                alpha: float, lambd: float) -> Path:
    token = hashlib.sha256(f"{structure.fingerprint}|{alpha:.17g}|{lambd:.17g}".encode()).hexdigest()[:20]
    return cache_dir / f"hard_{token}.npz"


def enumerate_hard_labelings(
    structure: GraphStructure,
    alpha: float,
    lambd: float,
    *,
    max_edges: int = 22,
    chunk_size: int = 1 << 18,
    cache_dir: Path | None = None,
) -> ExactHardResult:
    """Return all global penalized optima and all maximum-cardinality feasible optima."""
    m = structure.m
    if m > max_edges:
        raise ValueError(f"exact enumeration limited to {max_edges} edges; graph has {m}")
    if alpha < 0 or lambd < 0:
        raise ValueError("alpha and lambda must be nonnegative")
    path = None
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        path = _cache_path(cache_dir, structure, alpha, lambd)
        if path.exists():
            data = np.load(path)
            return ExactHardResult(
                alpha=float(data["alpha"]), lambd=float(data["lambd"]),
                optimum_cost=float(data["optimum_cost"]), optima=data["optima"].astype(np.int8),
                weak_counts=data["weak_counts"].astype(np.int16),
                violation_counts=data["violation_counts"].astype(np.int32),
                classical_optima=data["classical_optima"].astype(np.int8),
                classical_strong_count=int(data["classical_strong_count"]),
                labelings_evaluated=int(data["labelings_evaluated"]),
            )

    total = 1 << m
    best_cost = np.inf
    best_chunks: list[np.ndarray] = []
    best_weak_chunks: list[np.ndarray] = []
    best_violation_chunks: list[np.ndarray] = []
    classical_k = -1
    classical_chunks: list[np.ndarray] = []
    left = structure.wedges[:, 0]
    right = structure.wedges[:, 1]
    atol = 1e-11 * max(1.0, alpha * m + lambd * max(1, len(structure.wedges)))
    for start in range(0, total, chunk_size):
        bits = _bit_matrix(start, min(start + chunk_size, total), m)
        weak = (m - bits.sum(axis=1)).astype(np.int16)
        violations = ((bits[:, left] * bits[:, right]).sum(axis=1).astype(np.int32)
                      if len(left) else np.zeros(len(bits), dtype=np.int32))
        costs = alpha * weak + lambd * violations
        chunk_min = float(costs.min())
        if chunk_min < best_cost - atol:
            best_cost = chunk_min
            best_chunks.clear(); best_weak_chunks.clear(); best_violation_chunks.clear()
        if abs(chunk_min - best_cost) <= atol:
            mask = np.isclose(costs, best_cost, atol=atol, rtol=0.0)
            if np.any(mask):
                best_chunks.append(bits[mask].copy())
                best_weak_chunks.append(weak[mask].copy())
                best_violation_chunks.append(violations[mask].copy())

        feasible = violations == 0
        if np.any(feasible):
            strong = bits.sum(axis=1)
            chunk_k = int(strong[feasible].max())
            if chunk_k > classical_k:
                classical_k = chunk_k
                classical_chunks.clear()
            if chunk_k == classical_k:
                classical_chunks.append(bits[feasible & (strong == classical_k)].copy())

    optima = np.concatenate(best_chunks, axis=0)
    weak_counts = np.concatenate(best_weak_chunks)
    violation_counts = np.concatenate(best_violation_chunks)
    classical = np.concatenate(classical_chunks, axis=0)
    result = ExactHardResult(alpha, lambd, best_cost, optima, weak_counts,
                             violation_counts, classical, classical_k, total)
    if path is not None:
        np.savez_compressed(
            path, alpha=np.float64(alpha), lambd=np.float64(lambd),
            optimum_cost=np.float64(best_cost), optima=optima,
            weak_counts=weak_counts, violation_counts=violation_counts,
            classical_optima=classical, classical_strong_count=np.int16(classical_k),
            labelings_evaluated=np.int64(total),
        )
    return result


def milp_optimum_cost(structure: GraphStructure, alpha: float, lambd: float) -> float:
    """Cross-check the brute-force optimum through SciPy/HiGHS MILP linearization."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    m, w = structure.m, len(structure.wedges)
    c = np.concatenate([-alpha * np.ones(m), lambd * np.ones(w)])
    # z_i + z_j - v_ij <= 1; positive lambda makes v_ij=z_i*z_j at optimum.
    rows = np.repeat(np.arange(w), 3)
    cols = np.column_stack([structure.wedges[:, 0], structure.wedges[:, 1],
                            m + np.arange(w)]).ravel()
    vals = np.tile([1.0, 1.0, -1.0], w)
    constraint = LinearConstraint(coo_matrix((vals, (rows, cols)), shape=(w, m + w)),
                                  -np.inf, np.ones(w))
    solved = milp(c, integrality=np.ones(m + w), bounds=Bounds(0, 1),
                  constraints=constraint, options={"presolve": True})
    if not solved.success:
        raise RuntimeError(f"MILP cross-check failed: {solved.message}")
    return float(alpha * m + solved.fun)


def labeling_edges(z: Iterable[int], edges: tuple[Edge, ...]) -> list[str]:
    return [f"{u}{v}" for bit, (u, v) in zip(z, edges) if int(bit)]
