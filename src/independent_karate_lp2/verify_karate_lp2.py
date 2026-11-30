#!/usr/bin/env python3
"""Clean-room verification of Adriaens LP1/LP2 on Zachary Karate Club.

This script intentionally imports no code from the surrounding repository.  It
constructs the edge-level formulations directly from NetworkX's standard graph
and the equations in Adriaens et al. (DMKD 2020), solves them with SciPy HiGHS,
identifies the affine hull of each optimal face by auxiliary LPs, and computes:

* the paper's Section 5.3.3 construction (ambient row norms after exempting
  inequalities active throughout the optimal face); and
* the literal relative-Euclidean Chebyshev center (projected row normals).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import networkx as nx
import numpy as np
import scipy
from scipy.linalg import null_space, qr
from scipy.optimize import linprog
from scipy.stats import kendalltau


D = 1.0
TOL = 1e-8
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "results" / "karate_lp2"


@dataclass
class GraphData:
    graph: nx.Graph
    edges: list[tuple[int, int]]
    edge_id: dict[tuple[int, int], int]
    wedges: list[tuple[int, int, int]]
    triangles: list[tuple[int, int, int]]
    wedge_matrix: np.ndarray
    triangle_matrix: np.ndarray


@dataclass
class Model:
    name: str
    A: np.ndarray
    b: np.ndarray
    kinds: np.ndarray
    labels: list[str]
    objective: np.ndarray


@dataclass
class FaceGeometry:
    universal: np.ndarray
    relative_interior: np.ndarray
    independent_A: np.ndarray
    independent_b: np.ndarray
    tangent_basis: np.ndarray
    affine_rank: int
    affine_dimension: int
    min_inactive_slack: float
    max_active_residual: float


def edge(u: int, v: int) -> tuple[int, int]:
    return (u, v) if u < v else (v, u)


def build_graph_data() -> GraphData:
    graph = nx.karate_club_graph()
    edges = sorted(edge(u, v) for u, v in graph.edges())
    edge_id = {e: i for i, e in enumerate(edges)}
    m = len(edges)

    wedges: list[tuple[int, int, int]] = []
    wedge_rows: list[np.ndarray] = []
    for center in sorted(graph):
        neighbors = sorted(graph.neighbors(center))
        for left_index, left in enumerate(neighbors):
            for right in neighbors[left_index + 1:]:
                if graph.has_edge(left, right):
                    continue
                row = np.zeros(m)
                row[edge_id[edge(center, left)]] = 1.0
                row[edge_id[edge(center, right)]] = 1.0
                wedges.append((center, left, right))
                wedge_rows.append(row)

    triangles: list[tuple[int, int, int]] = []
    triangle_rows: list[np.ndarray] = []
    for i in range(graph.number_of_nodes()):
        for j in range(i + 1, graph.number_of_nodes()):
            if not graph.has_edge(i, j):
                continue
            for k in range(j + 1, graph.number_of_nodes()):
                if not (graph.has_edge(i, k) and graph.has_edge(j, k)):
                    continue
                triangle = (i, j, k)
                triangles.append(triangle)
                # Equation (8) is instantiated once for each choice of apex:
                # w_apex,left + w_apex,right - d*w_left,right <= 2.
                for apex in triangle:
                    endpoints = [node for node in triangle if node != apex]
                    row = np.zeros(m)
                    row[edge_id[edge(apex, endpoints[0])]] = 1.0
                    row[edge_id[edge(apex, endpoints[1])]] = 1.0
                    row[edge_id[edge(*endpoints)]] = -D
                    triangle_rows.append(row)

    return GraphData(
        graph=graph,
        edges=edges,
        edge_id=edge_id,
        wedges=wedges,
        triangles=triangles,
        wedge_matrix=np.asarray(wedge_rows),
        triangle_matrix=np.asarray(triangle_rows),
    )


def build_models(data: GraphData) -> tuple[Model, Model]:
    m = len(data.edges)
    lower = -np.eye(m)
    upper = np.eye(m)
    wedge_labels = [
        f"wedge center={center} endpoints=({left},{right})"
        for center, left, right in data.wedges
    ]
    triangle_labels = []
    for triangle in data.triangles:
        for apex in triangle:
            endpoints = [node for node in triangle if node != apex]
            triangle_labels.append(
                f"triangle apex={apex} endpoints=({endpoints[0]},{endpoints[1]})")
    lower_labels = [f"lower edge={u}-{v}" for u, v in data.edges]
    upper_labels = [f"upper edge={u}-{v}" for u, v in data.edges]

    lp1 = Model(
        name="LP1",
        A=np.vstack((data.wedge_matrix, lower, upper)),
        b=np.concatenate((np.ones(len(data.wedges)), np.zeros(m), np.ones(m))),
        kinds=np.asarray(
            ["wedge"] * len(data.wedges) + ["nonnegative"] * m + ["upper"] * m),
        labels=wedge_labels + lower_labels + upper_labels,
        objective=np.ones(m),
    )
    lp2 = Model(
        name="LP2",
        A=np.vstack((data.wedge_matrix, data.triangle_matrix, lower)),
        b=np.concatenate((
            np.ones(len(data.wedges)),
            np.full(len(data.triangle_matrix), 2.0),
            np.zeros(m),
        )),
        kinds=np.asarray(
            ["wedge"] * len(data.wedges)
            + ["triangle"] * len(data.triangle_matrix)
            + ["nonnegative"] * m),
        labels=wedge_labels + triangle_labels + lower_labels,
        objective=np.ones(m),
    )
    return lp1, lp2


def solve(model: Model, method: str):
    result = linprog(
        -model.objective,
        A_ub=model.A,
        b_ub=model.b,
        bounds=[(None, None)] * model.objective.size,
        method=method,
    )
    if not result.success:
        raise RuntimeError(f"{model.name}/{method}: {result.message}")
    return result


def exact_matching_certificate(data: GraphData) -> list[tuple[int, int]]:
    """Return 39 disjoint open-wedge inequalities proving objective <= 39."""
    conflict_graph = nx.Graph()
    conflict_graph.add_nodes_from(range(len(data.edges)))
    for row in data.wedge_matrix:
        left, right = np.flatnonzero(row)
        conflict_graph.add_edge(int(left), int(right))
    matching = nx.max_weight_matching(conflict_graph, maxcardinality=True)
    pairs = sorted(tuple(sorted(pair)) for pair in matching)
    if len(pairs) != len(data.edges) // 2:
        raise AssertionError("the exact perfect-matching objective certificate failed")
    if len({node for pair in pairs for node in pair}) != len(data.edges):
        raise AssertionError("matching certificate does not cover every edge variable")
    return pairs


def identify_face(model: Model, optimum: float) -> FaceGeometry:
    """Identify inequalities active everywhere using one auxiliary LP per row."""
    n = model.objective.size
    objective_A = model.objective[None, :]
    objective_b = np.asarray([optimum])
    universal = np.zeros(model.A.shape[0], dtype=bool)
    witnesses: list[np.ndarray] = [np.full(n, optimum / n)]

    for row_index, (row, rhs) in enumerate(zip(model.A, model.b)):
        # If min a_i^T x on the optimal face equals b_i, the inequality is
        # an equality throughout that face. Otherwise this optimizer is a
        # witness with strict slack for row i.
        result = linprog(
            row,
            A_ub=model.A,
            b_ub=model.b,
            A_eq=objective_A,
            b_eq=objective_b,
            bounds=[(None, None)] * n,
            method="highs-ds",
        )
        if not result.success:
            raise RuntimeError(
                f"face test failed for {model.name} row {row_index}: {result.message}")
        margin = float(rhs - result.fun)
        universal[row_index] = margin <= TOL
        if margin > TOL:
            witnesses.append(np.asarray(result.x))

    relative_interior = np.mean(witnesses, axis=0)
    all_A = np.vstack((objective_A, model.A[universal]))
    all_b = np.concatenate((objective_b, model.b[universal]))
    q_matrix, r_matrix, pivots = qr(all_A.T, mode="economic", pivoting=True)
    del q_matrix
    rank = int(np.sum(np.abs(np.diag(r_matrix)) > 1e-9))
    independent = np.sort(pivots[:rank])
    independent_A = all_A[independent]
    independent_b = all_b[independent]
    tangent_basis = null_space(independent_A, rcond=1e-10)
    affine_dimension = int(tangent_basis.shape[1])
    if rank + affine_dimension != n:
        raise AssertionError("affine rank/nullity mismatch")

    slack = model.b - model.A @ relative_interior
    max_active_residual = float(np.max(np.abs(slack[universal]), initial=0.0))
    min_inactive_slack = float(np.min(slack[~universal], initial=np.inf))
    if max_active_residual > 1e-7 or min_inactive_slack <= 1e-7:
        raise AssertionError(
            f"constructed point is not demonstrably relative-interior: "
            f"active={max_active_residual:.3e}, inactive={min_inactive_slack:.3e}")
    return FaceGeometry(
        universal=universal,
        relative_interior=relative_interior,
        independent_A=independent_A,
        independent_b=independent_b,
        tangent_basis=tangent_basis,
        affine_rank=rank,
        affine_dimension=affine_dimension,
        min_inactive_slack=min_inactive_slack,
        max_active_residual=max_active_residual,
    )


def chebyshev_center(model: Model, face: FaceGeometry, norm_mode: str,
                     method: str = "highs-ds") -> tuple[np.ndarray, float, str]:
    """Solve the paper-ambient or projected-normal relative-face LP."""
    n = model.objective.size
    inactive = ~face.universal
    if norm_mode == "paper_ambient":
        norms = np.linalg.norm(model.A, axis=1)
    elif norm_mode == "projected_relative":
        norms = np.linalg.norm(model.A @ face.tangent_basis, axis=1)
    else:
        raise ValueError(norm_mode)

    A_ub = np.column_stack((model.A[inactive], norms[inactive]))
    A_eq = np.column_stack((face.independent_A, np.zeros(face.independent_A.shape[0])))
    result = linprog(
        np.concatenate((np.zeros(n), [-1.0])),
        A_ub=A_ub,
        b_ub=model.b[inactive],
        A_eq=A_eq,
        b_eq=face.independent_b,
        bounds=[(None, None)] * n + [(0.0, None)],
        method=method,
    )
    if not result.success:
        raise RuntimeError(
            f"{model.name}/{norm_mode}/{method}: {result.message}")
    return np.asarray(result.x[:-1]), float(result.x[-1]), result.message


def naive_ambient_radius(model: Model, optimum: float) -> float:
    """Fix the objective and apply ball rows to every inequality (the wrong shortcut)."""
    n = model.objective.size
    norms = np.linalg.norm(model.A, axis=1)
    result = linprog(
        np.concatenate((np.zeros(n), [-1.0])),
        A_ub=np.column_stack((model.A, norms)),
        b_ub=model.b,
        A_eq=np.concatenate((model.objective, [0.0]))[None, :],
        b_eq=np.asarray([optimum]),
        bounds=[(None, None)] * n + [(0.0, None)],
        method="highs-ds",
    )
    if not result.success:
        raise RuntimeError(result.message)
    return float(result.x[-1])


def center_coordinate_width(model: Model, face: FaceGeometry, norm_mode: str,
                            center_radius: float) -> float:
    """Max coordinate range at the optimal radius; zero certifies a unique center."""
    n = model.objective.size
    inactive = ~face.universal
    norms = (
        np.linalg.norm(model.A, axis=1)
        if norm_mode == "paper_ambient"
        else np.linalg.norm(model.A @ face.tangent_basis, axis=1)
    )
    A_ub = np.column_stack((model.A[inactive], norms[inactive]))
    A_eq = np.vstack((
        np.column_stack((face.independent_A, np.zeros(face.independent_A.shape[0]))),
        np.concatenate((np.zeros(n), [1.0])),
    ))
    b_eq = np.concatenate((face.independent_b, [center_radius]))
    widths = []
    for coordinate in range(n):
        objective = np.zeros(n + 1)
        objective[coordinate] = 1.0
        lower = linprog(
            objective, A_ub=A_ub, b_ub=model.b[inactive],
            A_eq=A_eq, b_eq=b_eq,
            bounds=[(None, None)] * n + [(0.0, None)], method="highs-ds")
        upper = linprog(
            -objective, A_ub=A_ub, b_ub=model.b[inactive],
            A_eq=A_eq, b_eq=b_eq,
            bounds=[(None, None)] * n + [(0.0, None)], method="highs-ds")
        if not (lower.success and upper.success):
            raise RuntimeError("center uniqueness LP failed")
        widths.append(float(-upper.fun - lower.fun))
    return max(widths)


def redundancy_checks(data: GraphData) -> tuple[np.ndarray, np.ndarray]:
    """Maximize every omitted LP1 bound and every LP2 triangle row explicitly."""
    n = len(data.edges)
    base_A = np.vstack((data.wedge_matrix, -np.eye(n)))
    base_b = np.concatenate((np.ones(len(data.wedges)), np.zeros(n)))
    upper_maxima = []
    for coordinate in range(n):
        objective = np.zeros(n)
        objective[coordinate] = -1.0
        result = linprog(
            objective, A_ub=base_A, b_ub=base_b,
            bounds=[(None, None)] * n, method="highs-ds")
        if not result.success:
            raise RuntimeError("upper-bound redundancy LP failed")
        upper_maxima.append(-result.fun)
    triangle_maxima = []
    for row in data.triangle_matrix:
        result = linprog(
            -row, A_ub=base_A, b_ub=base_b,
            bounds=[(None, None)] * n, method="highs-ds")
        if not result.success:
            raise RuntimeError("triangle redundancy LP failed")
        triangle_maxima.append(-result.fun)
    return np.asarray(upper_maxima), np.asarray(triangle_maxima)


def auc_pairwise(scores: np.ndarray, labels: np.ndarray) -> float:
    positive = scores[labels]
    negative = scores[~labels]
    wins = sum(
        float(left > right) + 0.5 * float(left == right)
        for left in positive for right in negative
    )
    return wins / (positive.size * negative.size)


def collapse_numerical_ties(values: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Replace solver-level perturbations within a mathematical tie by their mean."""
    result = np.asarray(values, dtype=float).copy()
    order = np.argsort(result)
    start = 0
    while start < order.size:
        end = start + 1
        while end < order.size and result[order[end]] - result[order[start]] <= tol:
            end += 1
        group = order[start:end]
        result[group] = float(np.mean(result[group]))
        start = end
    return result


def kendall_tau_b_pair_counts(scores: np.ndarray, observed: np.ndarray) -> tuple[float, dict]:
    """Independent tau-b calculation used to cross-check scipy.stats."""
    concordant = discordant = score_only_tie = observed_only_tie = joint_tie = 0
    for left in range(scores.size):
        for right in range(left + 1, scores.size):
            score_sign = int(scores[left] > scores[right]) - int(scores[left] < scores[right])
            observed_sign = int(observed[left] > observed[right]) - int(
                observed[left] < observed[right])
            if score_sign == 0 and observed_sign == 0:
                joint_tie += 1
            elif score_sign == 0:
                score_only_tie += 1
            elif observed_sign == 0:
                observed_only_tie += 1
            elif score_sign == observed_sign:
                concordant += 1
            else:
                discordant += 1
    tau = (concordant - discordant) / math.sqrt(
        (concordant + discordant + score_only_tie)
        * (concordant + discordant + observed_only_tie)
    )
    return tau, {
        "concordant": concordant,
        "discordant": discordant,
        "score_only_tie": score_only_tie,
        "observed_only_tie": observed_only_tie,
        "joint_tie": joint_tie,
    }


def type_counts(model: Model, mask: np.ndarray | None = None) -> dict[str, int]:
    kinds = model.kinds if mask is None else model.kinds[mask]
    return {kind: int(np.sum(kinds == kind)) for kind in np.unique(model.kinds)}


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = build_graph_data()
    lp1, lp2 = build_models(data)
    if (data.graph.number_of_nodes(), len(data.edges), len(data.triangles)) != (34, 78, 45):
        raise AssertionError("unexpected NetworkX Karate graph")

    wedge_incidence = np.sum(data.wedge_matrix, axis=0).astype(int)
    if np.any(wedge_incidence == 0):
        raise AssertionError("not every Karate edge participates in an open wedge")

    matching = exact_matching_certificate(data)
    exact_optimum = len(matching)
    uniform = np.full(len(data.edges), 0.5)
    for model in (lp1, lp2):
        if np.max(model.A @ uniform - model.b, initial=0.0) > TOL:
            raise AssertionError(f"uniform half-vector is infeasible for {model.name}")
    if float(np.sum(uniform)) != exact_optimum:
        raise AssertionError("matching upper bound and half-vector lower bound differ")

    solver_results = {}
    for model in (lp1, lp2):
        solver_results[model.name] = {}
        for method in ("highs-ds", "highs-ipm"):
            result = solve(model, method)
            value = float(-result.fun)
            if abs(value - exact_optimum) > TOL:
                raise AssertionError(f"{model.name}/{method} objective mismatch")
            solver_results[model.name][method] = result

    extreme = np.asarray(solver_results["LP2"]["highs-ds"].x)
    active_extreme = lp2.b - lp2.A @ extreme <= TOL
    extreme_active_rank = int(np.linalg.matrix_rank(lp2.A[active_extreme], tol=1e-9))
    if extreme_active_rank != len(data.edges):
        raise AssertionError("reported LP2 basic solution was not verified as a vertex")

    faces = {
        "LP1": identify_face(lp1, exact_optimum),
        "LP2": identify_face(lp2, exact_optimum),
    }
    centers: dict[str, dict[str, tuple[np.ndarray, float]]] = {"LP1": {}, "LP2": {}}
    center_status = {}
    center_widths = {}
    for model in (lp1, lp2):
        face = faces[model.name]
        center_status[model.name] = {}
        center_widths[model.name] = {}
        for norm_mode in ("paper_ambient", "projected_relative"):
            score_ds, radius_ds, status_ds = chebyshev_center(
                model, face, norm_mode, "highs-ds")
            score_ipm, radius_ipm, status_ipm = chebyshev_center(
                model, face, norm_mode, "highs-ipm")
            np.testing.assert_allclose(score_ds, score_ipm, atol=2e-8, rtol=0)
            if abs(radius_ds - radius_ipm) > 2e-8:
                raise AssertionError("center radius differs between HiGHS algorithms")
            centers[model.name][norm_mode] = (score_ds, radius_ds)
            center_status[model.name][norm_mode] = {
                "highs-ds": status_ds, "highs-ipm": status_ipm}
            width = center_coordinate_width(model, face, norm_mode, radius_ds)
            center_widths[model.name][norm_mode] = width
            if width > 2e-7:
                raise AssertionError(f"{model.name}/{norm_mode} center is nonunique")

    paper_lp1_raw, paper_radius_lp1 = centers["LP1"]["paper_ambient"]
    paper_lp2_raw, paper_radius_lp2 = centers["LP2"]["paper_ambient"]
    projected_lp1_raw, projected_radius_lp1 = centers["LP1"]["projected_relative"]
    projected_lp2_raw, projected_radius_lp2 = centers["LP2"]["projected_relative"]
    paper_lp1 = collapse_numerical_ties(paper_lp1_raw)
    paper_lp2 = collapse_numerical_ties(paper_lp2_raw)
    projected_lp1 = collapse_numerical_ties(projected_lp1_raw)
    projected_lp2 = collapse_numerical_ties(projected_lp2_raw)
    np.testing.assert_allclose(paper_lp1, paper_lp2, atol=2e-8, rtol=0)
    np.testing.assert_allclose(projected_lp1, projected_lp2, atol=2e-8, rtol=0)

    naive_radii = {
        model.name: naive_ambient_radius(model, exact_optimum) for model in (lp1, lp2)
    }
    upper_maxima, triangle_maxima = redundancy_checks(data)
    if np.max(upper_maxima) > 1.0 + TOL:
        raise AssertionError("an LP1 upper bound is not implied")
    if np.max(triangle_maxima) > 2.0 + TOL:
        raise AssertionError("an LP2 triangle constraint is not implied")

    same_faction = np.asarray([
        data.graph.nodes[u]["club"] == data.graph.nodes[v]["club"]
        for u, v in data.edges
    ])
    observed_weight = np.asarray([
        data.graph[u][v]["weight"] for u, v in data.edges
    ], dtype=float)
    tau = kendalltau(paper_lp2, observed_weight, variant="b")
    manual_tau, tau_pair_counts = kendall_tau_b_pair_counts(paper_lp2, observed_weight)
    if abs(manual_tau - float(tau.statistic)) > 1e-14:
        raise AssertionError("manual and SciPy Kendall tau-b calculations differ")
    external = {
        "n_same_faction_edges": int(np.sum(same_faction)),
        "n_cross_faction_edges": int(np.sum(~same_faction)),
        "same_faction_mean": float(np.mean(paper_lp2[same_faction])),
        "cross_faction_mean": float(np.mean(paper_lp2[~same_faction])),
        "roc_auc": float(auc_pairwise(paper_lp2, same_faction)),
        "kendall_tau_b_observed_weight": float(tau.statistic),
        "kendall_tau_b_pvalue": float(tau.pvalue),
        "kendall_tau_b_pair_counts": tau_pair_counts,
    }

    edge_text = "".join(f"{u},{v}\n" for u, v in data.edges)
    edge_hash = hashlib.sha256(edge_text.encode()).hexdigest()
    metrics = {
        "software": {
            "networkx": nx.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "graph": {
            "nodes": data.graph.number_of_nodes(),
            "edges": len(data.edges),
            "open_wedges": len(data.wedges),
            "triangles": len(data.triangles),
            "triangle_constraint_rows": len(data.triangle_matrix),
            "min_open_wedges_per_edge": int(np.min(wedge_incidence)),
            "max_open_wedges_per_edge": int(np.max(wedge_incidence)),
            "edge_set_sha256": edge_hash,
        },
        "exact_objective_certificate": {
            "uniform_half_vector_value": float(np.sum(uniform)),
            "gallai_perfect_matching_size": len(matching),
            "certified_optimum": exact_optimum,
        },
        "extreme_point": {
            "objective": float(np.sum(extreme)),
            "distinct_values": int(np.unique(np.round(extreme, 10)).size),
            "value_counts": {
                format(value, ".10g"): int(count)
                for value, count in zip(*np.unique(np.round(extreme, 10), return_counts=True))
            },
            "active_constraint_rank": extreme_active_rank,
        },
        "redundancy": {
            "lp1_upper_rows_tested": len(upper_maxima),
            "max_implied_edge_upper_bound": float(np.max(upper_maxima)),
            "lp2_triangle_rows_tested": len(triangle_maxima),
            "max_triangle_left_side": float(np.max(triangle_maxima)),
            "min_triangle_left_side_maximum": float(np.min(triangle_maxima)),
        },
        "models": {},
        "external_validation": external,
    }
    for model in (lp1, lp2):
        face = faces[model.name]
        model_centers = centers[model.name]
        metrics["models"][model.name] = {
            "variables": len(data.edges),
            "constraint_counts": type_counts(model),
            "solver_status": {
                method: result.message
                for method, result in solver_results[model.name].items()
            },
            "solver_objective": {
                method: float(-result.fun)
                for method, result in solver_results[model.name].items()
            },
            "universal_equality_counts": type_counts(model, face.universal),
            "affine_rank": face.affine_rank,
            "affine_dimension": face.affine_dimension,
            "relative_interior_min_inactive_slack": face.min_inactive_slack,
            "relative_interior_max_active_residual": face.max_active_residual,
            "naive_ambient_radius": naive_radii[model.name],
            "paper_ambient": {
                "radius": model_centers["paper_ambient"][1],
                "distinct_scores": int(np.unique(
                    np.round(model_centers["paper_ambient"][0], 10)).size),
                "n_exact_half": int(np.sum(np.isclose(
                    model_centers["paper_ambient"][0], 0.5, atol=1e-9))),
                "score_min": float(np.min(model_centers["paper_ambient"][0])),
                "score_max": float(np.max(model_centers["paper_ambient"][0])),
                "max_coordinate_width_at_optimum": center_widths[model.name]["paper_ambient"],
            },
            "projected_relative": {
                "radius": model_centers["projected_relative"][1],
                "distinct_scores": int(np.unique(
                    np.round(model_centers["projected_relative"][0], 10)).size),
                "n_exact_half": int(np.sum(np.isclose(
                    model_centers["projected_relative"][0], 0.5, atol=1e-9))),
                "score_min": float(np.min(model_centers["projected_relative"][0])),
                "score_max": float(np.max(model_centers["projected_relative"][0])),
                "max_coordinate_width_at_optimum": center_widths[model.name]["projected_relative"],
            },
        }

    score_rows = []
    extreme_rows = []
    for index, (u, v) in enumerate(data.edges):
        score_rows.append({
            "u": u,
            "v": v,
            "lp1_score": format(paper_lp1[index], ".15g"),
            "lp2_score": format(paper_lp2[index], ".15g"),
            "same_faction": int(same_faction[index]),
            "observed_weight": int(observed_weight[index]),
        })
        extreme_rows.append({
            "u": u, "v": v, "lp2_extreme_score": format(extreme[index], ".15g")})
    write_csv(
        OUTPUT_DIR / "karate_lp_scores.csv",
        ["u", "v", "lp1_score", "lp2_score", "same_faction", "observed_weight"],
        score_rows,
    )
    write_csv(
        OUTPUT_DIR / "karate_lp2_extreme_point.csv",
        ["u", "v", "lp2_extreme_score"],
        extreme_rows,
    )
    inactive_wedges = []
    lp2_wedge_mask = lp2.kinds == "wedge"
    for wedge_data, active in zip(data.wedges, faces["LP2"].universal[lp2_wedge_mask]):
        if active:
            continue
        center, left, right = wedge_data
        inactive_wedges.append({
            "center": center, "left": left, "right": right,
            "center_1based": center + 1, "left_1based": left + 1,
            "right_1based": right + 1,
        })
    write_csv(
        OUTPUT_DIR / "nonuniversal_open_wedges.csv",
        ["center", "left", "right", "center_1based", "left_1based", "right_1based"],
        inactive_wedges,
    )
    comparison_rows = []
    for model in (lp1, lp2):
        entry = metrics["models"][model.name]
        comparison_rows.append({
            "model": model.name,
            "objective": exact_optimum,
            "variables": len(data.edges),
            "wedge_constraints": type_counts(model).get("wedge", 0),
            "triangle_constraints": type_counts(model).get("triangle", 0),
            "nonnegativity_constraints": type_counts(model).get("nonnegative", 0),
            "explicit_upper_constraints": type_counts(model).get("upper", 0),
            "face_wide_equalities": int(np.sum(faces[model.name].universal)),
            "affine_dimension": faces[model.name].affine_dimension,
            "paper_radius": format(entry["paper_ambient"]["radius"], ".15g"),
            "paper_distinct_scores": entry["paper_ambient"]["distinct_scores"],
            "projected_radius": format(entry["projected_relative"]["radius"], ".15g"),
            "max_lp1_lp2_paper_score_difference": format(
                float(np.max(np.abs(paper_lp1 - paper_lp2))), ".3g"),
        })
    write_csv(
        OUTPUT_DIR / "lp1_lp2_comparison.csv",
        list(comparison_rows[0]),
        comparison_rows,
    )
    (OUTPUT_DIR / "verification.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n")

    print(f"Karate: |V|=34, |E|=78, open wedges={len(data.wedges)}, triangles={len(data.triangles)}")
    print(f"Exact LP1/LP2 optimum: {exact_optimum} (perfect-matching certificate)")
    print("LP2 dual-simplex extreme point:")
    for value in np.unique(np.round(extreme, 10)):
        selected = [data.edges[i] for i in np.flatnonzero(np.isclose(extreme, value, atol=1e-9))]
        if value != 0.5:
            print(f"  score {value:g}: {selected}")
        else:
            print(f"  score 0.5: remaining {len(selected)} edges")
    print(
        f"Optimal face: rank={faces['LP2'].affine_rank}, "
        f"dimension={faces['LP2'].affine_dimension}, "
        f"universal wedge equalities={np.sum(faces['LP2'].universal & (lp2.kinds == 'wedge'))}")
    print(
        f"Paper Section 5.3.3 center: radius={paper_radius_lp2:.12f}, "
        f"distinct={np.unique(np.round(paper_lp2, 10)).size}, "
        f"halves={np.sum(np.isclose(paper_lp2, .5, atol=1e-9))}/78")
    print("Paper-center edges differing from 0.5:")
    for index in np.flatnonzero(~np.isclose(paper_lp2, 0.5, atol=1e-9)):
        u, v = data.edges[index]
        print(f"  0-based ({u}, {v}); 1-based ({u + 1}, {v + 1}): {paper_lp2[index]:.12f}")
    print(
        f"Projected-normal relative center: radius={projected_radius_lp2:.12f}, "
        f"range=[{projected_lp2.min():.12f}, {projected_lp2.max():.12f}]")
    print(
        f"Faction check: within mean={external['same_faction_mean']:.12f}, "
        f"cross mean={external['cross_faction_mean']:.12f}, AUC={external['roc_auc']:.12f}")
    print(
        f"Kendall tau_b(paper LP2 center, observed weight)="
        f"{external['kendall_tau_b_observed_weight']:.12f}")
    print(f"Wrote independent verification artifacts to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
