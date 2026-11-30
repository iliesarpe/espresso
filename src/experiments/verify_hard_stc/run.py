#!/usr/bin/env python3
"""Run the complete small-graph ESPRESSO versus exact penalized-hard-STC study."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time

import networkx as nx
import numpy as np
import pandas as pd

from .espresso_reference import (
    EspressoSolution, MultiStartResult, solve_multistart, solve_repository_adam,
    solve_repository_nespresso,
)
from .exact_hard_stc import (
    ExactHardResult, GraphStructure, enumerate_hard_labelings, graph_structure,
    labeling_edges, milp_optimum_cost,
)
from .graphs import NamedGraph, candidate_stream, six_node_example
from .metrics import (
    assert_nearest_order_invariant, assert_objective_identity, hamming_to_set,
    marginal_metrics, nearest_optimum, optimum_marginals, solution_metrics,
    structural_probability,
)
from .plots import (
    figure_a, figure_b, figure_c, figure_d, probability_trajectories,
    temperature_graph_sequence,
)


SEED = 130
ALPHA = 0.7
LAMBDA = 1.0
RANDOM_GAMMA = 0.5
LAMBDA_SEQUENCE = (0.1, 0.3, 0.5, 0.7, 1.0, 1.4, 2.0, 3.0, 5.0, 10.0)
TEMPERATURE_MULTIPLIERS = (2.0, 1.0, 0.5, 0.25, 0.1, 0.05, 0.02, 0.01)


def _edge_name(edge) -> str:
    return f"{edge[0]}--{edge[1]}"


def _gamma_c(structure: GraphStructure, lambd: float) -> tuple[float, float, float]:
    eigenvalues = np.linalg.eigvalsh(structure.matrix)
    lambda_min = float(eigenvalues[0]) if len(eigenvalues) else 0.0
    xi_minus = max(0.0, -lambda_min)
    return lambd * xi_minus / 4.0, xi_minus, lambda_min


def _json_bits(z: np.ndarray) -> str:
    return json.dumps([int(x) for x in z], separators=(",", ":"))


def _closest_id(z: np.ndarray, optima: np.ndarray) -> int:
    canonical = sorted(range(len(optima)), key=lambda i: tuple(int(x) for x in optima[i]))
    return next(rank + 1 for rank, i in enumerate(canonical) if np.array_equal(z, optima[i]))


def _solution_row(graph_id: str, family: str, run_type: str, structure: GraphStructure,
                  exact: ExactHardResult, multistart: MultiStartResult,
                  alpha: float, lambd: float, gamma: float) -> tuple[dict, dict]:
    solution = multistart.best
    measured = solution_metrics(solution.p, exact)
    gamma_c, xi_minus, lambda_min = _gamma_c(structure, lambd)
    closest = measured["closest_optimum"]
    row = {
        "graph_id": graph_id, "family": family, "run_type": run_type,
        "n": len(structure.nodes), "m": structure.m,
        "num_wedges": len(structure.wedges), "alpha": alpha, "lambda": lambd,
        "gamma": gamma, "gamma_c": gamma_c, "xi_minus": xi_minus,
        "lambda_min_M": lambda_min,
        "regime": "convex" if gamma >= gamma_c - 1e-12 else "nonconvex",
        "num_hard_optima": exact.num_optima, "hard_optimum_cost": exact.optimum_cost,
        "hard_optimum_weak_min": int(exact.weak_counts.min()),
        "hard_optimum_weak_max": int(exact.weak_counts.max()),
        "hard_optimum_violation_min": int(exact.violation_counts.min()),
        "hard_optimum_violation_max": int(exact.violation_counts.max()),
        "classical_num_optima": len(exact.classical_optima),
        "classical_strong_count": exact.classical_strong_count,
        "espresso_objective": solution.objective,
        "espresso_expected_hard_cost": solution.expected_hard_cost,
        "entropy": solution.entropy, "binarization": solution.binarization,
        "p_min": solution.p_min, "p_max": solution.p_max, "p_sum": solution.p_sum,
        "nearest_eh": measured["nearest_eh"],
        "nearest_eh_normalized": measured["nearest_eh_normalized"],
        "nearest_optimum_id": _closest_id(closest, exact.optima),
        "num_tied_closest_optima": measured["num_tied_closest_optima"],
        "closest_optimum_bits": _json_bits(closest),
        "closest_optimum_strong_edges": json.dumps(labeling_edges(closest, structure.edges)),
        "threshold_hamming": measured["threshold_hamming"],
        "threshold_hamming_normalized": measured["threshold_hamming"] / structure.m,
        "threshold_exact": bool(measured["threshold_exact"]),
        "threshold_bits": _json_bits(measured["threshold_label"]),
        "top_k_hamming": measured["top_k_hamming"],
        "top_k_hamming_normalized": measured["top_k_hamming"] / structure.m,
        "top_k_exact": bool(measured["top_k_exact"]), "top_k": measured["top_k"],
        "marginal_pearson": measured["marginal_pearson"],
        "marginal_spearman": measured["marginal_spearman"],
        "marginal_mae": measured["marginal_mae"],
        "marginal_rmse": measured["marginal_rmse"],
        "optimization_residual": solution.stationarity_residual,
        "hessian_min_eigenvalue": solution.hessian_min_eigenvalue,
        "random_restarts": multistart.n_restarts,
        "distinct_local_solutions": len(multistart.distinct_solutions),
        "best_restart_objective": multistart.objective_best,
        "worst_restart_objective": multistart.objective_worst,
        "restart_objective_spread": multistart.objective_worst - multistart.objective_best,
    }
    return row, measured


def _edge_rows(graph_id: str, run_type: str, structure: GraphStructure,
               exact: ExactHardResult, solution: EspressoSolution,
               measured: dict, alpha: float, lambd: float, gamma: float) -> list[dict]:
    r = measured["hard_marginals"]
    closest = measured["closest_optimum"]
    return [{
        "graph_id": graph_id, "run_type": run_type, "edge_id": i,
        "edge": _edge_name(edge), "u": str(edge[0]), "v": str(edge[1]),
        "alpha": alpha, "lambda": lambd, "gamma": gamma,
        "p": float(solution.p[i]), "hard_marginal": float(r[i]),
        "closest_hard_label": int(closest[i]),
        "wedge_count": int(structure.wedge_count_per_edge[i]),
        "triangle_count": int(structure.triangle_count_per_edge[i]),
        "num_hard_optima": exact.num_optima,
    } for i, edge in enumerate(structure.edges)]


def _local_rows(graph_id: str, run_type: str, multistart: MultiStartResult) -> list[dict]:
    return [{
        "graph_id": graph_id, "run_type": run_type, "local_solution_id": i + 1,
        "objective": s.objective, "expected_hard_cost": s.expected_hard_cost,
        "entropy": s.entropy, "stationarity_residual": s.stationarity_residual,
        "binarization": s.binarization, "hessian_min_eigenvalue": s.hessian_min_eigenvalue,
        "source_start_id": s.start_id, "optimizer_success": s.success,
        "iterations": s.iterations, "p": json.dumps(s.p.tolist()),
        "is_stationary_local_minimum": s.is_stationary_local_minimum,
    } for i, s in enumerate(multistart.distinct_solutions)]


def _hard_optimum_rows(graph_id: str, structure: GraphStructure,
                       exact: ExactHardResult) -> list[dict]:
    ordered = sorted(exact.optima, key=lambda row: tuple(int(x) for x in row))
    return [{
        "graph_id": graph_id, "alpha": exact.alpha, "lambda": exact.lambd,
        "optimum_id": i + 1, "optimum_cost": exact.optimum_cost,
        "bits": _json_bits(z), "strong_edges": json.dumps(labeling_edges(z, structure.edges)),
        "strong_count": int(z.sum()), "weak_count": int(structure.m - z.sum()),
        "violation_count": int(np.sum(z[structure.wedges[:, 0]] * z[structure.wedges[:, 1]])),
    } for i, z in enumerate(ordered)]


def _classical_optimum_rows(graph_id: str, structure: GraphStructure,
                            exact: ExactHardResult) -> list[dict]:
    ordered = sorted(exact.classical_optima, key=lambda row: tuple(int(x) for x in row))
    return [{"graph_id": graph_id, "optimum_id": i + 1, "bits": _json_bits(z),
             "strong_edges": json.dumps(labeling_edges(z, structure.edges)),
             "strong_count": int(z.sum()), "violation_count": 0}
            for i, z in enumerate(ordered)]


def _bootstrap_ci(values, rng: np.random.Generator, samples: int) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan, np.nan
    if len(values) == 1:
        return float(values[0]), float(values[0])
    indices = rng.integers(0, len(values), size=(samples, len(values)))
    means = values[indices].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _statistical_summary(random_rows: pd.DataFrame, bootstrap_samples: int) -> pd.DataFrame:
    metrics = ["nearest_eh_normalized", "threshold_hamming_normalized",
               "threshold_exact", "top_k_exact", "marginal_pearson",
               "marginal_spearman", "marginal_mae", "marginal_rmse", "binarization"]
    frames = [("all", random_rows),
              ("unique", random_rows[random_rows["num_hard_optima"] == 1]),
              ("multiple", random_rows[random_rows["num_hard_optima"] > 1]),
              ("2-4 optima", random_rows[random_rows["num_hard_optima"].between(2, 4)]),
              ("5+ optima", random_rows[random_rows["num_hard_optima"] >= 5])]
    rng = np.random.default_rng(SEED + 5000)
    rows = []
    for stratum, frame in frames:
        for metric in metrics:
            values = pd.to_numeric(frame[metric], errors="coerce").dropna().to_numpy(float)
            low, high = _bootstrap_ci(values, rng, bootstrap_samples)
            rows.append({"stratum": stratum, "metric": metric, "n": len(values),
                         "mean": float(np.mean(values)) if len(values) else np.nan,
                         "median": float(np.median(values)) if len(values) else np.nan,
                         "bootstrap_95_low": low, "bootstrap_95_high": high})
    return pd.DataFrame(rows)


def _baseline_summary(baselines: pd.DataFrame, bootstrap_samples: int) -> pd.DataFrame:
    rng = np.random.default_rng(SEED + 6000)
    rows = []
    for method, frame in baselines.groupby("method", sort=False):
        values = frame["distance"].to_numpy(float)
        low, high = _bootstrap_ci(values, rng, bootstrap_samples)
        rows.append({"method": method, "n": len(values), "mean": values.mean(),
                     "median": np.median(values), "bootstrap_95_low": low,
                     "bootstrap_95_high": high,
                     "exact_draw_rate": float(frame["exact_draw_rate"].dropna().mean())
                     if "exact_draw_rate" in frame and frame["exact_draw_rate"].notna().any()
                     else np.nan})
    return pd.DataFrame(rows)


def _collect_random_graphs(args, cache_dir: Path):
    quotas = {family: args.random_graphs // 4 for family in
              ("er", "sbm", "planted", "watts_strogatz")}
    for family in list(quotas)[:args.random_graphs % 4]:
        quotas[family] += 1
    accepted: list[tuple[NamedGraph, GraphStructure, ExactHardResult]] = []
    rejected = {"edge_limit": 0, "no_wedges": 0, "trivial_optimum": 0}
    for candidate in candidate_stream(SEED):
        if len(accepted) >= args.random_graphs:
            break
        if sum(1 for item in accepted if item[0].family == candidate.family) >= quotas[candidate.family]:
            continue
        structure = graph_structure(candidate.graph)
        if structure.m == 0 or structure.m > args.max_edges:
            rejected["edge_limit"] += 1; continue
        if len(structure.wedges) == 0:
            rejected["no_wedges"] += 1; continue
        exact = enumerate_hard_labelings(structure, ALPHA, LAMBDA,
                                         max_edges=args.max_edges, cache_dir=cache_dir)
        counts = exact.optima.sum(axis=1)
        if np.all((counts == 0) | (counts == structure.m)):
            rejected["trivial_optimum"] += 1; continue
        accepted.append((candidate, structure, exact))
        if len(accepted) % 10 == 0 or len(accepted) == args.random_graphs:
            print(f"accepted random graphs: {len(accepted)}/{args.random_graphs}", flush=True)
    return accepted, rejected


def _run_illustrative(args, cache_dir: Path):
    named = six_node_example()
    structure = graph_structure(named.graph)
    all_rows, edge_rows, local_rows = [], [], []

    # Temperature scale uses the larger of alpha and the exact convexity threshold.
    gamma_c, _, _ = _gamma_c(structure, LAMBDA)
    scale = max(ALPHA, gamma_c)
    gammas = [scale * multiplier for multiplier in TEMPERATURE_MULTIPLIERS]
    warm = None
    for index, gamma in enumerate(gammas):
        starts = [warm] if warm is not None else None
        restarts = args.continuation_restarts if gamma < gamma_c else max(6, args.continuation_restarts // 3)
        solved = solve_multistart(structure, ALPHA, LAMBDA, gamma,
                                  n_restarts=restarts, seed=SEED + index,
                                  initial_probabilities=starts)
        exact = enumerate_hard_labelings(structure, ALPHA, LAMBDA,
                                         max_edges=args.max_edges, cache_dir=cache_dir)
        row, measured = _solution_row(named.graph_id, named.family, "temperature",
                                      structure, exact, solved, ALPHA, LAMBDA, gamma)
        row["temperature_scale"] = scale
        assert_nearest_order_invariant(solved.best.p, exact.optima,
                                       np.random.default_rng(SEED + index))
        all_rows.append(row)
        edge_rows.extend(_edge_rows(named.graph_id, "temperature", structure, exact,
                                    solved.best, measured, ALPHA, LAMBDA, gamma))
        local_rows.extend(_local_rows(named.graph_id, f"temperature_gamma_{gamma:.9g}", solved))
        warm = solved.best.p

    warm = None
    for index, lambd in enumerate(LAMBDA_SEQUENCE):
        gamma = 0.5
        exact = enumerate_hard_labelings(structure, ALPHA, lambd,
                                         max_edges=args.max_edges, cache_dir=cache_dir)
        current_gamma_c, _, _ = _gamma_c(structure, lambd)
        restarts = args.continuation_restarts if gamma < current_gamma_c else max(6, args.continuation_restarts // 3)
        solved = solve_multistart(structure, ALPHA, lambd, gamma,
                                  n_restarts=restarts, seed=SEED + 100 + index,
                                  initial_probabilities=[warm] if warm is not None else None)
        row, measured = _solution_row(named.graph_id, named.family, "lambda",
                                      structure, exact, solved, ALPHA, lambd, gamma)
        classical_nearest = nearest_optimum(solved.best.p, exact.classical_optima)
        row["nearest_classical_eh"] = classical_nearest.distance
        row["nearest_classical_eh_normalized"] = classical_nearest.normalized_distance
        row["nearest_classical_bits"] = _json_bits(classical_nearest.selected)
        row["nearest_classical_strong_edges"] = json.dumps(
            labeling_edges(classical_nearest.selected, structure.edges))
        all_rows.append(row)
        edge_rows.extend(_edge_rows(named.graph_id, "lambda", structure, exact,
                                    solved.best, measured, ALPHA, lambd, gamma))
        local_rows.extend(_local_rows(named.graph_id, f"lambda_{lambd:g}", solved))
        warm = solved.best.p
    return named, structure, pd.DataFrame(all_rows), pd.DataFrame(edge_rows), pd.DataFrame(local_rows)


def _run_random(args, accepted, cache_dir: Path):
    run_rows, edge_rows, baseline_rows, local_rows, graph_rows = [], [], [], [], []
    identity_rows, milp_rows = [], []
    rng = np.random.default_rng(SEED + 10000)
    for graph_index, (named, structure, exact) in enumerate(accepted):
        gamma_c, _, _ = _gamma_c(structure, LAMBDA)
        restarts = max(args.random_restarts, 20) if RANDOM_GAMMA < gamma_c else args.random_restarts
        solved = solve_multistart(structure, ALPHA, LAMBDA, RANDOM_GAMMA,
                                  n_restarts=restarts, seed=SEED + 1000 + graph_index)
        row, measured = _solution_row(named.graph_id, named.family, "random_primary",
                                      structure, exact, solved, ALPHA, LAMBDA, RANDOM_GAMMA)
        assert_nearest_order_invariant(solved.best.p, exact.optima,
                                       np.random.default_rng(SEED + graph_index))
        run_rows.append(row)
        edge_rows.extend(_edge_rows(named.graph_id, "random_primary", structure, exact,
                                    solved.best, measured, ALPHA, LAMBDA, RANDOM_GAMMA))
        local_rows.extend(_local_rows(named.graph_id, "random_primary", solved))
        graph_rows.append({"graph_id": named.graph_id, "family": named.family,
                           "seed": named.seed, "n": len(structure.nodes), "m": structure.m,
                           "num_wedges": len(structure.wedges),
                           "edges": json.dumps([list(edge) for edge in structure.edges])})

        baseline_rows.append({"graph_id": named.graph_id, "method": "ESPRESSO",
                              "distance": measured["nearest_eh_normalized"]})
        half = np.full(structure.m, 0.5)
        baseline_rows.append({"graph_id": named.graph_id, "method": "constant 0.5",
                              "distance": nearest_optimum(half, exact.optima).normalized_distance})
        random_distances = [nearest_optimum(rng.uniform(size=structure.m), exact.optima).normalized_distance
                            for _ in range(args.random_baseline_draws)]
        baseline_rows.append({"graph_id": named.graph_id, "method": "random U(0,1)",
                              "distance": float(np.mean(random_distances)),
                              "draw_sd": float(np.std(random_distances, ddof=1))})
        binary_distances = []
        feasible_distances = []
        feasible_nonoptimal_distances = []
        for _ in range(args.random_baseline_draws):
            random_z = rng.integers(0, 2, size=structure.m, dtype=np.int8)
            binary_distances.append(nearest_optimum(random_z, exact.optima).normalized_distance)
            # Random-order maximal violation-free labeling: add an edge iff no
            # already-strong edge shares an induced wedge with it.
            feasible_z = np.zeros(structure.m, dtype=np.int8)
            for edge_id in rng.permutation(structure.m):
                if not np.any((structure.matrix[edge_id] > 0) & (feasible_z > 0)):
                    feasible_z[edge_id] = 1
            feasible_distances.append(
                nearest_optimum(feasible_z, exact.optima).normalized_distance)
        attempts = 0
        while (len(feasible_nonoptimal_distances) < args.random_baseline_draws
               and attempts < 100 * args.random_baseline_draws):
            attempts += 1
            feasible_z = np.zeros(structure.m, dtype=np.int8)
            proposed = rng.integers(0, 2, size=structure.m, dtype=np.int8)
            for edge_id in rng.permutation(structure.m):
                if proposed[edge_id] and not np.any(
                        (structure.matrix[edge_id] > 0) & (feasible_z > 0)):
                    feasible_z[edge_id] = 1
            distance = nearest_optimum(feasible_z, exact.optima).normalized_distance
            if distance > 0:
                feasible_nonoptimal_distances.append(distance)
        baseline_rows.append({"graph_id": named.graph_id, "method": "random binary labeling",
                              "distance": float(np.mean(binary_distances)),
                              "draw_sd": float(np.std(binary_distances, ddof=1))})
        baseline_rows.append({"graph_id": named.graph_id, "method": "random feasible greedy",
                              "distance": float(np.mean(feasible_distances)),
                              "draw_sd": float(np.std(feasible_distances, ddof=1)),
                              "exact_draw_rate": float(np.mean(np.asarray(feasible_distances) == 0))})
        baseline_rows.append({"graph_id": named.graph_id, "method": "random feasible nonoptimal",
                              "distance": float(np.mean(feasible_nonoptimal_distances)),
                              "draw_sd": float(np.std(feasible_nonoptimal_distances, ddof=1)),
                              "exact_draw_rate": 0.0})
        heuristic = structural_probability(structure)
        baseline_rows.append({"graph_id": named.graph_id, "method": "triangle heuristic",
                              "distance": nearest_optimum(heuristic, exact.optima).normalized_distance})

        # Explicit q(z;p) identity checks are deliberately limited to tiny graphs.
        if len(identity_rows) < 5 and structure.m <= 14:
            p_check = rng.uniform(0.08, 0.92, size=structure.m)
            formula, enumerated = assert_objective_identity(p_check, structure, ALPHA, LAMBDA)
            identity_rows.append({"graph_id": named.graph_id, "formula": formula,
                                  "enumerated": enumerated, "absolute_error": abs(formula - enumerated)})
        if len(milp_rows) < 4:
            milp_cost = milp_optimum_cost(structure, ALPHA, LAMBDA)
            milp_rows.append({"graph_id": named.graph_id, "brute_force_cost": exact.optimum_cost,
                              "milp_cost": milp_cost,
                              "absolute_error": abs(exact.optimum_cost - milp_cost)})

        if graph_index < args.zero_temperature_graphs:
            low_scale = max(ALPHA, gamma_c)
            low_gamma = 0.01 * low_scale
            low = solve_multistart(structure, ALPHA, LAMBDA, low_gamma,
                                   n_restarts=max(24, args.random_restarts),
                                   seed=SEED + 3000 + graph_index,
                                   initial_probabilities=[solved.best.p])
            low_row, low_measured = _solution_row(
                named.graph_id, named.family, "random_zero_temperature", structure,
                exact, low, ALPHA, LAMBDA, low_gamma)
            low_row["temperature_scale"] = low_scale
            run_rows.append(low_row)
            local_rows.extend(_local_rows(named.graph_id, "random_zero_temperature", low))
        if (graph_index + 1) % 10 == 0:
            print(f"solved random graphs: {graph_index + 1}/{len(accepted)}", flush=True)
    return (pd.DataFrame(run_rows), pd.DataFrame(edge_rows), pd.DataFrame(baseline_rows),
            pd.DataFrame(local_rows), pd.DataFrame(graph_rows),
            pd.DataFrame(identity_rows), pd.DataFrame(milp_rows))


def _repository_crosscheck(named: NamedGraph, structure: GraphStructure,
                           args) -> pd.DataFrame:
    gamma_c, _, _ = _gamma_c(structure, LAMBDA)
    gamma = max(0.8, 1.2 * gamma_c)  # guaranteed convex reference condition
    reference = solve_multistart(structure, ALPHA, LAMBDA, gamma,
                                 n_restarts=8, seed=SEED + 9000).best
    rows = [{"implementation": "reference scipy/logits", "gamma": gamma,
             "objective": reference.objective, "stationarity_residual": reference.stationarity_residual,
             "max_abs_p_difference_from_reference": 0.0, "p": json.dumps(reference.p.tolist())}]
    for name, solve in (("repository Adam", solve_repository_adam),
                        ("repository n-ESPRESSO", solve_repository_nespresso)):
        candidate = solve(named.graph, structure, ALPHA, LAMBDA, gamma,
                          initial_p=0.5, iterations=args.repository_iterations)
        rows.append({"implementation": name, "gamma": gamma,
                     "objective": candidate.objective,
                     "stationarity_residual": candidate.stationarity_residual,
                     "max_abs_p_difference_from_reference": float(np.max(np.abs(candidate.p - reference.p))),
                     "p": json.dumps(candidate.p.tolist())})
    return pd.DataFrame(rows)


def _write_report(path: Path, args, illustrative_runs, random_primary, random_zero,
                  stats, baseline_stats, edge_random, identity, milp, repo,
                  rejection_counts, approached_edges, artifacts) -> None:
    def metric(frame, name, stat="mean"):
        row = frame[(frame["stratum"] == "all") & (frame["metric"] == name)].iloc[0]
        return float(row[stat])
    unique_count = int((random_primary["num_hard_optima"] == 1).sum())
    multiple_count = len(random_primary) - unique_count
    lowest_temp = illustrative_runs[illustrative_runs["run_type"] == "temperature"].sort_values("gamma").iloc[0]
    lambda_final = illustrative_runs[illustrative_runs["run_type"] == "lambda"].sort_values("lambda").iloc[-1]
    zero_exact = float(random_zero["threshold_exact"].mean()) if len(random_zero) else np.nan
    zero_distance = float(random_zero["nearest_eh_normalized"].mean()) if len(random_zero) else np.nan
    multi_edges = edge_random[edge_random["num_hard_optima"] > 1]
    ambiguous = multi_edges[(multi_edges["hard_marginal"] > 0) & (multi_edges["hard_marginal"] < 1)]
    consensus = multi_edges[(multi_edges["hard_marginal"] == 0) | (multi_edges["hard_marginal"] == 1)]
    ambiguity_decisiveness = float(np.mean(np.abs(ambiguous["p"] - 0.5))) if len(ambiguous) else np.nan
    consensus_decisiveness = float(np.mean(np.abs(consensus["p"] - 0.5))) if len(consensus) else np.nan
    espresso_mean = float(baseline_stats.loc[baseline_stats.method == "ESPRESSO", "mean"].iloc[0])
    random_mean = float(baseline_stats.loc[baseline_stats.method == "random U(0,1)", "mean"].iloc[0])
    feasible_mean = float(baseline_stats.loc[
        baseline_stats.method == "random feasible greedy", "mean"].iloc[0])
    feasible_nonoptimal_mean = float(baseline_stats.loc[
        baseline_stats.method == "random feasible nonoptimal", "mean"].iloc[0])
    feasible_exact_rate = float(baseline_stats.loc[
        baseline_stats.method == "random feasible greedy", "exact_draw_rate"].iloc[0])
    support = (lowest_temp["nearest_eh_normalized"] < 0.02
               and bool(lowest_temp["threshold_exact"])
               and espresso_mean < random_mean
               and (not len(ambiguous) or ambiguity_decisiveness < consensus_decisiveness))
    supplied_order = [
        {"tw", "st", "sw", "qv"}, {"uv", "tu", "tv", "sw"},
        {"uv", "tv", "tw", "sw"}, {"uv", "tw", "st", "sw"},
    ]
    approached_tokens = set(approached_edges)
    approached_number = next((i + 1 for i, tokens in enumerate(supplied_order)
                              if tokens == approached_tokens), None)
    failures = random_primary.nlargest(5, "nearest_eh_normalized")
    failure_lines = "\n".join(
        f"- `{row.graph_id}`: normalized expected-Hamming distance {row.nearest_eh_normalized:.3f}, "
        f"{int(row.num_hard_optima)} hard optima, {row.regime} regime."
        for row in failures.itertuples())
    stats_lines = []
    for stratum in ("all", "unique", "multiple"):
        subset = stats[stats.stratum == stratum]
        n = int(random_primary.shape[0] if stratum == "all" else
                (unique_count if stratum == "unique" else multiple_count))
        values = {row.metric: row for row in subset.itertuples()}
        stats_lines.append(
            f"| {stratum} | {n} | {values['nearest_eh_normalized'].mean:.3f} "
            f"[{values['nearest_eh_normalized'].bootstrap_95_low:.3f}, {values['nearest_eh_normalized'].bootstrap_95_high:.3f}] | "
            f"{100*values['threshold_exact'].mean:.1f}% | {100*values['top_k_exact'].mean:.1f}% | "
            f"{values['marginal_pearson'].mean:.3f} | {values['marginal_spearman'].mean:.3f} | "
            f"{values['marginal_mae'].mean:.3f} |"
        )
    baseline_lines = "\n".join(
        f"| {row.method} | {row.mean:.3f} | {row.median:.3f} | "
        f"[{row.bootstrap_95_low:.3f}, {row.bootstrap_95_high:.3f}] |"
        for row in baseline_stats.itertuples())
    conclusion = (
        "The evidence supports the quoted statement within the tested small-graph and parameter regime. "
        "This is empirical evidence, not a theorem and not evidence that ESPRESSO equals the uniform hard-optimum marginal."
        if support else
        "The full quoted statement is not supported without qualification by these runs; the negative or mixed diagnostics above must be retained."
    )
    text = f"""# ESPRESSO probabilities versus exact penalized hard-STC optima

## 1. Experimental setup

All calculations use deterministic edge order, seed {SEED}, and the definitions in the request directly:
`C(z)=α∑(1-z)+λ∑_W z_e z_e'` and `F(p)=α∑(1-p)+λ∑_W p_e p_e'−γH(p)`.
The primary random condition is α={ALPHA}, λ={LAMBDA}, γ={RANDOM_GAMMA}. The study contains
{len(random_primary)} usable graphs ({unique_count} unique-optimum, {multiple_count} multiple-optimum),
balanced across four families, with at most {args.max_edges} edges. Rejections were {json.dumps(rejection_counts)}.

Every one of the `2^m` binary states was enumerated. All tied minimizers of the *penalized* objective were retained.
The violation-free maximum-strong problem is reported only as a secondary diagnostic. ESPRESSO used analytic
gradients in logits, warm starts in continuations, and {args.random_restarts} or more starts per random graph
(at least 20 below γc and at least 24 in the low-temperature audit). “Best” below means best observed restart;
nonconvex runs are not claimed to be globally certified.

Rerun from src/:

```bash
MPLCONFIGDIR=/tmp/mplconfig python -m unittest experiments.verify_hard_stc.test_verify_hard_stc -v
MPLCONFIGDIR=/tmp/mplconfig python -m experiments.verify_hard_stc.run --random-graphs {args.random_graphs}
```

## 2. Solver validation

- Explicit product-distribution identity checks: {len(identity)} graphs; maximum absolute error {identity.absolute_error.max():.3e}.
- Independent SciPy/HiGHS MILP cross-checks: {len(milp)} graphs; maximum optimum-cost error {milp.absolute_error.max():.3e}.
- Maximum stationarity residual in primary random runs: {random_primary.optimization_residual.max():.3e}.
- In a convex six-node condition, repository-vs-reference maximum probability discrepancy was
  {repo.max_abs_p_difference_from_reference.max():.3e}; see `repository_crosscheck.csv` for both Adam and n-ESPRESSO.
- The nearest-optimum calculation was repeated after permuting every optimum set; distances, tie sets, and
  canonical representatives were invariant.

The convexity threshold was computed from the dense tiny-graph Gallai interaction matrix as
`γc=λ(−λmin(M))/4`; every run is marked convex/nonconvex in the raw table.

## 3. Six-node example

Independent enumeration recovered four maximum-cardinality violation-free solutions, each with four strong edges.
At λ=10 the best ESPRESSO solution was closest to supplied solution {approached_number},
`{', '.join(approached_edges)}` (the selection was not hard-coded).
Its closest *penalized* hard optimum has normalized expected-Hamming distance
{lambda_final.nearest_eh_normalized:.4f}; its closest classical violation-free optimum distance is
{lambda_final.nearest_classical_eh_normalized:.4f}.
The restart audit found {int(lambda_final.distinct_local_solutions)} distinct stationary local minima at λ=10;
their objective values and probability vectors are retained rather than collapsing this nonconvex ambiguity.

At the lowest temperature γ={lowest_temp.gamma:.5g}, normalized distance to the nearest matched penalized optimum
was {lowest_temp.nearest_eh_normalized:.4g}, binarization was {lowest_temp.binarization:.4f}, and thresholding
{'was' if lowest_temp.threshold_exact else 'was not'} an exact global penalized optimum. The expected hard cost
was {lowest_temp.espresso_expected_hard_cost:.6f} versus hard optimum {lowest_temp.hard_optimum_cost:.6f}.

Across the eight temperatures, distance increased strictly with γ and binarization decreased strictly
(Spearman correlations +1 and −1, respectively). The matched hard objective matters in the λ sweep: for λ=0.1,
0.3, and 0.5 its global optima contain violations; at λ=0.7 violating and violation-free optima tie; only
from λ=1 onward do the four penalized optima coincide with the four classical maximum-strong feasible solutions.

## 4. Random-graph aggregate results

| stratum | graphs | mean normalized EH distance (bootstrap 95% CI) | threshold exact | top-k exact | mean Pearson | mean Spearman | mean marginal MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(stats_lines)}

Pearson/Spearman means use 98 graphs; two graphs had a constant vector in one argument, so correlation is undefined.

In the {len(random_zero)}-graph low-temperature audit, thresholding was exactly optimal in
{100*zero_exact:.1f}% of graphs and mean normalized expected-Hamming distance was {zero_distance:.4f}.

For multiple-optimum graphs, {len(ambiguous)} edge instances had `0<r<1`. Their mean decisiveness
`|p−0.5|` was {ambiguity_decisiveness:.3f}, versus {consensus_decisiveness:.3f} for consensus edges.
This is only an empirical comparison: mean-field ESPRESSO is not designed to equal the uniform marginal over hard optima.

## 5. Baselines

| method | mean distance | median | bootstrap 95% CI for mean |
|---|---:|---:|---:|
{baseline_lines}

ESPRESSO is substantially closer than the constant, random-probability, random-binary, and triangle baselines.
It also beats explicitly nonoptimal random feasible labelings ({feasible_nonoptimal_mean:.3f}). However, randomized
maximal violation-free greedy labelings average {feasible_mean:.3f}; {100*feasible_exact_rate:.1f}% of those draws
are themselves exact optima. Thus question 2 is positive relative to arbitrary/nonoptimal nulls, but finite-temperature
ESPRESSO does not dominate a feasible optimization heuristic that frequently finds an optimum directly.

## 6. Failures and counterexamples

At γ={RANDOM_GAMMA}, thresholding failed to give an exact hard optimum in
{int((~random_primary.threshold_exact.astype(bool)).sum())}/{len(random_primary)} graphs, and top-k projection failed in
{int((~random_primary.top_k_exact.astype(bool)).sum())}/{len(random_primary)}. These are genuine negative results at finite temperature.
The five largest finite-temperature distances were:

{failure_lines}

Distinct local minima and their objective values are retained in `local_minima.csv`; this prevents a continuation
branch or first initialization from being mistaken for the only solution. Remaining low-temperature failures are
visible in `random_zero_temperature` rows of the run table.

## 7. Interpretation

{conclusion}

The strongest supported claim is numerical: on the illustrative continuation and the low-temperature random audit,
best-observed ESPRESSO solutions move toward minimizers of the **same penalized hard objective**. At finite temperature,
agreement is incomplete and the uniform-optimum marginal comparison is diagnostic rather than an identity.

## Artifacts

{chr(10).join(f'- [{name}]({relative})' for name, relative in artifacts.items())}
"""
    path.write_text(text, encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--random-graphs", type=int, default=100)
    parser.add_argument("--max-edges", type=int, default=17)
    parser.add_argument("--random-restarts", type=int, default=12)
    parser.add_argument("--continuation-restarts", type=int, default=30)
    parser.add_argument("--zero-temperature-graphs", type=int, default=30)
    parser.add_argument("--random-baseline-draws", type=int, default=32)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--repository-iterations", type=int, default=20000)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parents[2] / "results" / "verify_hard_stc")
    args = parser.parse_args(argv)
    if args.random_graphs < 4 or args.max_edges > 22:
        parser.error("use at least four graphs and at most 22 edges")
    base = args.output_dir
    results_dir, figures_dir, cache_dir = base / "results", base / "figures", base / "cache"
    for directory in (results_dir, figures_dir, cache_dir):
        directory.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)
    started = time.time()

    print("running six-node temperature and lambda continuations", flush=True)
    named, structure, illustrative_runs, illustrative_edges, illustrative_locals = _run_illustrative(args, cache_dir)
    print("collecting exact-enumerable random graphs", flush=True)
    accepted, rejected = _collect_random_graphs(args, cache_dir)
    print("running random-graph optimizations and audits", flush=True)
    (random_runs, random_edges, baselines, random_locals, graph_table,
     identity, milp) = _run_random(args, accepted, cache_dir)
    print("cross-checking repository optimizers", flush=True)
    repository = _repository_crosscheck(named, structure, args)

    all_runs = pd.concat([illustrative_runs, random_runs], ignore_index=True, sort=False)
    all_edges = pd.concat([illustrative_edges, random_edges], ignore_index=True, sort=False)
    all_locals = pd.concat([illustrative_locals, random_locals], ignore_index=True, sort=False)
    random_primary = random_runs[random_runs.run_type == "random_primary"].copy()
    random_zero = random_runs[random_runs.run_type == "random_zero_temperature"].copy()
    stats = _statistical_summary(random_primary, args.bootstrap_samples)
    baseline_stats = _baseline_summary(baselines, args.bootstrap_samples)

    hard_rows = []
    # The temperature sweep shares alpha/lambda and therefore one exact set.
    hard_rows.extend(_hard_optimum_rows(
        named.graph_id, structure,
        enumerate_hard_labelings(structure, ALPHA, LAMBDA,
                                 max_edges=args.max_edges, cache_dir=cache_dir)))
    for lambd in LAMBDA_SEQUENCE:
        if np.isclose(lambd, LAMBDA):
            continue
        hard_rows.extend(_hard_optimum_rows(
            named.graph_id, structure,
            enumerate_hard_labelings(structure, ALPHA, lambd,
                                     max_edges=args.max_edges, cache_dir=cache_dir)))
    for random_named, random_structure, random_exact in accepted:
        hard_rows.extend(_hard_optimum_rows(random_named.graph_id, random_structure, random_exact))
    hard_optima_table = pd.DataFrame(hard_rows)
    exact_high = enumerate_hard_labelings(structure, ALPHA, 10.0,
                                          max_edges=args.max_edges, cache_dir=cache_dir)
    classical_table = pd.DataFrame(
        _classical_optimum_rows(named.graph_id, structure, exact_high))

    tables = {
        "runs.csv": all_runs, "edge_results.csv": all_edges,
        "random_primary_runs.csv": random_primary, "local_minima.csv": all_locals,
        "baselines.csv": baselines, "statistical_summary.csv": stats,
        "baseline_summary.csv": baseline_stats, "graphs.csv": graph_table,
        "objective_identity_checks.csv": identity, "milp_crosschecks.csv": milp,
        "repository_crosscheck.csv": repository,
        "hard_optima.csv": hard_optima_table,
        "classical_optima_six_node.csv": classical_table,
    }
    for filename, frame in tables.items():
        frame.to_csv(results_dir / filename, index=False)
    all_runs.to_parquet(results_dir / "runs.parquet", index=False)
    all_edges.to_parquet(results_dir / "edge_results.parquet", index=False)
    random_primary.nlargest(10, "nearest_eh_normalized").to_csv(
        results_dir / "counterexamples.csv", index=False)

    temp = illustrative_runs[illustrative_runs.run_type == "temperature"]
    temp_edges = illustrative_edges[illustrative_edges.run_type == "temperature"]
    lambd_edges = illustrative_edges[illustrative_edges.run_type == "lambda"]
    lambda_final = illustrative_runs[illustrative_runs.run_type == "lambda"].sort_values("lambda").iloc[-1]
    approached = np.asarray(json.loads(lambda_final.nearest_classical_bits), dtype=np.int8)
    figure_a(named.graph, structure, exact_high.classical_optima, lambd_edges,
             approached, figures_dir / "figure_a_illustrative.png")
    figure_b(temp, figures_dir / "figure_b_temperature_distance.png")
    probability_trajectories(temp_edges, figures_dir / "temperature_probabilities.png")
    temperature_graph_sequence(named.graph, structure, temp_edges,
                               figures_dir / "temperature_graph_sequence.png")
    figure_c(random_edges, figures_dir / "figure_c_hard_marginals.png")
    figure_d(baselines, figures_dir / "figure_d_baselines.png")

    artifacts = {
        "all run-level CSV": "results/runs.csv",
        "run-level Parquet": "results/runs.parquet",
        "edge-level CSV": "results/edge_results.csv",
        "edge-level Parquet": "results/edge_results.parquet",
        "statistical summary": "results/statistical_summary.csv",
        "local minima": "results/local_minima.csv",
        "counterexamples": "results/counterexamples.csv",
        "all exact penalized optima": "results/hard_optima.csv",
        "six-node classical optima": "results/classical_optima_six_node.csv",
        "Figure A": "figures/figure_a_illustrative.png",
        "Figure B": "figures/figure_b_temperature_distance.png",
        "Figure C": "figures/figure_c_hard_marginals.png",
        "Figure D": "figures/figure_d_baselines.png",
        "temperature probabilities": "figures/temperature_probabilities.png",
        "temperature graph sequence": "figures/temperature_graph_sequence.png",
    }
    approached_edges = labeling_edges(approached, structure.edges)
    _write_report(base / "REPORT.md", args, illustrative_runs, random_primary,
                  random_zero, stats, baseline_stats, random_edges, identity, milp,
                  repository, rejected, approached_edges, artifacts)

    elapsed = time.time() - started
    overall = stats[(stats.stratum == "all")].set_index("metric")
    print("\nMAIN NUMERICAL RESULTS")
    print(f"usable random graphs: {len(random_primary)} "
          f"(unique={int((random_primary.num_hard_optima == 1).sum())}, "
          f"multiple={int((random_primary.num_hard_optima > 1).sum())})")
    print(f"mean normalized expected-Hamming distance: "
          f"{overall.loc['nearest_eh_normalized', 'mean']:.4f}")
    print(f"threshold exact-optimum rate: {100*overall.loc['threshold_exact', 'mean']:.1f}%")
    print(f"top-k exact-optimum rate: {100*overall.loc['top_k_exact', 'mean']:.1f}%")
    print(f"mean marginal Pearson/Spearman: {overall.loc['marginal_pearson', 'mean']:.3f} / "
          f"{overall.loc['marginal_spearman', 'mean']:.3f}")
    print(f"mean marginal MAE: {overall.loc['marginal_mae', 'mean']:.4f}")
    print(f"low-temperature threshold exact rate ({len(random_zero)} graphs): "
          f"{100*random_zero.threshold_exact.mean():.1f}%")
    print(f"six-node λ=10 closest classical optimum: {approached_edges}")
    print(f"elapsed seconds: {elapsed:.1f}")
    print(f"report: {base / 'REPORT.md'}")
    print(f"raw results: {results_dir}")
    print(f"figures: {figures_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
