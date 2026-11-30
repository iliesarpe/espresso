#!/usr/bin/env python3
"""Exact Gibbs-marginal validation of the ESPRESSO mean-field probabilities."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import pearsonr, spearmanr

from common import chiba_nishizeki_csr
from transition_experiment import (cycle_graph, graph_from_edges,
                                   load_nespresso_class, pa_graph)
from wedge_interaction import compute_wedge_spectrum, prepare_wedge_interaction


FULL_TAUS = np.asarray([0.25, 0.50, 0.75, 0.90, 1.00,
                        1.10, 1.25, 1.50, 2.00, 4.00])
QUICK_TAUS = np.asarray([0.50, 1.00, 2.00])


def interaction_pairs(interaction):
    row, column = interaction.matrix.nonzero()
    keep = row < column
    return row[keep].astype(np.int64), column[keep].astype(np.int64)


def exact_gibbs_marginals(interaction, alpha, lambd, gammas,
                          chunk_size=1 << 16, pair_moments=True):
    """Enumerate all binary states in chunks and return exact Gibbs moments."""
    m = interaction.matrix.shape[0]
    if m > 62:
        raise ValueError("uint64 state enumeration supports at most 62 edges")
    gammas = np.asarray(gammas, dtype=float)
    if np.any(gammas <= 0):
        raise ValueError("all gamma values must be positive")
    wedge_left, wedge_right = interaction_pairs(interaction)
    num_temperatures = len(gammas)
    log_scale = np.full(num_temperatures, -np.inf)
    partition_scaled = np.zeros(num_temperatures)
    marginal_scaled = np.zeros((num_temperatures, m))
    pair_scaled = np.zeros((num_temperatures, len(wedge_left)))
    bit_positions = np.arange(m, dtype=np.uint64)
    num_states = 1 << m

    for start in range(0, num_states, chunk_size):
        stop = min(start + chunk_size, num_states)
        states = np.arange(start, stop, dtype=np.uint64)
        bits = ((states[:, None] >> bit_positions) & 1).astype(np.float64)
        weak_count = m - bits.sum(axis=1)
        wedge_violations = np.sum(
            bits[:, wedge_left] * bits[:, wedge_right], axis=1)
        cost = alpha * weak_count + lambd * wedge_violations
        pair_bits = (bits[:, wedge_left] * bits[:, wedge_right]
                     if pair_moments and len(wedge_left) else None)
        for temperature_index, gamma in enumerate(gammas):
            log_weights = -cost / gamma
            chunk_scale = float(log_weights.max())
            new_scale = max(log_scale[temperature_index], chunk_scale)
            old_factor = (0.0 if not np.isfinite(log_scale[temperature_index])
                          else math.exp(log_scale[temperature_index] - new_scale))
            weights = np.exp(log_weights - new_scale)
            partition_scaled[temperature_index] = (
                partition_scaled[temperature_index] * old_factor + weights.sum())
            marginal_scaled[temperature_index] = (
                marginal_scaled[temperature_index] * old_factor + bits.T @ weights)
            if pair_bits is not None:
                pair_scaled[temperature_index] = (
                    pair_scaled[temperature_index] * old_factor +
                    pair_bits.T @ weights)
            log_scale[temperature_index] = new_scale

    marginals = marginal_scaled / partition_scaled[:, None]
    pair_expectations = (pair_scaled / partition_scaled[:, None]
                         if len(wedge_left) else pair_scaled)
    log_partition = log_scale + np.log(partition_scaled)
    covariance = (pair_expectations -
                  marginals[:, wedge_left] * marginals[:, wedge_right]
                  if len(wedge_left) else pair_expectations)
    return {
        "marginals": marginals, "log_partition": log_partition,
        "wedge_covariance": covariance,
        "wedge_left": wedge_left, "wedge_right": wedge_right,
        "num_states": num_states,
    }


def sample_fixed_edge_graph(n, m, rng, weights=None):
    possible = [(u, v) for u in range(n) for v in range(u + 1, n)]
    probabilities = None
    if weights is not None:
        probabilities = np.asarray(weights, float)
        probabilities /= probabilities.sum()
    chosen = rng.choice(len(possible), size=m, replace=False, p=probabilities)
    return graph_from_edges(n, (possible[index] for index in chosen))


def small_graph_suite(mode, base_seed):
    """Diverse small graphs with 6--20 edges; full mode contains 100 graphs."""
    if mode == "quick":
        yield {"graph_id": "cycle_10", "graph_family": "even_cycle",
               "seed": base_seed}, cycle_graph(10)
        rng = np.random.default_rng(base_seed)
        yield {"graph_id": f"er_small_s{base_seed}", "graph_family": "er",
               "seed": base_seed}, sample_fixed_edge_graph(10, 15, rng)
        yield {"graph_id": f"ba_small_s{base_seed}", "graph_family": "ba",
               "seed": base_seed}, pa_graph(9, 2, base_seed)
        yield {"graph_id": f"rgg_small_s{base_seed}", "graph_family": "rgg",
               "seed": base_seed}, fixed_edge_rgg(10, 15, base_seed)
        return

    for n in range(6, 22, 2):
        yield {"graph_id": f"cycle_{n}", "graph_family": "even_cycle",
               "seed": base_seed}, cycle_graph(n)
    for index in range(23):
        seed = base_seed + index
        target_m = 10 + index % 11
        rng = np.random.default_rng(seed)
        yield {"graph_id": f"er_small_m{target_m}_s{seed}",
               "graph_family": "er", "seed": seed}, sample_fixed_edge_graph(
                   12, target_m, rng)
        block_weights = [4.0 if (u < 6) == (v < 6) else 1.0
                         for u in range(12) for v in range(u + 1, 12)]
        yield {"graph_id": f"sbm_small_m{target_m}_s{seed}",
               "graph_family": "sbm", "seed": seed}, sample_fixed_edge_graph(
                   12, target_m, np.random.default_rng(seed + 10_000),
                   block_weights)
        ba_n = 8 + index % 4
        yield {"graph_id": f"ba_small_n{ba_n}_s{seed}",
               "graph_family": "ba", "seed": seed}, pa_graph(ba_n, 2, seed)
        yield {"graph_id": f"rgg_small_m{target_m}_s{seed}",
               "graph_family": "rgg", "seed": seed}, fixed_edge_rgg(
                   12, target_m, seed + 20_000)


def fixed_edge_rgg(n, m, seed):
    """Toroidal geometric graph using the m shortest periodic distances."""
    points = np.random.default_rng(seed).random((n, 2))
    candidates = []
    for u in range(n):
        for v in range(u + 1, n):
            delta = np.abs(points[u] - points[v])
            delta = np.minimum(delta, 1.0 - delta)
            candidates.append((float(delta @ delta), u, v))
    candidates.sort()
    return graph_from_edges(n, ((u, v) for _, u, v in candidates[:m]))


def mean_field_solution(graph, interaction, spectrum, alpha, lambd, gamma,
                        args, condition_seed):
    NESpressoNL = load_nespresso_class()
    optimizer = NESpressoNL(
        csr=graph, alpha=alpha, lambd=lambd, gamma_override=gamma,
        p0val=0.5, err_acc=args.tolerance, max_iter=args.max_iterations,
        triangle_arrays=(interaction.triangle_e1, interaction.triangle_e2,
                         interaction.triangle_e3))
    direction = spectrum.v_min / max(np.max(np.abs(spectrum.v_min)), 1e-15)
    epsilon = 1e-3
    starts = [
        ("constant_005", np.full(graph["m"], 0.05)),
        ("constant_050", np.full(graph["m"], 0.50)),
        ("constant_095", np.full(graph["m"], 0.95)),
        ("spectral_plus", np.clip(0.5 + epsilon * direction, 1e-9, 1 - 1e-9)),
        ("spectral_minus", np.clip(0.5 - epsilon * direction, 1e-9, 1 - 1e-9)),
    ]
    random_starts = 1 if args.mode == "quick" else 5
    for index in range(random_starts):
        rng = np.random.default_rng(condition_seed + 1009 * index)
        starts.append((f"random_{index}", rng.uniform(0.02, 0.98, graph["m"])))
    solutions = []
    for name, initial in starts:
        optimizer.gamma = gamma
        optimizer.L = gamma + lambd * interaction.wmax / 4.0
        _, probabilities, history = optimizer.optimize(
            verbose=False, initial_p=initial)
        solutions.append({
            "initialization": name, "p": probabilities.copy(),
            "objective": float(history[-1]),
            "converged": bool(optimizer.last_converged),
            "iterations": int(optimizer.last_iterations),
            "residual": float(optimizer.last_residual),
        })
    converged = [solution for solution in solutions if solution["converged"]]
    candidates = converged or solutions
    best = min(candidates, key=lambda solution: solution["objective"])
    best["num_starts"] = len(solutions)
    best["num_converged_starts"] = len(converged)
    best["objective_spread"] = float(
        max(solution["objective"] for solution in solutions) -
        min(solution["objective"] for solution in solutions))
    return best


def safe_correlations(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    scale_x = max(1.0, float(np.max(np.abs(x)))) if len(x) else 1.0
    scale_y = max(1.0, float(np.max(np.abs(y)))) if len(y) else 1.0
    if (len(x) < 3 or np.ptp(x) <= 1e-12 * scale_x or
            np.ptp(y) <= 1e-12 * scale_y):
        return float("nan"), float("nan")
    return float(pearsonr(x, y).statistic), float(spearmanr(x, y).statistic)


def run(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / "cache"
    edge_path = output_dir / "gibbs_marginal_edges.csv"
    condition_path = output_dir / "gibbs_marginal_conditions.csv"
    existing_edges = (pd.read_csv(edge_path) if edge_path.exists() and
                      not args.overwrite else pd.DataFrame())
    existing_conditions = (pd.read_csv(condition_path)
                           if condition_path.exists() and not args.overwrite
                           else pd.DataFrame())
    if not existing_edges.empty:
        existing_edges = existing_edges.drop_duplicates(
            ["graph_id", "tau", "edge_id"], keep="last")
    if not existing_conditions.empty:
        existing_conditions = existing_conditions.drop_duplicates(
            ["graph_id", "tau"], keep="last")
    completed = set(existing_conditions["graph_id"]) if not existing_conditions.empty else set()
    edge_frames = [existing_edges] if not existing_edges.empty else []
    condition_frames = [existing_conditions] if not existing_conditions.empty else []
    taus = QUICK_TAUS if args.mode == "quick" else FULL_TAUS

    for graph_index, (metadata, graph) in enumerate(
            small_graph_suite(args.mode, args.seed)):
        if metadata["graph_id"] in completed:
            print(f"[resume] {metadata['graph_id']}")
            continue
        if graph["m"] > args.max_edges:
            raise AssertionError(f"{metadata['graph_id']}: m={graph['m']} exceeds limit")
        interaction = prepare_wedge_interaction(
            graph, chiba_nishizeki_csr, cache_dir=cache_dir)
        if interaction.matrix.nnz == 0:
            raise AssertionError(f"{metadata['graph_id']}: graph has no open wedges")
        spectrum = compute_wedge_spectrum(interaction, cache_dir=cache_dir)
        gamma_c = -args.lambd * spectrum.lambda_min / 4.0
        if gamma_c <= 0:
            raise AssertionError(f"{metadata['graph_id']}: invalid gamma_c")
        gammas = taus * gamma_c
        exact = exact_gibbs_marginals(
            interaction, args.alpha, args.lambd, gammas,
            chunk_size=args.chunk_size)
        wedge_left, wedge_right = interaction_pairs(interaction)
        graph_edge_rows, graph_condition_rows = [], []
        for temperature_index, (tau, gamma) in enumerate(zip(taus, gammas)):
            mean_field = mean_field_solution(
                graph, interaction, spectrum, args.alpha, args.lambd,
                float(gamma), args,
                args.seed + 1_000_003 * graph_index + temperature_index * 10_007)
            p = mean_field["p"]
            mu = exact["marginals"][temperature_index]
            error = np.abs(p - mu)
            entropy_p = -(xlogy(p, p) + xlogy(1 - p, 1 - p))
            entropy_mu = -(xlogy(mu, mu) + xlogy(1 - mu, 1 - mu))
            pearson, spearman = safe_correlations(p, mu)
            expected_cost = (args.alpha * np.sum(1 - p) +
                             args.lambd * np.sum(p[wedge_left] * p[wedge_right]))
            expected_log_q = np.sum(xlogy(p, p) + xlogy(1 - p, 1 - p))
            kl = (expected_log_q + expected_cost / gamma +
                  exact["log_partition"][temperature_index])
            if kl < -1e-7:
                raise AssertionError(f"negative KL from enumeration: {kl}")
            covariance = exact["wedge_covariance"][temperature_index]
            graph_condition_rows.append({
                **metadata, "n": graph["n"], "m": graph["m"],
                "num_states": exact["num_states"],
                "num_wedges": interaction.num_wedges,
                "lambda_min_M": spectrum.lambda_min,
                "gamma_c_minus": gamma_c, "alpha": args.alpha,
                "lambda": args.lambd, "tau": tau, "gamma": gamma,
                "regime": "convex" if tau >= 1 else "nonconvex",
                "mae_marginal": float(error.mean()),
                "rmse_marginal": float(np.sqrt(np.mean((p - mu) ** 2))),
                "max_error_marginal": float(error.max()),
                "Pearson_p_mu": pearson, "Spearman_p_mu": spearman,
                "mae_entropy": float(np.mean(np.abs(entropy_p - entropy_mu))),
                "mean_entropy_p": float(entropy_p.mean()),
                "mean_entropy_mu": float(entropy_mu.mean()),
                "KL_q_pi": float(max(0.0, kl)),
                "mean_abs_wedge_covariance": float(np.mean(np.abs(covariance))),
                "best_initialization": mean_field["initialization"],
                "best_objective": mean_field["objective"],
                "best_converged": mean_field["converged"],
                "best_iterations": mean_field["iterations"],
                "best_residual": mean_field["residual"],
                "num_starts": mean_field["num_starts"],
                "num_converged_starts": mean_field["num_converged_starts"],
                "objective_spread": mean_field["objective_spread"],
            })
            for edge_id in range(graph["m"]):
                graph_edge_rows.append({
                    "graph_id": metadata["graph_id"],
                    "graph_family": metadata["graph_family"],
                    "seed": metadata["seed"], "n": graph["n"], "m": graph["m"],
                    "edge_id": edge_id, "u": int(graph["u"][edge_id]),
                    "v": int(graph["v"][edge_id]), "tau": tau,
                    "gamma": gamma, "regime": "convex" if tau >= 1 else "nonconvex",
                    "p_mean_field": p[edge_id], "mu_exact": mu[edge_id],
                    "abs_error": error[edge_id],
                    "entropy_p": entropy_p[edge_id],
                    "entropy_mu": entropy_mu[edge_id],
                    "abs_entropy_error": abs(entropy_p[edge_id] - entropy_mu[edge_id]),
                })
        edge_frames.append(pd.DataFrame(graph_edge_rows))
        condition_frames.append(pd.DataFrame(graph_condition_rows))
        pd.concat(edge_frames, ignore_index=True).drop_duplicates(
            ["graph_id", "tau", "edge_id"], keep="last").to_csv(
                edge_path, index=False)
        pd.concat(condition_frames, ignore_index=True).drop_duplicates(
            ["graph_id", "tau"], keep="last").to_csv(condition_path, index=False)
        print(f"[saved] {metadata['graph_id']}: m={graph['m']}, "
              f"states={exact['num_states']:,}", flush=True)


def analyze(args):
    output_dir = Path(args.output_dir)
    edge_path = output_dir / "gibbs_marginal_edges.csv"
    condition_path = output_dir / "gibbs_marginal_conditions.csv"
    edges = pd.read_csv(edge_path).drop_duplicates(
        ["graph_id", "tau", "edge_id"], keep="last")
    conditions = pd.read_csv(condition_path).drop_duplicates(
        ["graph_id", "tau"], keep="last")
    # Persist the canonical long tables so every downstream figure sees exactly
    # one record per graph/temperature/edge, including after interrupted resumes.
    edges.to_csv(edge_path, index=False)
    conditions.to_csv(condition_path, index=False)
    summary_rows = []
    family_order = list(dict.fromkeys(list(conditions["graph_family"]) + ["all"]))
    for family in family_order:
        family_conditions = (conditions if family == "all" else
                             conditions[conditions["graph_family"] == family])
        family_edges = (edges if family == "all" else
                        edges[edges["graph_family"] == family])
        for regime in ("nonconvex", "convex"):
            condition_group = family_conditions[family_conditions["regime"] == regime]
            edge_group = family_edges[family_edges["regime"] == regime]
            pearson, spearman = safe_correlations(
                edge_group["p_mean_field"], edge_group["mu_exact"])
            entropy_pearson, entropy_spearman = safe_correlations(
                edge_group["entropy_p"], edge_group["entropy_mu"])
            summary_rows.append({
                "graph_family": family, "regime": regime,
                "num_graphs": int(condition_group["graph_id"].nunique()),
                "num_conditions": int(len(condition_group)),
                "num_edge_comparisons": int(len(edge_group)),
                "pooled_MAE": float(edge_group["abs_error"].mean()),
                "median_graph_MAE": float(condition_group["mae_marginal"].median()),
                "pooled_max_error": float(edge_group["abs_error"].max()),
                "pooled_Pearson": pearson, "pooled_Spearman": spearman,
                "median_graph_Spearman": float(condition_group["Spearman_p_mu"].median()),
                "pooled_entropy_MAE": float(edge_group["abs_entropy_error"].mean()),
                "entropy_Pearson": entropy_pearson,
                "entropy_Spearman": entropy_spearman,
                "median_KL_q_pi": float(condition_group["KL_q_pi"].median()),
                "median_abs_wedge_covariance": float(
                    condition_group["mean_abs_wedge_covariance"].median()),
            })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "gibbs_marginal_summary.csv", index=False)
    temperature = conditions.groupby(["graph_family", "tau"], as_index=False).agg(
        num_graphs=("graph_id", "nunique"),
        mean_MAE=("mae_marginal", "mean"),
        median_MAE=("mae_marginal", "median"),
        mean_entropy_MAE=("mae_entropy", "mean"),
        median_KL=("KL_q_pi", "median"),
        mean_abs_wedge_covariance=("mean_abs_wedge_covariance", "mean"),
    )
    temperature.to_csv(output_dir / "gibbs_marginal_by_temperature.csv", index=False)
    write_latex_table(summary, output_dir / "gibbs_marginal_summary.tex")


def write_latex_table(summary, path):
    labels = {"even_cycle": "Even cycle", "er": "ER", "sbm": "SBM",
              "ba": "BA", "rgg": "RGG", "all": "All"}
    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Exact Gibbs-marginal validation of ESPRESSO.}",
        r"\label{tab:gibbs-marginals}",
        r"\begin{tabular}{llrrrr}", r"\toprule",
        r"Family & Regime & Graphs & MAE & Spearman & Entropy MAE \\",
        r"\midrule",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"{labels.get(row['graph_family'], row['graph_family'])} & "
            f"{row['regime']} & {int(row['num_graphs'])} & "
            f"{row['pooled_MAE']:.3f} & {row['pooled_Spearman']:.3f} & "
            f"{row['pooled_entropy_MAE']:.3f}" + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    path.write_text("\n".join(lines) + "\n")


def plot(args):
    import plot_gibbs_marginals
    output_dir = Path(args.output_dir)
    plot_gibbs_marginals.main([
        "--edges", str(output_dir / "gibbs_marginal_edges.csv"),
        "--conditions", str(output_dir / "gibbs_marginal_conditions.csv"),
        "--temperature", str(output_dir / "gibbs_marginal_by_temperature.csv"),
        "--scatter-output", str(output_dir / "gibbs_marginal_validation.pdf"),
        "--temperature-output", str(output_dir / "gibbs_error_vs_temperature.pdf"),
    ])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--stage", choices=("run", "analyze", "plot", "all"),
                        default="all")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--lambd", type=float, default=1.0)
    parser.add_argument("--max-edges", type=int, default=20)
    parser.add_argument("--chunk-size", type=int, default=1 << 16)
    parser.add_argument("--max-iterations", type=int, default=5000)
    parser.add_argument("--tolerance", type=float, default=1e-10)
    parser.add_argument("--seed", type=int, default=130)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--output-dir", default=str(
        Path(__file__).parent / "results" / "gibbs_marginals"))
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.stage in {"run", "all"}:
        run(args)
    if args.stage in {"analyze", "all"}:
        analyze(args)
    if args.stage in {"plot", "all"}:
        plot(args)
    print(f"Gibbs-marginal outputs: {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()
