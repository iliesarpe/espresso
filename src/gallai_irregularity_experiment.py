"""Degree-preserving regular-to-irregular Gallai transition experiment.

Starting graphs are connected, simple, triangle-free k-regular bipartite
graphs.  A cumulative sequence of unbiased valid 2-edge swaps preserves every
original degree while allowing triangles.  Hence

    d_Gamma(uv) = 2 (k - 1 - t(uv))

and all Gallai-degree irregularity is attributable to heterogeneous triangle
participation.  ESPRESSO is run with lambda=1 (configurable) and the balanced
field alpha=lambda*mean(d_Gamma)/2.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

import transition_experiment as transition
from common import chiba_nishizeki_csr
from wedge_interaction import compute_wedge_spectrum, prepare_wedge_interaction


SWAP_FRACTIONS = np.asarray([0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8])
EXTRA_COLUMNS = [
    "regular_degree", "swap_fraction", "target_swaps", "successful_swaps",
    "actual_swaps_per_edge", "num_triangles", "mean_triangle_participation",
    "std_triangle_participation", "mean_gallai_degree", "std_gallai_degree",
    "gallai_irregularity", "gallai_degree_cv",
]


def is_connected(g):
    if g["n"] == 0:
        return True
    seen = np.zeros(g["n"], dtype=bool)
    stack = [0]
    seen[0] = True
    while stack:
        node = stack.pop()
        for nbr in g["nbr_node"][g["nbr_ptr"][node]:g["nbr_ptr"][node + 1]]:
            nbr = int(nbr)
            if not seen[nbr]:
                seen[nbr] = True
                stack.append(nbr)
    return bool(seen.all())


def triangle_free_regular_graph(n, k, seed, max_attempts=200):
    """Union of k edge-disjoint random perfect bipartite matchings."""
    if n % 2 or k < 2 or k >= n // 2:
        raise ValueError("need even n and 2 <= k < n/2")
    half = n // 2
    for graph_attempt in range(max_attempts):
        rng = np.random.default_rng(seed + 104729 * graph_attempt)
        edges = set()
        valid = True
        for _ in range(k):
            for _matching_attempt in range(2000):
                permutation = rng.permutation(half)
                matching = {(left, half + int(permutation[left]))
                            for left in range(half)}
                if not (matching & edges):
                    edges.update(matching)
                    break
            else:
                valid = False
                break
        if not valid:
            continue
        graph = transition.graph_from_edges(n, edges)
        if np.all(graph["deg"] == k) and is_connected(graph):
            return graph
    raise RuntimeError(f"could not generate connected triangle-free {k}-regular graph")


def edge_set_from_graph(g):
    return {tuple(sorted((int(a), int(b)))) for a, b in zip(g["u"], g["v"])}


def apply_edge_swaps(edges, number, rng, max_attempt_factor=200):
    """Apply unbiased valid simple-graph 2-edge swaps in place."""
    edge_list = sorted(edges)
    edge_set = set(edge_list)
    successful = 0
    attempts = 0
    max_attempts = max(1000, max_attempt_factor * max(1, number))
    while successful < number and attempts < max_attempts:
        attempts += 1
        first, second = rng.choice(len(edge_list), size=2, replace=False)
        a, b = edge_list[first]
        c, d = edge_list[second]
        if len({a, b, c, d}) < 4:
            continue
        if rng.random() < 0.5:
            c, d = d, c
        new_first = tuple(sorted((a, d)))
        new_second = tuple(sorted((c, b)))
        old_first, old_second = edge_list[first], edge_list[second]
        if (new_first == new_second or new_first in edge_set or
                new_second in edge_set):
            continue
        edge_set.remove(old_first)
        edge_set.remove(old_second)
        edge_set.add(new_first)
        edge_set.add(new_second)
        edge_list[first] = new_first
        edge_list[second] = new_second
        successful += 1
    if successful != number:
        raise RuntimeError(f"only completed {successful}/{number} requested swaps")
    return edge_set, successful


def structural_statistics(g, k, interaction):
    triangle_participation = np.zeros(g["m"], dtype=np.int64)
    for edge_ids in (interaction.triangle_e1, interaction.triangle_e2,
                     interaction.triangle_e3):
        np.add.at(triangle_participation, edge_ids, 1)
    gallai_degree = np.asarray(interaction.matrix.sum(axis=1)).ravel()
    expected = 2 * (k - 1 - triangle_participation)
    if not np.array_equal(gallai_degree.astype(np.int64), expected):
        raise AssertionError("Gallai degree identity 2(k-1-t(e)) failed")
    mean_degree = float(gallai_degree.mean())
    if mean_degree <= 0:
        irregularity = float("nan")
        cv = float("nan")
    else:
        irregularity = float(
            np.linalg.norm(gallai_degree - mean_degree) /
            (mean_degree * np.sqrt(g["m"]))
        )
        cv = float(np.std(gallai_degree) / mean_degree)
        if not np.isclose(irregularity, cv, atol=1e-12):
            raise AssertionError("I_Gamma must equal the Gallai-degree CV")
    return {
        "num_triangles": int(interaction.triangle_e1.size),
        "mean_triangle_participation": float(triangle_participation.mean()),
        "std_triangle_participation": float(triangle_participation.std()),
        "mean_gallai_degree": mean_degree,
        "std_gallai_degree": float(gallai_degree.std()),
        "gallai_irregularity": irregularity,
        "gallai_degree_cv": cv,
    }


def residual_field_statistics(lambd, std_gallai_degree, lambda_min_M):
    """Return the RMS residual at p=1/2 and its convexity-scale normalization."""
    if lambda_min_M >= 0:
        raise AssertionError("a nonempty Gallai graph must have lambda_min(M) < 0")
    rms = float(lambd * std_gallai_degree / 2.0)
    gamma_c = float(-lambd * lambda_min_M / 4.0)
    normalized = rms / gamma_c
    expected = 2.0 * std_gallai_degree / (-lambda_min_M)
    if not np.isclose(normalized, expected, atol=1e-12):
        raise AssertionError("spectral residual normalization is inconsistent")
    return rms, normalized


def graph_sequence(n, k, replicate, base_seed, fractions):
    seed = base_seed + 10007 * k + replicate
    base = triangle_free_regular_graph(n, k, seed)
    edges = edge_set_from_graph(base)
    m = len(edges)
    rng = np.random.default_rng(seed + 500_009)
    completed = 0
    for fraction in sorted(fractions):
        target = int(round(float(fraction) * m))
        increment = target - completed
        if increment < 0:
            raise ValueError("swap fractions must be nondecreasing")
        if increment:
            edges, added = apply_edge_swaps(edges, increment, rng)
            completed += added
        graph = transition.graph_from_edges(n, edges)
        if graph["m"] != m or not np.all(graph["deg"] == k):
            raise AssertionError("2-edge swaps did not preserve k-regularity")
        yield seed, graph, target, completed


def experiment_graph_id(k, n, replicate, fraction):
    tag = str(float(fraction)).replace(".", "p")
    return f"regular_swap_k{k}_n{n}_rep{replicate:02d}_r{tag}"


def run(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    runs_path = output_dir / "gallai_irregularity_runs.csv"
    graphs_path = output_dir / "gallai_irregularity_graphs.csv"
    cache_dir = output_dir / "cache"
    existing_runs = (pd.read_csv(runs_path) if runs_path.exists() and
                     not args.overwrite else pd.DataFrame())
    existing_graphs = (pd.read_csv(graphs_path) if graphs_path.exists() and
                       not args.overwrite else pd.DataFrame())
    completed_ids = set(existing_graphs.get("graph_id", pd.Series(dtype=str)).astype(str))
    run_frames = [existing_runs] if not existing_runs.empty else []
    graph_rows = existing_graphs.to_dict("records") if not existing_graphs.empty else []

    for k in args.degrees:
        for replicate in range(args.replicates):
            for fraction, (seed, graph, target, completed) in zip(
                    sorted(args.swap_fractions),
                    graph_sequence(args.n, k, replicate, args.seed,
                                   args.swap_fractions)):
                graph_id = experiment_graph_id(k, args.n, replicate, fraction)
                if graph_id in completed_ids:
                    print(f"[resume] {graph_id}")
                    continue
                interaction = prepare_wedge_interaction(
                    graph, chiba_nishizeki_csr, cache_dir=cache_dir)
                if interaction.matrix.nnz == 0:
                    print(f"[skip] {graph_id}: no open wedges")
                    continue
                spectrum = compute_wedge_spectrum(interaction, cache_dir=cache_dir)
                stats = structural_statistics(graph, k, interaction)
                if fraction == 0.0:
                    if stats["num_triangles"] != 0 or stats["gallai_irregularity"] > 1e-12:
                        raise AssertionError("starting graph is not Gallai-regular and triangle-free")
                    if interaction.wmax != 2 * (k - 1):
                        raise AssertionError("starting Gallai degree is not 2(k-1)")
                rms_residual, residual_strength = residual_field_statistics(
                    args.lambd, stats["std_gallai_degree"], spectrum.lambda_min)
                metadata = {
                    "graph_id": graph_id, "graph_family": "regular_swap", "seed": seed,
                    "regular_degree": k, "swap_fraction": float(fraction),
                    "target_swaps": target, "successful_swaps": completed,
                    "actual_swaps_per_edge": completed / graph["m"], **stats,
                }
                graph_rows.append({
                    **metadata, "n": graph["n"], "m": graph["m"],
                    "num_wedges": interaction.num_wedges, "Wmax": interaction.wmax,
                    "lambda_min_M": spectrum.lambda_min,
                    "lambda_max_M": spectrum.lambda_max,
                    "gamma_c_minus": -args.lambd * spectrum.lambda_min / 4.0,
                    "gamma_c_plus": args.lambd * spectrum.lambda_max / 4.0,
                    "gamma_gersh": args.lambd * interaction.wmax / 4.0,
                    "alpha_balanced": args.lambd * stats["mean_gallai_degree"] / 2.0,
                    "lambda": args.lambd,
                    "rms_residual_field": rms_residual,
                    "residual_field_strength": residual_strength,
                })
                meta = {"graph_id": graph_id, "graph_family": "regular_swap", "seed": seed}
                args.minimum_iterations = (args.regular_min_iterations
                                           if stats["gallai_irregularity"] <= 1e-12 else 0)
                rows = transition.run_graph(meta, graph, args, cache_dir)
                for row in rows:
                    row.update(metadata)
                run_frames.append(pd.DataFrame(rows))
                pd.concat(run_frames, ignore_index=True).to_csv(runs_path, index=False)
                pd.DataFrame(graph_rows).to_csv(graphs_path, index=False)
                print(f"[saved] {graph_id}: I_Gamma={stats['gallai_irregularity']:.4g}, "
                      f"triangles={stats['num_triangles']}", flush=True)


def analyze(output_dir):
    output_dir = Path(output_dir)
    runs_path = output_dir / "gallai_irregularity_runs.csv"
    runs = pd.read_csv(runs_path)
    runs["converged"] = runs["converged"].astype(str).str.lower().eq("true")
    runs = transition.mark_best_found(runs)
    runs["rms_residual_field"] = runs["lambda"] * runs["std_gallai_degree"] / 2.0
    runs["residual_field_strength"] = (
        2.0 * runs["std_gallai_degree"] / (-runs["lambda_min_M"]))
    runs.to_csv(runs_path, index=False)
    best = runs[runs["best_found"]]
    summaries = []
    for graph_id, group in best.groupby("graph_id"):
        first = group.iloc[0]
        at_one = group.iloc[np.argmin(np.abs(group["tau"].to_numpy(float) - 1.0))]
        summaries.append({
            column: first[column] for column in [
                "graph_id", "seed", "n", "m", "regular_degree", "swap_fraction",
                "actual_swaps_per_edge", "num_triangles", "mean_triangle_participation",
                "std_triangle_participation", "mean_gallai_degree", "std_gallai_degree",
                "gallai_irregularity", "gallai_degree_cv", "lambda_min_M",
                "lambda_max_M", "gamma_c_minus", "alpha", "lambda",
            ]
        } | {
            "entropy_deficit_at_tau_1": float(at_one["entropy_deficit"]),
            "polarization_at_tau_1": float(at_one["polarization"]),
            "gamma_onset_entropy": transition.estimate_onset(group, "entropy_deficit"),
            "gamma_onset_polarization": transition.estimate_onset(group, "polarization"),
        })
    summary = pd.DataFrame(summaries)
    summary["rms_residual_field"] = (
        summary["lambda"] * summary["std_gallai_degree"] / 2.0)
    summary["residual_field_strength"] = (
        2.0 * summary["std_gallai_degree"] / (-summary["lambda_min_M"]))
    summary.to_csv(output_dir / "gallai_irregularity_summary.csv", index=False)
    graphs_path = output_dir / "gallai_irregularity_graphs.csv"
    if graphs_path.exists():
        graphs = pd.read_csv(graphs_path)
        additions = summary[["graph_id", "rms_residual_field",
                             "residual_field_strength"]]
        graphs = graphs.drop(columns=["rms_residual_field", "residual_field_strength"],
                             errors="ignore").merge(additions, on="graph_id", how="left")
        graphs.to_csv(graphs_path, index=False)
    x = summary["gallai_irregularity"].to_numpy(float)
    y = summary["entropy_deficit_at_tau_1"].to_numpy(float)
    nonzero = x > 1e-12
    def predictor_diagnostics(column):
        predictor = summary[column].to_numpy(float)
        degree_indicator = (summary["regular_degree"].to_numpy(int) == 6).astype(float)
        design = np.column_stack([np.ones(len(predictor)), predictor, predictor ** 2])
        prediction = design @ np.linalg.lstsq(design, y, rcond=None)[0]
        total = np.sum((y - y.mean()) ** 2)
        polynomial_r2 = 1.0 - np.sum((y - prediction) ** 2) / total
        with_degree = np.column_stack(
            [design, degree_indicator, degree_indicator * predictor])
        prediction_degree = with_degree @ np.linalg.lstsq(with_degree, y, rcond=None)[0]
        degree_r2 = 1.0 - np.sum((y - prediction_degree) ** 2) / total
        return {
            "Pearson": float(pearsonr(predictor, y).statistic),
            "Spearman": float(spearmanr(predictor, y).statistic),
            "quadratic_R2": float(polynomial_r2),
            "quadratic_plus_degree_R2": float(degree_r2),
            "degree_incremental_R2": float(degree_r2 - polynomial_r2),
        }

    analysis = {
        "num_graphs": int(len(summary)), "num_runs": int(len(runs)),
        "num_converged": int(runs["converged"].sum()),
        "regular_DH1_max": float(y[~nonzero].max()),
        "irregular_DH1_median": float(np.median(y[nonzero])),
        "all_graphs": {
            "Pearson_I_vs_DH1": float(pearsonr(x, y).statistic),
            "Spearman_I_vs_DH1": float(spearmanr(x, y).statistic),
        },
        "irregular_graphs_only": {
            "Pearson_I_vs_DH1": float(pearsonr(x[nonzero], y[nonzero]).statistic),
            "Spearman_I_vs_DH1": float(spearmanr(x[nonzero], y[nonzero]).statistic),
        },
        "by_degree": {},
        "predictor_comparison": {
            "relative_irregularity_I_Gamma": predictor_diagnostics("gallai_irregularity"),
            "absolute_std_gallai_degree": predictor_diagnostics("std_gallai_degree"),
            "spectral_normalized_residual_R_Gamma": predictor_diagnostics(
                "residual_field_strength"),
        },
        "lambda_values": sorted(summary["lambda"].unique().astype(float).tolist()),
    }
    for degree, group in summary.groupby("regular_degree"):
        analysis["by_degree"][str(int(degree))] = {
            "Pearson_I_vs_DH1": float(pearsonr(
                group["gallai_irregularity"], group["entropy_deficit_at_tau_1"]).statistic),
            "Spearman_I_vs_DH1": float(spearmanr(
                group["gallai_irregularity"], group["entropy_deficit_at_tau_1"]).statistic),
        }
    (output_dir / "gallai_irregularity_analysis.json").write_text(
        json.dumps(analysis, indent=2) + "\n")


def plot(output_dir):
    import plot_gallai_irregularity
    output_dir = Path(output_dir)
    plot_gallai_irregularity.main([
        "--runs", str(output_dir / "gallai_irregularity_runs.csv"),
        "--summary", str(output_dir / "gallai_irregularity_summary.csv"),
        "--output", str(output_dir / "transition_gallai_irregularity.pdf"),
        "--diagnostic-output", str(
            output_dir / "transition_gallai_residual_diagnostic.pdf"),
    ])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--stage", choices=("run", "analyze", "plot", "all"), default="all")
    parser.add_argument("--n", type=int, default=None)
    parser.add_argument("--degrees", nargs="+", type=int, default=None)
    parser.add_argument("--swap-fractions", nargs="+", type=float,
                        default=SWAP_FRACTIONS.tolist())
    parser.add_argument("--replicates", type=int, default=None)
    parser.add_argument("--seed", type=int, default=130)
    parser.add_argument("--lambd", type=float, default=1.0)
    parser.add_argument("--max-iterations", type=int, default=3000)
    parser.add_argument("--tolerance", type=float, default=1e-8)
    parser.add_argument("--cycle-min-iterations", type=int, default=0)
    parser.add_argument("--regular-min-iterations", type=int, default=500,
                        help="guard against false stopping on exactly Gallai-regular graphs")
    parser.add_argument("--tight-check", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--output-dir", default=str(
        Path(__file__).parent / "results" / "gallai_irregularity"))
    args = parser.parse_args(argv)
    if args.n is None:
        args.n = 100 if args.mode == "quick" else 200
    if args.degrees is None:
        args.degrees = [4] if args.mode == "quick" else [4, 6]
    if args.replicates is None:
        args.replicates = 3 if args.mode == "quick" else 10
    if any(value < 0 for value in args.swap_fractions):
        parser.error("swap fractions must be non-negative")
    return args


def main(argv=None):
    args = parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)
    if args.stage in {"run", "all"}:
        run(args)
    if args.stage in {"analyze", "all"}:
        analyze(args.output_dir)
    if args.stage in {"plot", "all"}:
        plot(args.output_dir)
    print(f"Gallai irregularity outputs: {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()
