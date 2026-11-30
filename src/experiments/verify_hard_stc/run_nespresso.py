#!/usr/bin/env python3
"""Exact hard-STC validation with N-ESPRESSO as the solver for F.

Same instances, parameters, exact optima and metrics as `run.py`; the only
change is how the ESPRESSO solution p* is computed. `run.py` uses an
independent multi-start L-BFGS-B reference solver; this script runs the
paper's algorithm N-ESPRESSO (`NESpressoNL`, non-sampling/n-espresso.py) once
per instance from the paper's initialization p^0 = 1/2, with the paper's
stopping rule |F(p^{k+1})-F(p^k)|/(|F(p^k)|+1) <= err_acc. See the protocol in
docs/EXPERIMENT_PROTOCOL.md ("Exact hard-STC validation").

Run types (names match run.py so parse_hard_stc_tables.py reads either log):
  random_primary           the 100 random graphs, gamma = 0.5
  random_zero_temperature  the first 30 of them, gamma = 0.01 * max(alpha, gamma_c)
  temperature              six-node graph, gamma = max(alpha, gamma_c) * multipliers

The reference-solver objective of the same instance (results/runs.csv) is
logged next to each row (`reference_objective`) for comparison only.

Usage (from src/):
    python -m experiments.verify_hard_stc.run_nespresso
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.special import expit

from .espresso_reference import (LOGIT_LIMIT, _default_starts, binarization, entropy,
                                 expected_hard_cost, objective)
from .exact_hard_stc import enumerate_hard_labelings, graph_structure
from .graphs import six_node_example
from .metrics import marginal_metrics, solution_metrics
from .run import (ALPHA, LAMBDA, RANDOM_GAMMA, SEED, TEMPERATURE_MULTIPLIERS,
                  _collect_random_graphs, _gamma_c, _statistical_summary)

MODULE_DIR = Path(__file__).resolve().parents[2]  # src/
# Written by run.py: the reference-solver log and the exact-enumeration cache.
BASE = MODULE_DIR / "results" / "verify_hard_stc"


def _load_nespresso():
    if str(MODULE_DIR) not in sys.path:
        sys.path.insert(0, str(MODULE_DIR))
    spec = importlib.util.spec_from_file_location("repository_nespresso",
                                                  MODULE_DIR / "n-espresso.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    import common  # noqa: E402  (src/common.py, now on sys.path)
    return module.NESpressoNL, common.env_provenance


def _hessian_min(p, structure, gamma):
    """Smallest eigenvalue of the Hessian of F at p (>= 0 at a local minimum).

    N-ESPRESSO can drive p_e to ~1e-200 at low gamma, where gamma/(p(1-p))
    overflows the eigensolver. p(1-p) is clipped at its value for logit +-35,
    the bound the reference solver (espresso_reference.LOGIT_LIMIT) uses."""
    floor = expit(-LOGIT_LIMIT) * (1.0 - expit(-LOGIT_LIMIT))
    diag = gamma / np.clip(p * (1.0 - p), floor, None)
    return float(np.linalg.eigvalsh(LAMBDA * structure.matrix + np.diag(diag))[0])


def _solve(NESpressoNL, named, structure, exact, gamma, run_type, args, reference, seed):
    gamma_c, xi_minus, _ = _gamma_c(structure, LAMBDA)
    convex = gamma >= gamma_c - 1e-12
    # Paper protocol: one run from p^0 = 1/2 in the convex regime (unique
    # minimizer); in the non-convex regime several initializations, keeping the
    # solution with smallest F. Starts: 1/2, 0.1, 0.9 (constant) then random
    # logits ~ N(0, 2.5^2), the same generator as the reference solver.
    starts = ([np.full(structure.m, args.p0)] if convex else
              _default_starts(structure.m, args.nonconvex_starts, np.random.default_rng(seed)))
    t0 = time.perf_counter()
    opt = NESpressoNL(graph=named.graph, alpha=ALPHA, lambd=LAMBDA, gamma_override=gamma,
                      p0val=args.p0, err_acc=args.err_acc, max_iter=args.max_iter)
    t_setup = time.perf_counter() - t0
    if tuple(opt.edges) != structure.edges:
        raise AssertionError("N-ESPRESSO and reference edge orderings disagree")
    t0 = time.perf_counter()
    candidates = []
    for start_id, p0 in enumerate(starts):
        _, p_k, _ = opt.optimize(verbose=False, initial_p=p0)
        candidates.append((objective(p_k, structure, ALPHA, LAMBDA, gamma), start_id, p_k,
                           opt.last_iterations, bool(opt.last_converged),
                           opt.last_fixed_point_residual))
    t_opt = time.perf_counter() - t0
    obj, best_start, p, iterations, converged, residual = min(candidates, key=lambda c: (c[0], c[1]))
    hmin = _hessian_min(p, structure, gamma)
    measured = solution_metrics(p, exact)
    marg = marginal_metrics(p, measured["hard_marginals"])
    ref = reference.get((named.graph_id, run_type, round(gamma, 9)), np.nan)
    row = {
        "graph_id": named.graph_id, "family": named.family, "run_type": run_type,
        "n": len(structure.nodes), "m": structure.m, "num_wedges": len(structure.wedges),
        "alpha": ALPHA, "lambda": LAMBDA, "gamma": gamma, "gamma_c": gamma_c,
        "xi_minus": xi_minus,
        "regime": "convex" if convex else "nonconvex",
        "num_hard_optima": exact.num_optima,
        "solver": "N-ESPRESSO", "p0": args.p0, "err_acc": args.err_acc,
        "max_iter": args.max_iter, "L": opt.L,
        "num_starts": len(starts), "best_start_id": best_start,
        "all_starts_converged": all(c[4] for c in candidates),
        "max_iterations_over_starts": max(c[3] for c in candidates),
        "iterations": iterations, "converged": converged,
        "fixed_point_residual": residual,
        "hessian_min_eigenvalue": hmin, "is_local_minimum": hmin >= -1e-7,
        "espresso_objective": obj, "reference_objective": ref,
        "objective_minus_reference": obj - ref,
        "espresso_expected_hard_cost": expected_hard_cost(p, structure, ALPHA, LAMBDA),
        "entropy": entropy(p), "binarization": binarization(p),
        "nearest_eh_normalized": measured["nearest_eh_normalized"],
        "threshold_hamming_normalized": measured["threshold_hamming"] / structure.m,
        "threshold_exact": bool(measured["threshold_exact"]),
        "top_k_exact": bool(measured["top_k_exact"]), "top_k": measured["top_k"],
        **marg,
        "time_setup_s": t_setup, "time_optimize_s": t_opt,
    }
    edges = [{"graph_id": named.graph_id, "run_type": run_type, "gamma": gamma,
              "edge_id": i, "u": u, "v": v, "p": float(p[i]),
              "hard_marginal": float(measured["hard_marginals"][i])}
             for i, (u, v) in enumerate(structure.edges)]
    return row, edges


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--random-graphs", type=int, default=100)
    ap.add_argument("--max-edges", type=int, default=17)
    ap.add_argument("--zero-temperature-graphs", type=int, default=30)
    ap.add_argument("--p0", type=float, default=0.5)
    ap.add_argument("--err-acc", type=float, default=1e-11)
    ap.add_argument("--max-iter", type=int, default=20000)
    ap.add_argument("--nonconvex-starts", type=int, default=20,
                    help="initializations per instance when gamma < gamma_c")
    ap.add_argument("--bootstrap-samples", type=int, default=2000)
    ap.add_argument("--output-dir", type=Path, default=BASE / "results_nespresso")
    args = ap.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = BASE / "cache"
    np.random.seed(SEED)
    NESpressoNL, env_provenance = _load_nespresso()

    ref_runs = pd.read_csv(BASE / "results" / "runs.csv")
    reference = {(g, t, round(gm, 9)): o for g, t, gm, o in
                 ref_runs[["graph_id", "run_type", "gamma", "espresso_objective"]]
                 .itertuples(index=False)}

    t_start = time.perf_counter()
    rows, edges = [], []
    # Six-node temperature sequence (same gammas as run.py, each from p^0, no warm start).
    named = six_node_example()
    structure = graph_structure(named.graph)
    exact = enumerate_hard_labelings(structure, ALPHA, LAMBDA, max_edges=args.max_edges,
                                     cache_dir=cache_dir)
    scale = max(ALPHA, _gamma_c(structure, LAMBDA)[0])
    for index, mult in enumerate(TEMPERATURE_MULTIPLIERS):
        r, e = _solve(NESpressoNL, named, structure, exact, scale * mult, "temperature",
                      args, reference, seed=SEED + index)
        rows.append(r); edges.extend(e)

    t0 = time.perf_counter()
    accepted, rejected = _collect_random_graphs(
        argparse.Namespace(random_graphs=args.random_graphs, max_edges=args.max_edges),
        cache_dir)
    t_collect = time.perf_counter() - t0
    for index, (named, structure, exact) in enumerate(accepted):
        r, e = _solve(NESpressoNL, named, structure, exact, RANDOM_GAMMA, "random_primary",
                      args, reference, seed=SEED + 1000 + index)
        rows.append(r); edges.extend(e)
        if index < args.zero_temperature_graphs:
            low_gamma = 0.01 * max(ALPHA, r["gamma_c"])
            r, e = _solve(NESpressoNL, named, structure, exact, low_gamma,
                          "random_zero_temperature", args, reference, seed=SEED + 3000 + index)
            rows.append(r); edges.extend(e)

    runs = pd.DataFrame(rows)
    env = env_provenance()
    for key, value in env.items():
        runs[f"env_{key}"] = value
    primary = runs[runs.run_type == "random_primary"]
    summary = _statistical_summary(primary, args.bootstrap_samples)
    runs.to_csv(args.output_dir / "runs.csv", index=False)
    pd.DataFrame(edges).to_csv(args.output_dir / "edge_results.csv", index=False)
    summary.to_csv(args.output_dir / "statistical_summary.csv", index=False)
    meta = {"args": {k: str(v) for k, v in vars(args).items()},
            "rejections": rejected, "env": env,
            "time_collect_graphs_and_exact_optima_s": t_collect,
            "time_total_s": time.perf_counter() - t_start,
            "time_nespresso_total_s": float(runs.time_setup_s.sum() + runs.time_optimize_s.sum())}
    (args.output_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str))

    print(f"wrote {args.output_dir}")
    print(f"instances with a start not converged within max_iter: "
          f"{int((~runs.all_starts_converged).sum())} of {len(runs)}; "
          f"max iterations used: {int(runs.max_iterations_over_starts.max())}")
    for rt, g in runs.groupby("run_type"):
        gap = g.objective_minus_reference
        print(f"{rt}: {len(g)} instances ({int((g.regime == 'convex').sum())} convex) | "
              f"returned point is a local minimum: {int(g.is_local_minimum.sum())} | "
              f"objective vs reference: same(<=1e-6) {(gap.abs() <= 1e-6).sum()}, "
              f"higher {(gap > 1e-6).sum()}, lower {(gap < -1e-6).sum()} | "
              f"threshold_exact {int(g.threshold_exact.sum())}, top_k_exact {int(g.top_k_exact.sum())}")
    print(f"total time {meta['time_total_s']:.1f}s (N-ESPRESSO {meta['time_nespresso_total_s']:.1f}s)")


if __name__ == "__main__":
    main()
