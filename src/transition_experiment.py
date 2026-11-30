"""Wedge-spectrum uncertainty-to-polarization transition experiments.

This is a new, self-contained experiment entry point.  It reuses the canonical
CSR loader, Chiba--Nishizeki triangle enumeration, open-wedge pressure, entropy
objective, and :class:`NESpressoNL`; existing experiment defaults are untouched.

Examples
--------
Quick correctness/smoke suite::

    python transition_experiment.py --mode quick --output-dir results/transition

Complete experiment::

    python transition_experiment.py --mode full --output-dir results/transition

Rebuild summaries and figures without optimizing::

    python transition_experiment.py --mode full --stage analyze --output-dir results/transition
    python plotting.py --kind transition --transition-dir results/transition
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
from pathlib import Path
import random
import re
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.signal import savgol_filter
from scipy.special import xlogy
from scipy.stats import pearsonr, rankdata, spearmanr

from common import (DATASETS, chiba_nishizeki_csr, ensure_dataset,
                    load_graph_csr)
from wedge_interaction import (
    assert_hessian_threshold,
    assert_operator_matches,
    compute_wedge_spectrum,
    prepare_wedge_interaction,
)


TAUS = np.asarray([
    0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70,
    0.80, 0.85, 0.90, 0.95, 0.975, 1.00, 1.025, 1.05, 1.10, 1.15,
    1.20, 1.30, 1.50, 2.00, 3.00, 4.00,
], dtype=float)

ABSOLUTE_GAMMA_DEFAULTS = (0.05, 16.0, 81)

REAL_DATASETS = ("bitcoin_otc", "college_msg", "eu_email")
HIST_BINS = np.linspace(0.0, 1.0, 21)

RUN_COLUMNS = [
    "run_id", "graph_id", "graph_family", "synthetic_design",
    "target_mean_degree", "seed", "n", "m", "num_wedges",
    "Wmax", "lambda_min_M", "lambda_max_M", "gamma_c_minus", "gamma_c_plus",
    "gamma_gersh", "alpha", "lambda", "alpha_mode", "tau", "gamma",
    "gamma_grid",
    "initialization", "continuation_direction", "objective", "converged",
    "initialization_seed", "spectral_projection_signed",
    "iterations", "residual", "tolerance", "mean_p", "std_p", "polarization",
    "entropy", "entropy_deficit", "decisiveness", "spectral_amplitude",
    "frac_low", "frac_high", "histogram_counts", "best_found",
]


def gamma_schedule(args, gamma_c: float) -> list[tuple[float, float]]:
    """Return diagnostic tau and the gamma values actually optimized.

    The absolute schedule is deliberately independent of ``gamma_c``; tau is
    computed only after the fixed gamma vector has been constructed.
    """
    mode = getattr(args, "gamma_grid", "normalized")
    if mode == "absolute":
        override = getattr(args, "absolute_gamma_values", None)
        values = (np.asarray(override, dtype=float) if override is not None
                  else np.geomspace(float(args.gamma_min), float(args.gamma_max),
                                   int(args.gamma_points)))
        return [(float(gamma / gamma_c), float(gamma)) for gamma in values]
    return [(float(tau), float(tau * gamma_c)) for tau in TAUS]


def load_nespresso_class():
    path = Path(__file__).with_name("n-espresso.py")
    spec = importlib.util.spec_from_file_location("nespresso_transition", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.NESpressoNL


def graph_from_edges(n: int, edges: Iterable[tuple[int, int]]) -> dict:
    """Build the canonical compact graph representation without NetworkX."""
    clean = sorted({tuple(sorted((int(a), int(b)))) for a, b in edges if a != b})
    u = np.asarray([e[0] for e in clean], dtype=np.int32)
    v = np.asarray([e[1] for e in clean], dtype=np.int32)
    m = len(clean)
    deg = (np.bincount(u, minlength=n) + np.bincount(v, minlength=n)).astype(np.int64)
    src = np.concatenate([u, v]).astype(np.int64)
    dst = np.concatenate([v, u]).astype(np.int64)
    eid = np.concatenate([np.arange(m), np.arange(m)]).astype(np.int64)
    order = np.argsort(src, kind="stable")
    nbr_ptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(src, minlength=n), out=nbr_ptr[1:])
    return {
        "n": n, "m": m, "u": u, "v": v, "deg": deg,
        "nbr_ptr": nbr_ptr, "nbr_node": dst[order].astype(np.int32),
        "nbr_eid": eid[order].astype(np.int32),
        "node_ids": np.arange(n, dtype=np.int64),
    }


def cycle_graph(n: int) -> dict:
    return graph_from_edges(n, ((i, (i + 1) % n) for i in range(n)))


def er_graph(n: int, expected_degree: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    p = expected_degree / max(1, n - 1)
    edges = [(u, v) for u in range(n) for v in range(u + 1, n)
             if rng.random() < p]
    return graph_from_edges(n, edges)


def sbm_graph(n: int, p_in: float, p_out: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    split = n // 2
    edges = []
    for u in range(n):
        for v in range(u + 1, n):
            same = (u < split) == (v < split)
            if rng.random() < (p_in if same else p_out):
                edges.append((u, v))
    return graph_from_edges(n, edges)


def pa_graph(n: int, attachment: int, seed: int) -> dict:
    """Deterministic-seed Barabasi--Albert generator in canonical edge form."""
    if attachment < 1 or attachment >= n:
        raise ValueError("attachment must satisfy 1 <= attachment < n")
    rng = np.random.default_rng(seed)
    initial = attachment + 1
    edges = [(u, v) for u in range(initial) for v in range(u + 1, initial)]
    degrees = np.full(initial, attachment, dtype=np.int64)
    for new_node in range(initial, n):
        probabilities = degrees / degrees.sum()
        targets = rng.choice(new_node, size=attachment, replace=False, p=probabilities)
        edges.extend((int(target), new_node) for target in targets)
        degrees[targets] += 1
        degrees = np.append(degrees, attachment)
    return graph_from_edges(n, edges)


def sbm4_graph(n: int, expected_degree: float, external_fraction: float,
               seed: int) -> dict:
    """Four equal blocks with a fixed fraction of expected external degree."""
    if n % 4:
        raise ValueError("four-block SBM requires n divisible by four")
    block_size = n // 4
    k_in = (1.0 - external_fraction) * expected_degree
    k_out = external_fraction * expected_degree
    p_in = k_in / (block_size - 1)
    p_out = k_out / (n - block_size)
    if not (0 <= p_in <= 1 and 0 <= p_out <= 1):
        raise ValueError("requested SBM expected degree gives invalid probabilities")
    rng = np.random.default_rng(seed)
    edges = []
    for u in range(n):
        block_u = u // block_size
        for v in range(u + 1, n):
            probability = p_in if block_u == v // block_size else p_out
            if rng.random() < probability:
                edges.append((u, v))
    return graph_from_edges(n, edges)


def toroidal_rgg_graph(n: int, expected_degree: float, seed: int) -> dict:
    """Two-dimensional random geometric graph with periodic boundaries."""
    radius = math.sqrt(expected_degree / ((n - 1) * math.pi))
    if radius >= 0.5:
        raise ValueError("radius must be below half the torus side length")
    points = np.random.default_rng(seed).random((n, 2))
    edges = []
    radius_squared = radius * radius
    for u in range(n):
        displacement = np.abs(points[u + 1:] - points[u])
        displacement = np.minimum(displacement, 1.0 - displacement)
        neighbors = np.flatnonzero(np.sum(displacement * displacement, axis=1)
                                   <= radius_squared)
        edges.extend((u, u + 1 + int(offset)) for offset in neighbors)
    return graph_from_edges(n, edges)


def suite(mode: str, datasets: list[str], base_seed: int,
          components=("cycles", "real", "synthetic"),
          synthetic_design: str = "designed80"):
    """Yield graph metadata and compact graph objects."""
    if "cycles" in components:
        cycle_sizes = [20] if mode == "quick" else [20, 50, 100, 200]
        for n in cycle_sizes:
            yield {"graph_id": f"C{n}", "graph_family": "even_cycle", "seed": base_seed}, cycle_graph(n)

    if "real" in components:
        wanted_real = datasets or (["bitcoin_otc"] if mode == "quick" else list(REAL_DATASETS))
        for name in wanted_real:
            if name not in REAL_DATASETS:
                raise ValueError(f"transition real dataset must be one of {REAL_DATASETS}: {name}")
            path = ensure_dataset(name)
            yield {"graph_id": name, "graph_family": "real", "seed": base_seed}, load_graph_csr(path)

    if "synthetic" not in components:
        return

    if synthetic_design == "designed80":
        densities = (8,) if mode == "quick" else (8, 16)
        offsets = range(1) if mode == "quick" else range(10)
        for expected_degree in densities:
            for offset in offsets:
                seed = base_seed + offset
                specifications = [
                    ("er", "er", er_graph(200, expected_degree, seed)),
                    ("sbm4", "sbm", sbm4_graph(200, expected_degree, 0.2, seed)),
                    ("ba", "ba", pa_graph(200, expected_degree // 2, seed)),
                    ("rgg_torus", "rgg", toroidal_rgg_graph(
                        200, expected_degree, seed)),
                ]
                for model_name, family, graph in specifications:
                    graph_id = (f"design_{model_name}_n200_k{expected_degree}_"
                                f"s{seed}")
                    yield {
                        "graph_id": graph_id, "graph_family": family,
                        "synthetic_design": "designed80",
                        "target_mean_degree": expected_degree, "seed": seed,
                    }, graph
        return

    if synthetic_design != "legacy90":
        raise ValueError(f"unknown synthetic design: {synthetic_design}")

    if mode == "quick":
        specs = [
            ({"graph_id": "er_n50_d4_s130", "graph_family": "er", "seed": base_seed},
             er_graph(50, 4, base_seed)),
            ({"graph_id": "sbm_n100_mid_s131", "graph_family": "sbm", "seed": base_seed + 1},
             sbm_graph(100, 0.10, 0.025, base_seed + 1)),
            ({"graph_id": "pa_n100_a2_s132", "graph_family": "pa", "seed": base_seed + 2},
             pa_graph(100, 2, base_seed + 2)),
        ]
        yield from specs
        return

    for n in (50, 100, 200):
        for degree in (4, 8, 12):
            for offset in range(5):
                seed = base_seed + offset
                graph_id = f"er_n{n}_d{degree}_s{seed}"
                yield {"graph_id": graph_id, "graph_family": "er", "seed": seed}, er_graph(n, degree, seed)
    for label, p_in, p_out in (("weak", 0.06, 0.035),
                               ("medium", 0.10, 0.02),
                               ("strong", 0.16, 0.005)):
        for offset in range(5):
            seed = base_seed + offset
            graph_id = f"sbm_n200_{label}_s{seed}"
            yield {"graph_id": graph_id, "graph_family": "sbm", "seed": seed}, sbm_graph(200, p_in, p_out, seed)
    for n in (100, 200, 500):
        for attachment in (2, 4):
            for offset in range(5):
                seed = base_seed + offset
                graph_id = f"pa_n{n}_a{attachment}_s{seed}"
                yield {"graph_id": graph_id, "graph_family": "pa", "seed": seed}, pa_graph(n, attachment, seed)


def theoretical_cycle_amplitude(tau: float) -> float:
    if tau >= 1.0:
        return 0.0
    f = lambda a: math.tanh(a / tau) - a
    return float(brentq(f, 1e-12, 1.0))


def diagnostics(p: np.ndarray, v_min: np.ndarray) -> dict:
    p = np.asarray(p, dtype=np.float64)
    s = 2.0 * p - 1.0
    entropy = float(-np.mean(xlogy(p, p) + xlogy(1.0 - p, 1.0 - p)))
    signed_amplitude = float(v_min @ s / math.sqrt(p.size))
    return {
        "mean_p": float(np.mean(p)),
        "std_p": float(np.std(p)),
        "polarization": float(np.mean(s * s)),
        "entropy": entropy,
        "entropy_deficit": float(1.0 - entropy / math.log(2.0)),
        "decisiveness": float(np.mean((p < 0.1) | (p > 0.9))),
        "spectral_amplitude": abs(signed_amplitude),
        "spectral_projection_signed": signed_amplitude,
        "frac_low": float(np.mean(p < 0.1)),
        "frac_high": float(np.mean(p > 0.9)),
        "histogram_counts": json.dumps(np.histogram(p, bins=HIST_BINS)[0].tolist()),
    }


def initialization_vectors(m: int, v_min: np.ndarray, family: str,
                           seed: int, mode: str,
                           real_balanced_comparison: bool = False):
    eps = 1e-3
    direction = v_min / max(np.max(np.abs(v_min)), 1e-15)
    if family == "even_cycle":
        return [("spectral_plus", np.clip(0.5 + eps * direction, 1e-9, 1 - 1e-9)),
                ("spectral_minus", np.clip(0.5 - eps * direction, 1e-9, 1 - 1e-9))]
    if family == "real" and not real_balanced_comparison:
        starts = [
            ("constant_005", np.full(m, 0.05)),
            ("constant_050", np.full(m, 0.50)),
            ("constant_095", np.full(m, 0.95)),
            ("spectral_plus", np.clip(0.5 + eps * direction, 1e-9, 1 - 1e-9)),
            ("spectral_minus", np.clip(0.5 - eps * direction, 1e-9, 1 - 1e-9)),
        ]
        for index in range(5):
            rng = np.random.default_rng(seed + 1009 * index)
            starts.append((f"random_{index}", rng.uniform(0.02, 0.98, size=m)))
        return starts
    rng = np.random.default_rng(seed)
    starts = [
        ("spectral_plus", np.clip(0.5 + eps * direction, 1e-9, 1 - 1e-9)),
        ("spectral_minus", np.clip(0.5 - eps * direction, 1e-9, 1 - 1e-9)),
        ("random_0", rng.uniform(0.02, 0.98, size=m)),
    ]
    return starts if mode == "full" else starts[:2]


def wedge_pressure_from_optimizer(opt, p):
    s = (np.bincount(opt.u_arr, weights=p, minlength=opt.n_nodes) +
         np.bincount(opt.v_arr, weights=p, minlength=opt.n_nodes))
    e1, e2, e3 = opt.e1_arr, opt.e2_arr, opt.e3_arr
    triangles = (np.bincount(e1, weights=p[e2] + p[e3], minlength=opt.m) +
                 np.bincount(e2, weights=p[e1] + p[e3], minlength=opt.m) +
                 np.bincount(e3, weights=p[e1] + p[e2], minlength=opt.m))
    return s[opt.u_arr] + s[opt.v_arr] - 2.0 * p - triangles


def make_row(meta, g, interaction, spectrum, alpha, lambd, alpha_mode,
             tau, gamma, initialization, direction, opt, p, history,
             tolerance, gamma_grid="normalized"):
    scales = spectrum.scales(lambd)
    run_id = (f"{meta['graph_id']}|{alpha_mode}|{tau:.12g}|{initialization}|"
              f"{direction or 'none'}|{tolerance:.1e}")
    row = {
        "run_id": run_id,
        "graph_id": meta["graph_id"], "graph_family": meta["graph_family"],
        "synthetic_design": meta.get("synthetic_design", "none"),
        "target_mean_degree": meta.get("target_mean_degree", float("nan")),
        "seed": meta["seed"], "n": int(g["n"]), "m": int(g["m"]),
        "num_wedges": interaction.num_wedges, "Wmax": interaction.wmax,
        "lambda_min_M": spectrum.lambda_min, "lambda_max_M": spectrum.lambda_max,
        **scales, "gamma_gersh": lambd * interaction.wmax / 4.0,
        "alpha": alpha, "lambda": lambd, "alpha_mode": alpha_mode,
        "tau": tau, "gamma": gamma, "gamma_grid": gamma_grid,
        "initialization": initialization,
        "initialization_seed": (meta["seed"] + 1009 * int(initialization.split("_")[-1])
                                if initialization.startswith("random_") else float("nan")),
        "continuation_direction": direction or "none",
        "objective": float(history[-1]) if history else float("nan"),
        "converged": bool(opt.last_converged), "iterations": int(opt.last_iterations),
        "residual": float(opt.last_residual), "tolerance": tolerance,
        **diagnostics(p, spectrum.v_min), "best_found": False,
    }
    return row


def alpha_settings(meta, interaction, lambd,
                   real_balanced_comparison: bool = False):
    if meta["graph_family"] == "even_cycle":
        return [(1.0, "exact_balanced")]
    alpha_balanced = 0.5 * lambd * (2.0 * interaction.num_wedges / interaction.matrix.shape[0])
    if meta["graph_family"] == "real" and not real_balanced_comparison:
        return [(1.0, "paper"), (alpha_balanced, "balanced")]
    return [(alpha_balanced, "balanced")]


def run_graph(meta, g, args, cache_dir: Path):
    NESpressoNL = load_nespresso_class()
    interaction = prepare_wedge_interaction(
        g, chiba_nishizeki_csr, cache_dir=cache_dir, overwrite=args.overwrite)
    if interaction.matrix.nnz == 0:
        print(f"[skip] {meta['graph_id']}: no open wedges")
        return []
    spectrum = compute_wedge_spectrum(
        interaction, cache_dir=cache_dir, overwrite=args.overwrite)
    lambd = (float(getattr(args, "lambd", 1.0))
             if meta["graph_family"] != "real" else 0.05)
    gamma_c = -lambd * spectrum.lambda_min / 4.0
    if gamma_c <= 0:
        print(f"[skip] {meta['graph_id']}: gamma_c_minus=0")
        return []

    if meta["graph_family"] == "even_cycle":
        if not np.isclose(spectrum.lambda_min, -2.0, atol=1e-8):
            raise AssertionError(f"{meta['graph_id']}: lambda_min != -2")
        if not np.isclose(gamma_c, lambd / 2.0, atol=1e-8):
            raise AssertionError(f"{meta['graph_id']}: gamma_c != lambda/2")

    rows = []
    grid_mode = getattr(args, "gamma_grid", "normalized")
    schedule = gamma_schedule(args, gamma_c)
    real_balanced_comparison = bool(
        getattr(args, "real_balanced_comparison", False) and
        meta["graph_family"] == "real")
    for alpha, alpha_mode in alpha_settings(
            meta, interaction, lambd, real_balanced_comparison):
        minimum_iterations = (args.cycle_min_iterations
                              if meta["graph_family"] == "even_cycle"
                              else int(getattr(args, "minimum_iterations", 0)))
        opt = NESpressoNL(
            csr=g, alpha=alpha, lambd=lambd, gamma_override=schedule[0][1],
            p0val=0.5, err_acc=args.tolerance, max_iter=args.max_iterations,
            triangle_arrays=(interaction.triangle_e1, interaction.triangle_e2,
                             interaction.triangle_e3),
            min_iter=minimum_iterations,
        )
        # This comparison uses the existing pressure implementation, not M itself.
        assert_operator_matches(interaction,
                                lambda p: wedge_pressure_from_optimizer(opt, p),
                                seed=args.seed, finite_difference=False)
        starts = initialization_vectors(g["m"], spectrum.v_min,
                                        meta["graph_family"], meta["seed"], args.mode,
                                        real_balanced_comparison)
        for tau, gamma in schedule:
            assert_hessian_threshold(spectrum, lambd, gamma, gamma_c)
            opt.gamma = gamma
            opt.L = gamma + lambd * interaction.wmax / 4.0
            for init_name, p0 in starts:
                _, p, history = opt.optimize(verbose=False, initial_p=p0)
                rows.append(make_row(meta, g, interaction, spectrum, alpha, lambd,
                                     alpha_mode, float(tau), gamma, init_name, None,
                                     opt, p, history, args.tolerance,
                                     grid_mode))

        # Cooling/heating is mandatory for real data; retain each path as its own run.
        if meta["graph_family"] == "real" and not real_balanced_comparison:
            cooling = []
            p0 = np.full(g["m"], 0.5)
            for tau, gamma in schedule[::-1]:
                opt.gamma, opt.L = gamma, gamma + lambd * interaction.wmax / 4.0
                _, p0, history = opt.optimize(verbose=False, initial_p=p0)
                cooling.append(make_row(meta, g, interaction, spectrum, alpha, lambd,
                                        alpha_mode, float(tau), gamma, "continuation",
                                        "cooling", opt, p0, history, args.tolerance,
                                        grid_mode))
            rows.extend(cooling)

            low_candidates = [r for r in rows if r["alpha_mode"] == alpha_mode
                              and np.isclose(r["gamma"], schedule[0][1]) and r["converged"]]
            low_candidates = [r for r in low_candidates
                              if r["continuation_direction"] == "none"]
            if low_candidates:
                low_best = min(low_candidates, key=lambda r: r["objective"])
                # Re-run exactly once to recover the probability vector (CSV stores
                # histogram summaries, intentionally not m columns per run).
                matching = next(p for name, p in starts if name == low_best["initialization"])
                gamma = schedule[0][1]
                opt.gamma, opt.L = gamma, gamma + lambd * interaction.wmax / 4.0
                _, p0, _ = opt.optimize(verbose=False, initial_p=matching)
            else:
                p0 = np.full(g["m"], 0.5)
            for tau, gamma in schedule:
                opt.gamma, opt.L = gamma, gamma + lambd * interaction.wmax / 4.0
                _, p0, history = opt.optimize(verbose=False, initial_p=p0)
                rows.append(make_row(meta, g, interaction, spectrum, alpha, lambd,
                                     alpha_mode, float(tau), gamma, "continuation",
                                     "heating", opt, p0, history, args.tolerance,
                                     grid_mode))

        # A representative tighter-tolerance check at both sides and the threshold.
        if grid_mode == "normalized" and args.tight_check and (meta["graph_family"] == "even_cycle" or
                                 (meta["graph_family"] == "real" and
                                  meta["graph_id"] == "bitcoin_otc") or
                                 meta["graph_id"] in {
                                     "er_n50_d4_s130",
                                     f"design_er_n200_k8_s{args.seed}",
                                 }):
            tight_tol = min(args.tolerance * 0.01, 1e-10)
            old_iter, old_tol = opt.max_iter, opt.err_acc
            opt.max_iter, opt.err_acc = args.max_iterations * 2, tight_tol
            p0 = starts[0][1]
            for tau in (0.8, 1.0, 1.2):
                gamma = tau * gamma_c
                opt.gamma, opt.L = gamma, gamma + lambd * interaction.wmax / 4.0
                _, p, history = opt.optimize(verbose=False, initial_p=p0)
                rows.append(make_row(meta, g, interaction, spectrum, alpha, lambd,
                                     alpha_mode, tau, gamma, "tolerance_check", None,
                                     opt, p, history, tight_tol,
                                     grid_mode))
            opt.max_iter, opt.err_acc = old_iter, old_tol
    if meta["graph_family"] == "even_cycle" and grid_mode == "normalized":
        for tau in TAUS[TAUS < 0.95]:
            pair = [r for r in rows if np.isclose(r["tau"], tau) and
                    r["initialization"] in {"spectral_plus", "spectral_minus"} and
                    np.isclose(r["tolerance"], args.tolerance)]
            signed = [r["spectral_projection_signed"] for r in pair]
            if len(signed) != 2 or signed[0] * signed[1] >= 0 or not np.isclose(
                    abs(signed[0]), abs(signed[1]), atol=2e-3):
                raise AssertionError(f"{meta['graph_id']}: symmetry-related branches failed at tau={tau}")
    return rows


def mark_best_found(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["best_found"] = False
    primary = frame[frame["tolerance"] == frame.groupby(
        ["graph_id", "alpha_mode"])["tolerance"].transform("max")]
    for _, group in primary.groupby(["graph_id", "alpha_mode", "tau"], sort=False):
        converged = group[group["converged"].astype(bool)]
        if not converged.empty:
            frame.loc[converged["objective"].astype(float).idxmin(), "best_found"] = True
    return frame


def estimate_onset_details(curve: pd.DataFrame, metric: str,
                           continuous: bool = False) -> dict:
    curve = curve.sort_values("gamma").drop_duplicates("gamma")
    if len(curve) < 5:
        return {"gamma": float("nan"), "index": -1, "num_points": len(curve)}
    x = np.log(curve["gamma"].to_numpy(float))
    y = curve[metric].to_numpy(float)
    if len(y) >= 7:
        window = min(7, len(y) if len(y) % 2 else len(y) - 1)
        y = savgol_filter(y, window_length=window, polyorder=2, mode="interp")
    derivative = np.abs(np.gradient(y, x))
    interior = np.arange(1, len(y) - 1)
    index = int(interior[np.argmax(derivative[interior])])
    onset_x = float(x[index])
    if continuous and 1 <= index < len(x) - 1:
        coefficient = np.polyfit(x[index - 1:index + 2],
                                 derivative[index - 1:index + 2], 2)
        if coefficient[0] < 0:
            vertex = float(-coefficient[1] / (2.0 * coefficient[0]))
            if x[index - 1] <= vertex <= x[index + 1]:
                onset_x = vertex
    return {
        "gamma": float(np.exp(onset_x)), "index": index,
        "num_points": len(curve),
        "near_boundary": bool(index <= 1 or index >= len(curve) - 2),
    }


def estimate_onset(curve: pd.DataFrame, metric: str,
                   continuous: bool = False) -> float:
    return float(estimate_onset_details(
        curve, metric, continuous=continuous)["gamma"])


def curve_dispersion(best: pd.DataFrame, scale_column: str | None,
                     metric: str = "polarization") -> float:
    """Mean pointwise cross-graph variance after interpolating ``metric``.

    Polarization remains available for the onset diagnostics, but the main
    designed-80 collapse figure uses the normalized entropy deficit
    ``entropy_deficit`` (D_H).
    """
    curves = []
    ranges = []
    for _, group in best.groupby(["graph_id", "alpha_mode"]):
        scale = 1.0 if scale_column is None else float(group[scale_column].iloc[0])
        if not np.isfinite(scale) or scale <= 0:
            continue
        x = group["gamma"].to_numpy(float) / scale
        y = group[metric].to_numpy(float)
        order = np.argsort(x)
        x, y = x[order], y[order]
        curves.append((x, y))
        ranges.append((x[0], x[-1]))
    if len(curves) < 2:
        return float("nan")
    lo, hi = max(a for a, _ in ranges), min(b for _, b in ranges)
    if not lo < hi:
        return float("nan")
    grid = np.geomspace(lo, hi, 100)
    values = np.vstack([np.interp(grid, x, y) for x, y in curves])
    return float(np.mean(np.var(values, axis=0)))


def safe_correlations(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    if keep.sum() < 3 or np.std(x[keep]) == 0 or np.std(y[keep]) == 0:
        return float("nan"), float("nan")
    return float(pearsonr(x[keep], y[keep]).statistic), float(spearmanr(x[keep], y[keep]).statistic)


def _rowwise_correlation(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x_centered = x - x.mean(axis=1, keepdims=True)
    y_centered = y - y.mean(axis=1, keepdims=True)
    denominator = np.sqrt(np.sum(x_centered * x_centered, axis=1) *
                          np.sum(y_centered * y_centered, axis=1))
    return np.divide(np.sum(x_centered * y_centered, axis=1), denominator,
                     out=np.full(len(x), np.nan), where=denominator > 0)


def prediction_statistics(frame: pd.DataFrame, onset_column: str,
                          seed: int = 130, draws: int = 10000) -> dict:
    """Stratified-bootstrap prediction and calibration diagnostics."""
    frame = frame.dropna(subset=[onset_column, "gamma_c_minus"]).reset_index(drop=True)
    strata = [group.index.to_numpy() for _, group in frame.groupby(
        ["graph_family", "target_mean_degree"], dropna=False)]
    rng = np.random.default_rng(seed)
    samples = np.concatenate([
        rng.choice(indices, size=(draws, len(indices)), replace=True)
        for indices in strata
    ], axis=1)
    onset = frame[onset_column].to_numpy(float)
    output = {
        "onset_metric": onset_column, "num_graphs": int(len(frame)),
        "bootstrap_draws": draws,
        "bootstrap_strata": "graph_family x target_mean_degree",
        "predictors": {}, "paired_absolute_log_error": {},
    }
    absolute_log_errors = {}
    for label, column in (("negative_eigenvalue", "gamma_c_minus"),
                          ("positive_eigenvalue", "gamma_c_plus"),
                          ("gershgorin", "gamma_gersh")):
        scale = frame[column].to_numpy(float)
        sampled_scale, sampled_onset = scale[samples], onset[samples]
        pearson_draws = _rowwise_correlation(sampled_scale, sampled_onset)
        spearman_draws = _rowwise_correlation(
            rankdata(sampled_scale, axis=1), rankdata(sampled_onset, axis=1))
        log_scale, log_onset = np.log(scale), np.log(onset)
        sampled_x, sampled_y = log_scale[samples], log_onset[samples]
        x_centered = sampled_x - sampled_x.mean(axis=1, keepdims=True)
        slope_draws = (np.sum(x_centered *
                             (sampled_y - sampled_y.mean(axis=1, keepdims=True)), axis=1) /
                       np.sum(x_centered * x_centered, axis=1))
        intercept_draws = sampled_y.mean(axis=1) - slope_draws * sampled_x.mean(axis=1)
        slope, intercept = np.polyfit(log_scale, log_onset, 1)
        pearson, spearman = safe_correlations(scale, onset)
        ratio = onset / scale
        absolute_log_errors[label] = np.abs(np.log(ratio))

        def interval(values):
            return [float(value) for value in np.nanquantile(values, [.025, .975])]

        output["predictors"][label] = {
            "Pearson": pearson, "Pearson_bootstrap95": interval(pearson_draws),
            "Spearman": spearman, "Spearman_bootstrap95": interval(spearman_draws),
            "log_regression_intercept": float(intercept),
            "log_regression_intercept_bootstrap95": interval(intercept_draws),
            "log_regression_slope": float(slope),
            "log_regression_slope_bootstrap95": interval(slope_draws),
            "median_onset_over_scale": float(np.median(ratio)),
            "median_onset_over_scale_bootstrap95": interval(
                np.median(sampled_onset / sampled_scale, axis=1)),
            "SD_log_onset_over_scale": float(np.std(np.log(ratio))),
            "mean_absolute_log_error": float(absolute_log_errors[label].mean()),
        }
    negative_error = absolute_log_errors["negative_eigenvalue"]
    for competitor in ("positive_eigenvalue", "gershgorin"):
        difference = absolute_log_errors[competitor] - negative_error
        sampled_difference = difference[samples].mean(axis=1)
        output["paired_absolute_log_error"][f"{competitor}_minus_negative"] = {
            "mean_difference": float(difference.mean()),
            "bootstrap95": [float(value) for value in np.quantile(
                sampled_difference, [.025, .975])],
            "fraction_graphs_negative_better": float(np.mean(difference > 0)),
        }
    return output


def full_synthetic_graph_from_id(graph_id: str):
    """Reconstruct a graph in the 90-graph full synthetic design from its ID."""
    match = re.fullmatch(r"er_n(50|100|200)_d(4|8|12)_s(\d+)", graph_id)
    if match:
        n, degree, seed = map(int, match.groups())
        return "er", er_graph(n, degree, seed)
    match = re.fullmatch(r"sbm_n200_(weak|medium|strong)_s(\d+)", graph_id)
    if match:
        label, seed_text = match.groups()
        probabilities = {
            "weak": (0.06, 0.035),
            "medium": (0.10, 0.02),
            "strong": (0.16, 0.005),
        }
        return "sbm", sbm_graph(200, *probabilities[label], int(seed_text))
    match = re.fullmatch(r"pa_n(100|200|500)_a(2|4)_s(\d+)", graph_id)
    if match:
        n, attachment, seed = map(int, match.groups())
        return "pa", pa_graph(n, attachment, seed)
    return None


def designed_synthetic_graph_from_id(graph_id: str):
    """Reconstruct a member of the controlled 80-graph synthetic design."""
    match = re.fullmatch(
        r"design_(er|sbm4|ba|rgg_torus)_n200_k(8|16)_s(\d+)", graph_id)
    if match is None:
        return None
    model, degree_text, seed_text = match.groups()
    expected_degree, seed = int(degree_text), int(seed_text)
    if model == "er":
        family, graph = "er", er_graph(200, expected_degree, seed)
    elif model == "sbm4":
        family, graph = "sbm", sbm4_graph(200, expected_degree, 0.2, seed)
    elif model == "ba":
        family, graph = "ba", pa_graph(200, expected_degree // 2, seed)
    else:
        family, graph = "rgg", toroidal_rgg_graph(200, expected_degree, seed)
    return family, graph, expected_degree


def synthetic_graph_from_id(graph_id: str, synthetic_design: str):
    if synthetic_design == "designed80":
        return designed_synthetic_graph_from_id(graph_id)
    if synthetic_design == "legacy90":
        reconstructed = full_synthetic_graph_from_id(graph_id)
        if reconstructed is None:
            return None
        family, graph = reconstructed
        return family, graph, float("nan")
    raise ValueError(f"unknown synthetic design: {synthetic_design}")


def synthetic_family_analysis(summary: pd.DataFrame, best: pd.DataFrame,
                              output_dir: Path, synthetic_design: str):
    """Analyze the full-design synthetic graphs without rerunning ESPRESSO."""
    primary_onset_column = ("gamma_onset_DH"
                            if "gamma_onset_DH" in summary else "gamma_onset_P")
    candidates = summary[summary["alpha_mode"] == "balanced"]
    records = []
    cache_dir = output_dir / "cache"
    for _, row in candidates.iterrows():
        reconstructed = synthetic_graph_from_id(
            str(row["graph_id"]), synthetic_design)
        if reconstructed is None:
            continue
        family, graph, target_degree = reconstructed
        if family != row["graph_family"]:
            raise AssertionError(f"family mismatch for {row['graph_id']}")
        interaction = prepare_wedge_interaction(
            graph, chiba_nishizeki_csr, cache_dir=cache_dir)
        gallai_degree = np.asarray(interaction.matrix.sum(axis=1)).ravel()
        original_degree = graph["deg"].astype(float)
        mean_degree = float(gallai_degree.mean())
        std_degree = float(gallai_degree.std())
        xi_minus = float(row["lambda_min_M"])
        if xi_minus >= 0:
            raise AssertionError(f"{row['graph_id']}: lambda_min(M) must be negative")
        lambd = float(row["lambda"])
        gamma_c = float(row["gamma_c_minus"])
        expected_gamma_c = -lambd * xi_minus / 4.0
        if not np.isclose(gamma_c, expected_gamma_c, rtol=1e-10, atol=1e-12):
            raise AssertionError(f"{row['graph_id']}: inconsistent gamma_c_minus")
        expected_alpha = lambd * mean_degree / 2.0
        if not np.isclose(float(row["alpha"]), expected_alpha,
                          rtol=1e-10, atol=1e-12):
            raise AssertionError(f"{row['graph_id']}: balanced alpha is inconsistent")
        graph_curve = best[(best["graph_id"] == row["graph_id"]) &
                           (best["alpha_mode"] == "balanced")]
        if graph_curve.empty:
            continue
        ordered_curve = graph_curve.sort_values("gamma")
        gamma_values = ordered_curve["gamma"].to_numpy(float)
        if not gamma_values[0] <= gamma_c <= gamma_values[-1]:
            raise AssertionError(
                f"{row['graph_id']}: absolute gamma grid does not bracket gamma_c")
        entropy_deficit_at_one = float(np.interp(
            gamma_c, gamma_values,
            ordered_curve["entropy_deficit"].to_numpy(float)))
        rms_residual = lambd * std_degree / 2.0
        residual_strength = rms_residual / gamma_c
        expected_strength = 2.0 * std_degree / (-xi_minus)
        if not np.isclose(residual_strength, expected_strength,
                          rtol=1e-10, atol=1e-12):
            raise AssertionError(f"{row['graph_id']}: inconsistent R_Gamma")
        records.append({
            "graph_id": row["graph_id"], "graph_family": family,
            "synthetic_design": synthetic_design,
            "target_mean_degree": target_degree,
            "seed": int(row["seed"]), "n": int(row["n"]), "m": int(row["m"]),
            "mean_original_degree": float(original_degree.mean()),
            "std_original_degree": float(original_degree.std()),
            "original_degree_cv": float(original_degree.std() / original_degree.mean()),
            "num_triangles": int(interaction.triangle_e1.size),
            "transitivity": float(
                3.0 * interaction.triangle_e1.size /
                np.sum(original_degree * (original_degree - 1.0) / 2.0)),
            "mean_gallai_degree": mean_degree,
            "std_gallai_degree": std_degree,
            "gallai_irregularity": std_degree / mean_degree,
            "rms_residual_field": rms_residual,
            "residual_field_strength": residual_strength,
            "lambda_min_M": xi_minus, "gamma_c_minus": gamma_c,
            "gamma_onset_P": float(row["gamma_onset_P"]),
            "gamma_onset_DH": float(row.get("gamma_onset_DH", float("nan"))),
            "gamma_onset_primary": float(row[primary_onset_column]),
            "entropy_deficit_at_tau_1": entropy_deficit_at_one,
        })
    residuals = pd.DataFrame(records)
    if residuals.empty:
        residuals = pd.DataFrame(columns=["graph_id", "graph_family"])
    residuals.to_csv(output_dir / "transition_synthetic_residuals.csv", index=False)

    # A real-only comparison run intentionally has no reconstructible synthetic
    # graphs.  Keep analysis usable so its independently swept real summaries can
    # be consumed by the combined scatter plot.
    if residuals.empty:
        family_summary = pd.DataFrame(columns=[
            "family", "num_graphs", "onset_metric", "onset_Pearson",
            "onset_Spearman", "variance_reduction", "num_unique_onset_ratios",
            "fraction_at_modal_onset_ratio",
        ])
        condition_summary = pd.DataFrame(columns=[
            "graph_family", "target_mean_degree",
            "median_mean_original_degree", "median_original_degree_cv",
            "median_transitivity",
        ])
        family_summary.to_csv(
            output_dir / "transition_synthetic_family_summary.csv", index=False)
        condition_summary.to_csv(
            output_dir / "transition_synthetic_condition_summary.csv", index=False)
        write_synthetic_family_tables(family_summary, output_dir)
        write_synthetic_structure_table(condition_summary, output_dir)
        return residuals, family_summary

    canonical_ids = set(residuals["graph_id"]) if not residuals.empty else set()
    family_best = best[(best["graph_id"].isin(canonical_ids)) &
                       (best["alpha_mode"] == "balanced")]
    rows = []
    family_order = ([('er', 'ER'), ('sbm', 'SBM'), ('ba', 'BA'), ('rgg', 'RGG')]
                    if synthetic_design == "designed80" else
                    [('er', 'ER'), ('sbm', 'SBM'), ('pa', 'PA')])
    for family, label in family_order + [("all", "All")]:
        family_residuals = (residuals if family == "all" else
                            residuals[residuals["graph_family"] == family])
        curves = (family_best if family == "all" else
                  family_best[family_best["graph_family"] == family])
        pearson_onset, spearman_onset = safe_correlations(
            family_residuals["gamma_c_minus"],
            family_residuals["gamma_onset_primary"])
        raw_variance = curve_dispersion(curves, None, "entropy_deficit")
        normalized_variance = curve_dispersion(
            curves, "gamma_c_minus", "entropy_deficit")
        raw_variance_p = curve_dispersion(curves, None, "polarization")
        normalized_variance_p = curve_dispersion(
            curves, "gamma_c_minus", "polarization")
        variance_reduction = (1.0 - normalized_variance / raw_variance
                              if raw_variance > 0 else float("nan"))
        pearson_residual, spearman_residual = safe_correlations(
            family_residuals["residual_field_strength"],
            family_residuals["entropy_deficit_at_tau_1"])
        rows.append({
            "family": label, "num_graphs": int(len(family_residuals)),
            "onset_metric": primary_onset_column,
            "onset_Pearson": pearson_onset, "onset_Spearman": spearman_onset,
            "raw_curve_variance": raw_variance,
            "gamma_c_normalized_curve_variance": normalized_variance,
            "variance_reduction": variance_reduction,
            "curve_metric": "entropy_deficit",
            "raw_curve_variance_P": raw_variance_p,
            "gamma_c_normalized_curve_variance_P": normalized_variance_p,
            "variance_reduction_P": float(
                1.0 - normalized_variance_p / raw_variance_p)
                if raw_variance_p > 0 else float("nan"),
            "median_R_Gamma": float(family_residuals["residual_field_strength"].median()),
            "median_DH1": float(family_residuals["entropy_deficit_at_tau_1"].median()),
            "R_Gamma_DH1_Pearson": pearson_residual,
            "R_Gamma_DH1_Spearman": spearman_residual,
            "median_gamma_onset_P": float(family_residuals["gamma_onset_P"].median()),
            "median_gamma_onset_primary": float(
                family_residuals["gamma_onset_primary"].median()),
            "median_onset_over_gamma_c": float((
                family_residuals["gamma_onset_primary"] /
                family_residuals["gamma_c_minus"]).median()),
            "MAD_log_onset_over_gamma_c": float(np.median(np.abs(np.log(
                family_residuals["gamma_onset_primary"] /
                family_residuals["gamma_c_minus"])))),
            "num_unique_onset_ratios": int(np.unique(np.round(
                family_residuals["gamma_onset_primary"] /
                family_residuals["gamma_c_minus"], 10)).size),
            "fraction_at_modal_onset_ratio": float(pd.Series(np.round(
                family_residuals["gamma_onset_primary"] /
                family_residuals["gamma_c_minus"], 10)).value_counts(
                    normalize=True).iloc[0]),
        })
    family_summary = pd.DataFrame(rows)
    family_summary.to_csv(
        output_dir / "transition_synthetic_family_summary.csv", index=False)
    condition_rows = []
    for (family, target_degree), group in residuals.groupby(
            ["graph_family", "target_mean_degree"]):
        curves = family_best[(family_best["graph_family"] == family) &
                             np.isclose(family_best["target_mean_degree"],
                                        target_degree)]
        onset_pearson, onset_spearman = safe_correlations(
            group["gamma_c_minus"], group["gamma_onset_primary"])
        residual_pearson, residual_spearman = safe_correlations(
            group["residual_field_strength"],
            group["entropy_deficit_at_tau_1"])
        raw_variance = curve_dispersion(curves, None, "entropy_deficit")
        normalized_variance = curve_dispersion(
            curves, "gamma_c_minus", "entropy_deficit")
        condition_rows.append({
            "graph_family": family, "target_mean_degree": target_degree,
            "num_graphs": int(len(group)),
            "median_mean_original_degree": float(group["mean_original_degree"].median()),
            "median_original_degree_cv": float(group["original_degree_cv"].median()),
            "median_transitivity": float(group["transitivity"].median()),
            "median_R_Gamma": float(group["residual_field_strength"].median()),
            "median_DH1": float(group["entropy_deficit_at_tau_1"].median()),
            "R_Gamma_DH1_Pearson": residual_pearson,
            "R_Gamma_DH1_Spearman": residual_spearman,
            "onset_Pearson": onset_pearson, "onset_Spearman": onset_spearman,
            "curve_metric": "entropy_deficit",
            "variance_reduction": float(
                1.0 - normalized_variance / raw_variance),
        })
    for target_degree, group in residuals.groupby("target_mean_degree"):
        graph_ids = set(group["graph_id"])
        curves = family_best[family_best["graph_id"].isin(graph_ids)]
        onset_pearson, onset_spearman = safe_correlations(
            group["gamma_c_minus"], group["gamma_onset_primary"])
        residual_pearson, residual_spearman = safe_correlations(
            group["residual_field_strength"],
            group["entropy_deficit_at_tau_1"])
        raw_variance = curve_dispersion(curves, None, "entropy_deficit")
        normalized_variance = curve_dispersion(
            curves, "gamma_c_minus", "entropy_deficit")
        condition_rows.append({
            "graph_family": "all", "target_mean_degree": target_degree,
            "num_graphs": int(len(group)),
            "median_mean_original_degree": float(group["mean_original_degree"].median()),
            "median_original_degree_cv": float(group["original_degree_cv"].median()),
            "median_transitivity": float(group["transitivity"].median()),
            "median_R_Gamma": float(group["residual_field_strength"].median()),
            "median_DH1": float(group["entropy_deficit_at_tau_1"].median()),
            "R_Gamma_DH1_Pearson": residual_pearson,
            "R_Gamma_DH1_Spearman": residual_spearman,
            "onset_Pearson": onset_pearson, "onset_Spearman": onset_spearman,
            "curve_metric": "entropy_deficit",
            "variance_reduction": float(
                1.0 - normalized_variance / raw_variance),
        })
    condition_summary = pd.DataFrame(condition_rows)
    condition_summary.to_csv(
        output_dir / "transition_synthetic_condition_summary.csv", index=False)
    write_synthetic_family_tables(family_summary, output_dir)
    write_synthetic_structure_table(condition_summary, output_dir)
    return residuals, family_summary


def analyze(output_dir: Path, synthetic_design: str = "designed80"):
    runs_path = output_dir / "transition_runs.csv"
    if not runs_path.exists():
        raise FileNotFoundError(f"missing {runs_path}; run --stage run first")
    runs = pd.read_csv(runs_path)
    for column in RUN_COLUMNS:
        if column not in runs:
            runs[column] = np.nan
    runs["gamma_grid"] = runs["gamma_grid"].fillna("normalized")
    gamma_grid_modes = set(runs["gamma_grid"].astype(str))
    if len(gamma_grid_modes) != 1:
        raise AssertionError(f"mixed gamma-grid modes in one result set: {gamma_grid_modes}")
    gamma_grid_mode = next(iter(gamma_grid_modes))
    continuous_onset = gamma_grid_mode == "absolute"
    random_mask = runs["initialization"].astype(str).str.startswith("random_")
    if random_mask.any():
        random_index = runs.loc[random_mask, "initialization"].str.rsplit("_", n=1).str[-1].astype(int)
        runs.loc[random_mask, "initialization_seed"] = (
            runs.loc[random_mask, "seed"].astype(int) + 1009 * random_index
        )
    runs["converged"] = runs["converged"].astype(str).str.lower().eq("true")
    runs = mark_best_found(runs)
    runs.to_csv(runs_path, index=False, columns=RUN_COLUMNS)
    best = runs[runs["best_found"]].copy()

    summaries = []
    for (graph_id, alpha_mode), group in best.groupby(["graph_id", "alpha_mode"]):
        first = group.iloc[0]
        dh_details = estimate_onset_details(
            group, "entropy_deficit", continuous=continuous_onset)
        summaries.append({
            "graph_id": graph_id, "graph_family": first["graph_family"],
            "synthetic_design": first.get("synthetic_design", "none"),
            "target_mean_degree": float(first.get("target_mean_degree", float("nan"))),
            "seed": int(first["seed"]), "n": int(first["n"]), "m": int(first["m"]),
            "num_wedges": int(first["num_wedges"]), "Wmax": int(first["Wmax"]),
            "lambda_min_M": float(first["lambda_min_M"]),
            "lambda_max_M": float(first["lambda_max_M"]),
            "gamma_c_minus": float(first["gamma_c_minus"]),
            "gamma_c_plus": float(first["gamma_c_plus"]),
            "gamma_gersh": float(first["gamma_gersh"]),
            "alpha": float(first["alpha"]), "lambda": float(first["lambda"]),
            "alpha_mode": alpha_mode,
            "gamma_grid": gamma_grid_mode,
            "gamma_onset_DH": dh_details["gamma"],
            "gamma_onset_DH_index": dh_details["index"],
            "gamma_onset_DH_near_boundary": dh_details.get("near_boundary", True),
            "gamma_onset_P": estimate_onset(
                group, "polarization", continuous=continuous_onset),
            "gamma_onset_A": estimate_onset(
                group, "spectral_amplitude", continuous=continuous_onset),
        })
    summary = pd.DataFrame(summaries)
    if not summary.empty:
        summary["onset_P_over_gamma_c_minus"] = summary["gamma_onset_P"] / summary["gamma_c_minus"]
        summary["onset_A_over_gamma_c_minus"] = summary["gamma_onset_A"] / summary["gamma_c_minus"]
        summary["onset_DH_over_gamma_c_minus"] = summary["gamma_onset_DH"] / summary["gamma_c_minus"]
    summary.to_csv(output_dir / "transition_summary.csv", index=False)

    synthetic_residuals, synthetic_family_summary = synthetic_family_analysis(
        summary, best, output_dir, synthetic_design)
    selected_synthetic_ids = set(synthetic_residuals["graph_id"])
    cross = summary[((summary["graph_id"].isin(selected_synthetic_ids)) |
                     (summary["graph_family"] == "real")) &
                    (summary["alpha_mode"] == "balanced")].copy()
    primary_onset = "gamma_onset_DH" if gamma_grid_mode == "absolute" else "gamma_onset_P"
    prediction = prediction_statistics(cross, primary_onset)
    (output_dir / "transition_prediction_statistics.json").write_text(
        json.dumps(prediction, indent=2) + "\n")
    scale_rows = []
    for label, column in (("negative_eigenvalue", "gamma_c_minus"),
                          ("positive_eigenvalue", "gamma_c_plus"),
                          ("gershgorin", "gamma_gersh")):
        onset, scale = cross[primary_onset].to_numpy(float), cross[column].to_numpy(float)
        pearson, spearman = safe_correlations(scale, onset)
        ratio = onset / scale
        valid = np.isfinite(ratio) & (ratio > 0)
        scale_rows.append({
            "scale": label, "onset_metric": primary_onset,
            "Pearson": pearson, "Spearman": spearman,
            "median_onset_over_scale": float(np.median(ratio[valid])) if valid.any() else float("nan"),
            "MAD_log_onset_over_scale": float(np.median(np.abs(np.log(ratio[valid])))) if valid.any() else float("nan"),
            "SD_log_onset_over_scale": float(np.std(np.log(ratio[valid]))) if valid.any() else float("nan"),
        })
    pd.DataFrame(scale_rows).to_csv(output_dir / "transition_scale_comparison.csv", index=False)

    collapse_source = best[(best["graph_id"].isin(selected_synthetic_ids)) &
                           (best["alpha_mode"] == "balanced")]
    collapse = {
        "raw_gamma": curve_dispersion(collapse_source, None, "entropy_deficit"),
        "gamma_over_gamma_c_minus": curve_dispersion(
            collapse_source, "gamma_c_minus", "entropy_deficit"),
        "gamma_over_gamma_c_plus": curve_dispersion(
            collapse_source, "gamma_c_plus", "entropy_deficit"),
        "gamma_over_gamma_gersh": curve_dispersion(
            collapse_source, "gamma_gersh", "entropy_deficit"),
    }
    collapse_polarization = {
        "raw_gamma": curve_dispersion(collapse_source, None, "polarization"),
        "gamma_over_gamma_c_minus": curve_dispersion(
            collapse_source, "gamma_c_minus", "polarization"),
        "gamma_over_gamma_c_plus": curve_dispersion(
            collapse_source, "gamma_c_plus", "polarization"),
        "gamma_over_gamma_gersh": curve_dispersion(
            collapse_source, "gamma_gersh", "polarization"),
    }
    pearson_p, spearman_p = safe_correlations(
        cross["gamma_c_minus"], cross["gamma_onset_P"])
    pearson_dh, spearman_dh = safe_correlations(
        cross["gamma_c_minus"], cross["gamma_onset_DH"])
    pearson_a, spearman_a = safe_correlations(
        cross["gamma_c_minus"], cross["gamma_onset_A"])
    hysteresis = {}
    continuation = runs[runs["continuation_direction"].isin(["cooling", "heating"])]
    for (graph_id, alpha_mode), group in continuation.groupby(["graph_id", "alpha_mode"]):
        cooling = group[group["continuation_direction"] == "cooling"][["tau", "polarization"]]
        heating = group[group["continuation_direction"] == "heating"][["tau", "polarization"]]
        paired = cooling.merge(heating, on="tau", suffixes=("_cooling", "_heating"))
        if not paired.empty:
            delta = np.abs(paired["polarization_cooling"] - paired["polarization_heating"])
            hysteresis[f"{graph_id}|{alpha_mode}"] = {
                "max_abs_delta_P": float(delta.max()),
                "mean_abs_delta_P": float(delta.mean()),
            }

    # Tighter-tolerance sensitivity: paired metric differences at representative points.
    tight = runs[runs["initialization"] == "tolerance_check"]
    tolerance_differences = []
    for _, row in tight.iterrows():
        candidates = runs[(runs["graph_id"] == row["graph_id"]) &
                          (runs["alpha_mode"] == row["alpha_mode"]) &
                          np.isclose(runs["tau"], row["tau"]) &
                          (runs["initialization"] == "spectral_plus") &
                          (runs["tolerance"] > row["tolerance"])]
        if not candidates.empty:
            base = candidates.iloc[0]
            tolerance_differences.append(abs(float(row["polarization"]) - float(base["polarization"])))

    analysis = {
        "cross_graph_scope": "balanced-field real and synthetic graphs",
        "num_cross_graph_conditions": int(len(cross)),
        "prediction_statistics": prediction,
        "collapse_metric": "entropy_deficit",
        "collapse_variance": collapse,
        "collapse_variance_polarization": collapse_polarization,
        "negative_scale_onset_correlation": {
            "entropy_deficit": {"Pearson": pearson_dh, "Spearman": spearman_dh},
            "polarization": {"Pearson": pearson_p, "Spearman": spearman_p},
            "spectral_amplitude": {"Pearson": pearson_a, "Spearman": spearman_a},
        },
        "synthetic_family_analysis": synthetic_family_summary.to_dict("records"),
        "empirical_onset_quantization": ({
            "warning": ("The onset estimator selects the same normalized-temperature "
                        "grid point for most graphs; onset correlations are therefore "
                        "not independent evidence for the spectral scale."),
            "all_graphs_num_unique_ratios": int(synthetic_family_summary.loc[
                synthetic_family_summary["family"] == "All",
                "num_unique_onset_ratios"].iloc[0]),
            "all_graphs_fraction_at_modal_ratio": float(synthetic_family_summary.loc[
                synthetic_family_summary["family"] == "All",
                "fraction_at_modal_onset_ratio"].iloc[0]),
        } if not synthetic_family_summary.empty else None)
        if gamma_grid_mode == "normalized" else {
            "warning": None,
            "note": ("All graphs were optimized on the same absolute-gamma grid; "
                     "gamma_c was used only after optimization as a predictor."),
        },
        "gamma_grid_validation": {
            "mode": gamma_grid_mode,
            "num_unique_gamma_vectors": int(runs.groupby(
                ["graph_id", "alpha_mode"])["gamma"].apply(
                    lambda values: tuple(sorted(set(np.round(values, 14))))).nunique()),
            "num_gamma_values": int(runs["gamma"].nunique()),
            "gamma_min": float(runs["gamma"].min()),
            "gamma_max": float(runs["gamma"].max()),
            "num_DH_onsets_near_boundary": int(
                summary["gamma_onset_DH_near_boundary"].astype(bool).sum()),
        },
        "hysteresis": hysteresis,
        "convergence": {
            "num_runs": int(len(runs)),
            "num_converged": int(runs["converged"].sum()),
            "num_nonconverged": int((~runs["converged"]).sum()),
            "num_tau_conditions_without_converged_solution": int(
                sum(not group["converged"].any() for _, group in runs.groupby(
                    ["graph_id", "alpha_mode", "gamma"]))),
        },
        "tolerance_check_max_abs_delta_P": max(tolerance_differences) if tolerance_differences else None,
        "tau_grid": TAUS.tolist() if gamma_grid_mode == "normalized" else None,
        "absolute_gamma_grid": (sorted(runs["gamma"].unique().tolist())
                                if gamma_grid_mode == "absolute" else None),
        "histogram_bins": HIST_BINS.tolist(),
    }
    (output_dir / "transition_analysis.json").write_text(json.dumps(analysis, indent=2))
    write_real_latex_table(summary, output_dir / "transition_real_table.tex")
    verify_cycle_results(best, output_dir)
    return runs, summary


def write_real_latex_table(summary: pd.DataFrame, path: Path):
    real = summary[(summary["graph_family"] == "real") & (summary["alpha_mode"] == "paper")]
    lines = [
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Dataset & $\xi_-$ & $\xi_+$ & $|\mathcal W_{\max}|$ & $\gamma_c^-$ & $\widehat\gamma_{c,P}$ & $\widehat\gamma_{c,A}$ & $\widehat\gamma_{c,P}/\gamma_c^-$ \\",
        r"\midrule",
    ]
    for _, row in real.sort_values("graph_id").iterrows():
        # Escaped outside the f-string: a backslash inside an f-string
        # expression is only legal from Python 3.12 (PEP 701), and this package
        # pins 3.10.
        graph_id = row["graph_id"].replace("_", r"\_")
        lines.append(
            f"{graph_id} & {row['lambda_min_M']:.3f} & "
            f"{row['lambda_max_M']:.3f} & {int(row['Wmax'])} & {row['gamma_c_minus']:.4g} & "
            f"{row['gamma_onset_P']:.4g} & {row['gamma_onset_A']:.4g} & "
            f"{row['onset_P_over_gamma_c_minus']:.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n")


def write_synthetic_family_tables(family_summary: pd.DataFrame,
                                  output_dir: Path):
    onset_is_dh = (not family_summary.empty and
                   family_summary["onset_metric"].eq("gamma_onset_DH").all())
    onset_symbol = r"D_H" if onset_is_dh else "P"
    spectral_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Spectral-scale robustness across synthetic graph families.}",
        r"\label{tab:spectral-random}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Family & Graphs & Pearson & Spearman & Var.\ reduction \\",
        r"\midrule",
    ]
    residual_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Residual-field behavior across synthetic graph families.}",
        r"\label{tab:residual-random}",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Family & Graphs & Median $R_\Gamma$ & Median $D_H(1)$ & Pearson & Spearman \\",
        r"\midrule",
    ]
    crossover_lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{Empirical ${onset_symbol}$ crossover by synthetic graph family.}}",
        r"\label{tab:crossover-random}",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        rf"Family & Median $\widehat\gamma_{{c,{onset_symbol}}}$ & Median $\widehat\gamma_{{c,{onset_symbol}}}/\gamma_c$ & MAD log-ratio \\",
        r"\midrule",
    ]
    for _, row in family_summary.iterrows():
        spectral_lines.append(
            f"{row['family']} & {int(row['num_graphs'])} & "
            f"{row['onset_Pearson']:.3f} & {row['onset_Spearman']:.3f} & "
            f"{100.0 * row['variance_reduction']:.0f}\\%" + r" \\")
        residual_lines.append(
            f"{row['family']} & {int(row['num_graphs'])} & "
            f"{row['median_R_Gamma']:.3f} & "
            f"{row['median_DH1']:.3f} & "
            f"{row['R_Gamma_DH1_Pearson']:.3f} & "
            f"{row['R_Gamma_DH1_Spearman']:.3f}" + r" \\")
        crossover_lines.append(
            f"{row['family']} & {row['median_gamma_onset_primary']:.3g} & "
            f"{row['median_onset_over_gamma_c']:.3f} & "
            f"{row['MAD_log_onset_over_gamma_c']:.3f}" + r" \\")
    endings = [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    spectral_lines.extend(endings)
    residual_lines.extend(endings)
    crossover_lines.extend(endings)
    (output_dir / "transition_synthetic_family_table.tex").write_text(
        "\n".join(spectral_lines) + "\n")
    (output_dir / "transition_synthetic_residual_table.tex").write_text(
        "\n".join(residual_lines) + "\n")
    (output_dir / "transition_synthetic_crossover_table.tex").write_text(
        "\n".join(crossover_lines) + "\n")


def write_synthetic_structure_table(condition_summary: pd.DataFrame,
                                    output_dir: Path):
    labels = {"er": "ER", "sbm": "SBM", "ba": "BA",
              "rgg": "RGG", "pa": "PA"}
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Structural diagnostics for the controlled synthetic design.}",
        r"\label{tab:synthetic-structure}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Family & Target $\bar k$ & Actual $\bar k$ & Degree CV & Transitivity \\",
        r"\midrule",
    ]
    structural_rows = condition_summary[
        condition_summary["graph_family"] != "all"].copy()
    order = {"er": 0, "sbm": 1, "ba": 2, "rgg": 3, "pa": 4}
    structural_rows["family_order"] = structural_rows["graph_family"].map(order)
    structural_rows = structural_rows.sort_values(
        ["family_order", "target_mean_degree"])
    for _, row in structural_rows.iterrows():
        lines.append(
            f"{labels.get(row['graph_family'], row['graph_family'])} & "
            f"{row['target_mean_degree']:.0f} & "
            f"{row['median_mean_original_degree']:.2f} & "
            f"{row['median_original_degree_cv']:.3f} & "
            f"{row['median_transitivity']:.3f}" + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (output_dir / "transition_synthetic_structure_table.tex").write_text(
        "\n".join(lines) + "\n")


def verify_cycle_results(best: pd.DataFrame, output_dir: Path):
    cycles = best[best["graph_family"] == "even_cycle"].copy()
    if cycles.empty:
        return
    cycles["theory_A"] = cycles["tau"].map(theoretical_cycle_amplitude)
    cycles["theory_P"] = cycles["theory_A"] ** 2
    cycles.to_csv(output_dir / "transition_exact_cycles.csv", index=False)
    # Avoid over-weighting critical slowing down immediately below tau=1.
    check = cycles[(cycles["tau"] <= 0.95) | (cycles["tau"] >= 1.05)]
    max_error = float(np.max(np.abs(check["spectral_amplitude"] - check["theory_A"])))
    if max_error > 0.08:
        raise AssertionError(
            f"exact-cycle optimizer disagrees with analytic branch: max |A-a|={max_error:.3g}"
        )


def run(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    grid_mode = getattr(args, "gamma_grid", "normalized")
    grid_values = (np.geomspace(args.gamma_min, args.gamma_max, args.gamma_points)
                   if grid_mode == "absolute" else TAUS)
    config = {
        "gamma_grid": grid_mode,
        "grid_values": [float(value) for value in grid_values],
        "grid_values_are": "gamma" if grid_mode == "absolute" else "tau",
        "mode": args.mode, "components": list(args.components),
        "synthetic_design": args.synthetic_design, "seed": args.seed,
        "max_iterations": args.max_iterations, "tolerance": args.tolerance,
        "tight_check": bool(args.tight_check),
        "real_balanced_comparison": bool(args.real_balanced_comparison),
    }
    config_name = (f"transition_retry_config_iter{args.max_iterations}.json"
                   if getattr(args, "retry_unconverged", False)
                   else "transition_run_config.json")
    (output_dir / config_name).write_text(
        json.dumps(config, indent=2) + "\n")
    cache_dir = output_dir / "cache"
    runs_path = output_dir / "transition_runs.csv"
    existing = pd.read_csv(runs_path) if runs_path.exists() and not args.overwrite else pd.DataFrame(columns=RUN_COLUMNS)
    if not existing.empty:
        existing_mode = (set(existing["gamma_grid"].astype(str))
                         if "gamma_grid" in existing else {"normalized"})
        if existing_mode != {grid_mode}:
            raise AssertionError(
                f"cannot resume {grid_mode} run from {existing_mode} results")
    retry_unconverged = bool(getattr(args, "retry_unconverged", False))
    if retry_unconverged and existing.empty:
        raise FileNotFoundError("--retry-unconverged requires an existing run table")
    completed = set(existing["graph_id"].astype(str)) if not existing.empty else set()
    combined = existing.copy()
    for meta, graph in suite(args.mode, args.datasets, args.seed, args.components,
                             synthetic_design=args.synthetic_design):
        graph_id = meta["graph_id"]
        if retry_unconverged:
            graph_existing = combined[combined["graph_id"] == graph_id].copy()
            graph_existing["converged"] = graph_existing["converged"].astype(
                str).str.lower().eq("true")
            condition_ok = graph_existing.groupby("gamma")["converged"].any()
            missing_gammas = sorted(condition_ok.index[~condition_ok].astype(float))
            if not missing_gammas:
                print(f"[retry-skip] {graph_id}: every gamma has a converged start")
                continue
            args.absolute_gamma_values = missing_gammas
            print(f"[retry] {graph_id}: {len(missing_gammas)} gamma values", flush=True)
        elif graph_id in completed:
            print(f"[resume] {meta['graph_id']} already present")
            continue
        else:
            print(f"[run] {meta['graph_id']}: n={graph['n']}, m={graph['m']}", flush=True)
        rows = run_graph(meta, graph, args, cache_dir)
        if not rows:
            continue
        new_rows = pd.DataFrame(rows)
        if retry_unconverged:
            replace = ((combined["graph_id"] == graph_id) &
                       combined["gamma"].isin(missing_gammas))
            combined = pd.concat([combined.loc[~replace], new_rows], ignore_index=True)
        else:
            combined = pd.concat([combined, new_rows], ignore_index=True)
        combined.to_csv(runs_path, index=False, columns=RUN_COLUMNS)
        print(f"[saved] {len(rows)} runs for {graph_id}", flush=True)
    if hasattr(args, "absolute_gamma_values"):
        del args.absolute_gamma_values
    if not runs_path.exists():
        pd.DataFrame(columns=RUN_COLUMNS).to_csv(runs_path, index=False)


def plot(output_dir: Path):
    import plotting
    plotting.plot_transition_files(output_dir)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--stage", choices=("run", "analyze", "plot", "all"), default="all")
    parser.add_argument("--datasets", nargs="*", default=[], choices=REAL_DATASETS)
    parser.add_argument("--components", nargs="+", choices=("cycles", "real", "synthetic"),
                        default=["cycles", "real", "synthetic"],
                        help="run a subset while keeping quick/full definitions unchanged")
    parser.add_argument("--synthetic-design", choices=("designed80", "legacy90"),
                        default="designed80",
                        help="controlled four-family design or the earlier heterogeneous suite")
    parser.add_argument("--seed", type=int, default=130)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--retry-unconverged", action="store_true",
                        help="rerun only graph-gamma cells with no converged start")
    parser.add_argument(
        "--real-balanced-comparison", action="store_true",
        help=("for real graphs, run only balanced alpha with the same three "
              "independent starts used by the full synthetic comparison; "
              "omit paper-alpha and continuation paths"))
    parser.add_argument("--output-dir", default=str(Path(__file__).parent / "results" / "transition"))
    parser.add_argument("--max-iterations", type=int, default=1000)
    parser.add_argument("--tolerance", type=float, default=1e-8)
    parser.add_argument("--gamma-grid", choices=("normalized", "absolute"),
                        default="normalized",
                        help="normalized uses gamma=tau*gamma_c; absolute uses one fixed grid")
    parser.add_argument("--gamma-min", type=float,
                        default=ABSOLUTE_GAMMA_DEFAULTS[0])
    parser.add_argument("--gamma-max", type=float,
                        default=ABSOLUTE_GAMMA_DEFAULTS[1])
    parser.add_argument("--gamma-points", type=int,
                        default=ABSOLUTE_GAMMA_DEFAULTS[2])
    parser.add_argument("--cycle-min-iterations", type=int, default=500,
                        help="guard against false convergence of the tiny symmetric perturbation")
    parser.add_argument("--tight-check", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    if args.gamma_grid == "absolute":
        if not 0 < args.gamma_min < args.gamma_max:
            parser.error("absolute gamma grid requires 0 < gamma-min < gamma-max")
        if args.gamma_points < 7:
            parser.error("absolute gamma grid requires at least 7 points")
    return args


def main(argv=None):
    args = parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)
    output_dir = Path(args.output_dir)
    if args.stage in {"run", "all"}:
        run(args)
    if args.stage in {"analyze", "all"}:
        analyze(output_dir, synthetic_design=args.synthetic_design)
    if args.stage in {"plot", "all"}:
        plot(output_dir)
    print(f"Transition experiment outputs: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
