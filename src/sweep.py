#!/usr/bin/env python3
"""
Parameter sweep over λ (lambd) and γ (gamma) for ESPRESSO.

α = 1.0 and k = 1.0 are fixed throughout.

For each (dataset, λ, γ) combination ESPRESSO is run once and the following
metrics are recorded:

  mean_p          mean edge probability  (softness of output)
  frac_strong     fraction of edges with p_e > 0.5
  auc_roc_stc     AUC-ROC of p_e vs greedy STC labeling  (structural coherence)
  auc_roc_w25     AUC-ROC of p_e vs top-25%% dataset-weight label (volume alignment)
  brier_stc       Brier score vs greedy STC labeling
  spearman_w      Spearman ρ between p_e and continuous w

Results are written to results/gamma_free/sweep_results_<timestamp>.csv
(alongside the per-cell histogram JSON logs in the same directory).

Usage
-----
    python sweep.py                        # full grid, all datasets
    python sweep.py --datasets college_msg # single dataset (faster)
    python sweep.py --lambdas 0.1 0.25 0.5 --gammas 0.25 0.5 1.0
"""

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from common import LARGE_DATASETS, import_hyphenated, p_histogram_summary
from espresso import StochasticWeakEdgeOptimizer
from stc_baselines import DATASETS, greedy_stc, load_graph_and_weights

# The gamma-free sweep runs an in-process, unbounded (alpha, lambd, gamma)
# grid of both NoLips and Adam -- default to the small datasets only, since
# DATASETS now also includes hollywood/pokec/bio-mouse-gene/twitch_gamers/
# gemsec_facebook/wiki-talk, none of which are safe to sweep unguarded.
SMALL_DATASETS = [d for d in DATASETS if d not in LARGE_DATASETS]

NESpressoNL = import_hyphenated("nespresso_module", "n-espresso.py").NESpressoNL

GAMMA_FREE_DIR = Path(__file__).parent / "results" / "gamma_free"
OUT_CSV = GAMMA_FREE_DIR / "sweep_results.csv"

# ---------------------------------------------------------------------------
# Default grid
# ---------------------------------------------------------------------------

DEFAULT_LAMBDAS = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
DEFAULT_GAMMAS  = [0.1,  0.25, 0.5,  1.0, 2.0]

FIXED_ALPHA = 1.0
FIXED_K     = 1.0

OPTIMIZE_KWARGS = dict(
    learning_rate=0.005,
    iterations=5000,
    tol=1e-7,
    verbose=False,
)

FIELDNAMES = [
    "dataset", "method", "lambd", "gamma",
    "n_edges", "runtime_s",
    "mean_p", "std_p", "frac_strong", "decisiveness",
    "auc_roc_stc", "brier_stc",
    "auc_roc_w25", "auc_pr_w25",
    "spearman_w", "spearman_pval",
    "gamma_threshold", "below_guarantee", "converged", "iterations",
    "final_objective",
]

# N-ESPRESSO's max_iter ceiling for the gamma-free sweep -- same as the rest of
# this plan's small-dataset N-ESPRESSO runs.
NESPRESSO_MAX_ITER = 5000
NESPRESSO_ERR_ACC = 1e-4

NAN = float("nan")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load(dataset_name: str):
    args = SimpleNamespace(dataset=dataset_name, input=None)
    return load_graph_and_weights(args)


def _fmt(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    return f"{v:.6f}" if isinstance(v, float) else str(v)


def _safe_auc(labels, scores):
    if labels.sum() == 0 or labels.sum() == len(labels):
        return NAN
    return roc_auc_score(labels, scores)


def _safe_pr(labels, scores):
    if labels.sum() == 0 or labels.sum() == len(labels):
        return NAN
    return average_precision_score(labels, scores)


def _safe_brier(labels, scores):
    if labels.sum() == 0 or labels.sum() == len(labels):
        return NAN
    return brier_score_loss(labels, scores)


# ---------------------------------------------------------------------------
# Per-cell runner
# ---------------------------------------------------------------------------

def _shared_metrics(p_arr, w_arr, stc_labels_arr, runtime, iterations_used, iterations_cap, final_objective=None):
    mean_p      = float(p_arr.mean())
    std_p       = float(p_arr.std())
    frac_strong = float((p_arr > 0.5).mean())
    decisiveness = float(((p_arr <= 0.1) | (p_arr >= 0.9)).mean())

    auc_roc_stc = _safe_auc(stc_labels_arr, p_arr)
    brier_stc   = _safe_brier(stc_labels_arr, p_arr)

    thresh_w25 = np.percentile(w_arr, 75)
    labels_w25 = (w_arr >= thresh_w25).astype(int)
    auc_roc_w25 = _safe_auc(labels_w25, p_arr)
    auc_pr_w25  = _safe_pr(labels_w25, p_arr)

    rho, pval = spearmanr(p_arr, w_arr)

    return dict(
        runtime_s=runtime,
        mean_p=mean_p,
        std_p=std_p,
        frac_strong=frac_strong,
        decisiveness=decisiveness,
        auc_roc_stc=auc_roc_stc,
        brier_stc=brier_stc,
        auc_roc_w25=auc_roc_w25,
        auc_pr_w25=auc_pr_w25,
        spearman_w=float(rho),
        spearman_pval=float(pval),
        converged=bool(iterations_used < iterations_cap),
        iterations=int(iterations_used),
        final_objective=float(final_objective) if final_objective is not None else NAN,
    )


def run_cell(G: nx.Graph, edges: list, w_arr: np.ndarray, stc_arr: np.ndarray,
             lambd: float, gamma: float) -> tuple:
    """Run one Adam (λ, γ) combination. Returns (metrics_dict, p_arr)."""

    opt = StochasticWeakEdgeOptimizer(
        G,
        lambd=lambd,
        gamma=gamma,
        alpha_wk=FIXED_ALPHA,
        k_power=FIXED_K,
        reg_type="entropy",
    )

    t0 = time.time()
    p_dict, _, history = opt.optimize(**OPTIMIZE_KWARGS)
    runtime = time.time() - t0

    p_arr = np.array([p_dict.get(e, 0.5) for e in edges])
    metrics = _shared_metrics(p_arr, w_arr, stc_arr, runtime,
                               len(history), OPTIMIZE_KWARGS["iterations"],
                               final_objective=history[-1] if history else None)
    return metrics, p_arr


def run_cell_nespresso(G: nx.Graph, edges: list, w_arr: np.ndarray, stc_arr: np.ndarray,
                        lambd: float, gamma: float) -> tuple:
    """Run one N-ESPRESSO (λ, γ) combination with γ forced via gamma_override
    (which breaks the convergence guarantee outside its valid range -- that is
    the point of this sweep). Returns (metrics_dict, p_arr)."""

    opt = NESpressoNL(
        graph=G,
        alpha=FIXED_ALPHA,
        lambd=lambd,
        p0val=0.05,
        err_acc=NESPRESSO_ERR_ACC,
        max_iter=NESPRESSO_MAX_ITER,
        gamma_override=gamma,
    )

    t0 = time.time()
    p_dict, _, history = opt.optimize(verbose=False)
    runtime = time.time() - t0

    p_arr = np.array([p_dict[e] for e in edges])
    metrics = _shared_metrics(p_arr, w_arr, stc_arr, runtime,
                               len(history), NESPRESSO_MAX_ITER,
                               final_objective=history[-1] if history else None)
    return metrics, p_arr


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

RUNNERS = {"adam": run_cell, "nespresso": run_cell_nespresso}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sweep λ and γ for ESPRESSO (α=1, k=1 fixed). Also runs "
                    "N-ESPRESSO across the same grid via gamma_override -- "
                    "outside N-ESPRESSO's theoretical γ threshold this breaks "
                    "the convexity guarantee, which is exactly what this sweep "
                    "is meant to explore.")
    parser.add_argument("--datasets", nargs="+", choices=list(DATASETS),
                        default=SMALL_DATASETS,
                        help="Datasets to include (default: small datasets only, "
                             "excludes LARGE_DATASETS -- pass explicitly to sweep a "
                             "large dataset, e.g. --datasets pokec)")
    parser.add_argument("--lambdas", nargs="+", type=float,
                        default=DEFAULT_LAMBDAS,
                        help="λ values to sweep")
    parser.add_argument("--gammas", nargs="+", type=float,
                        default=DEFAULT_GAMMAS,
                        help="γ values to sweep")
    parser.add_argument("--methods", nargs="+", choices=list(RUNNERS),
                        default=list(RUNNERS),
                        help="Which method(s) to sweep (default: both)")
    parser.add_argument("--extra-gammas", nargs="*", type=float, default=[],
                        help="Extra γ values to add to the grid for every "
                             "dataset/method (e.g. a spectrally-derived γ from "
                             "gamma_bound_tightness.py, so its p_final is "
                             "guaranteed to be in this sweep's logs)")
    parser.add_argument("--out", default=None,
                        help="Output CSV path (default: sweep_results_<timestamp>.csv, "
                             "so successive runs never overwrite each other's logs)")
    parser.add_argument("--p-final-dir", default=str(GAMMA_FREE_DIR),
                        help="Directory to save per-cell p_final JSON logs "
                             "(the 'gamma_free' naming convention)")
    args = parser.parse_args()

    lambdas  = sorted(args.lambdas)
    gammas   = sorted(set(args.gammas) | set(args.extra_gammas))
    datasets = args.datasets
    methods  = args.methods
    n_total  = len(datasets) * len(methods) * len(lambdas) * len(gammas)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    # Timestamped like the per-dataset JSON logs below, so a later run (e.g. a
    # quick smoke test) never silently clobbers an earlier full-grid CSV.
    out_path = args.out if args.out is not None else str(OUT_CSV.with_name(f"sweep_results_{stamp}.csv"))

    print(f"Sweep: {len(lambdas)} λ values × {len(gammas)} γ values "
          f"× {len(datasets)} datasets × {len(methods)} methods = {n_total} runs")
    print(f"λ: {lambdas}")
    print(f"γ: {gammas}")
    print(f"Methods: {methods}")
    print(f"Output: {out_path}\n")

    done = 0
    t_start = time.time()
    p_final_root = Path(args.p_final_dir)
    p_final_root.mkdir(parents=True, exist_ok=True)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()

        for dataset in datasets:
            print(f"{'─'*50}")
            print(f"Dataset: {dataset}")
            G, weights_w = _load(dataset)
            n_edges = G.number_of_edges()
            edges   = sorted(weights_w.keys())
            w_arr   = np.array([weights_w[e] for e in edges])

            # precompute greedy STC once per dataset (w-priority, reused for all cells)
            print(f"  Precomputing greedy STC baseline...", end=" ", flush=True)
            stc_labels = greedy_stc(G, weights_w)
            stc_arr = np.array([stc_labels[e] for e in edges], dtype=int)
            print("done")

            # W_max is gamma-independent (structural only) -- compute once per
            # dataset to get the theoretical guaranteed-convexity threshold at
            # each λ: gamma_threshold(λ) = λ*W_max/4 + delta.
            w_max = NESpressoNL(graph=G, alpha=FIXED_ALPHA, lambd=lambdas[0]).W_max
            nespresso_delta = 0.01  # NESpressoNL's default `delta`

            ds_dir = p_final_root / dataset
            ds_dir.mkdir(parents=True, exist_ok=True)
            p_final_logs = {m: {} for m in methods}
            # Compact per-cell histograms (bin counts, not the raw m-length p
            # vector) -- computed for EVERY cell, unlike p_final_logs below.
            p_hist_logs = {m: {} for m in methods}

            for method in methods:
                runner = RUNNERS[method]
                for lambd in lambdas:
                    gamma_threshold = lambd * w_max / 4.0 + nespresso_delta
                    for gamma in gammas:
                        done += 1
                        elapsed = time.time() - t_start
                        eta = (elapsed / done) * (n_total - done) if done > 1 else 0
                        print(f"  [{done:3d}/{n_total}] {method:9s} λ={lambd:.4f}  γ={gamma:.4f}  "
                              f"(elapsed {elapsed:.0f}s  ETA {eta:.0f}s)",
                              end=" ", flush=True)

                        metrics, p_arr = runner(G, edges, w_arr, stc_arr, lambd, gamma)
                        metrics["gamma_threshold"] = gamma_threshold
                        metrics["below_guarantee"] = bool(gamma < gamma_threshold)

                        print(f"→ mean_p={metrics['mean_p']:.3f}  "
                              f"auc_stc={metrics['auc_roc_stc']:.3f}  "
                              f"rt={metrics['runtime_s']:.1f}s")

                        row = {"dataset": dataset, "method": method,
                               "lambd": lambd, "gamma": gamma, "n_edges": n_edges}
                        row.update({k: _fmt(v) for k, v in metrics.items()})
                        writer.writerow(row)
                        f.flush()   # write incrementally so partial results are safe

                        p_hist_logs[method][f"{lambd},{gamma}"] = p_histogram_summary(
                            p_arr, iterations=metrics["iterations"], converged=metrics["converged"],
                            final_objective=metrics["final_objective"])

                        # Full p_final is only saved for cells whose gamma was
                        # explicitly requested via --extra-gammas (e.g. the
                        # bound/spectral gammas from gamma_bound_tightness.py,
                        # needed by `plotting.py --kind gamma_decisiveness`)
                        # -- saving it for EVERY cell blows up the
                        # output even on small graphs, given the size of this
                        # grid. Every cell still gets a compact p_summary.
                        if gamma in args.extra_gammas:
                            p_final_logs[method][f"{lambd},{gamma}"] = {
                                f"{u},{v}": float(p) for (u, v), p in zip(edges, p_arr)
                            }

            for method in methods:
                hist_path = ds_dir / f"sweep_{method}_hist_{stamp}.json"
                with open(hist_path, "w") as jf:
                    json.dump(p_hist_logs[method], jf)
                if p_final_logs[method]:
                    out_path = ds_dir / f"sweep_{method}_{stamp}.json"
                    with open(out_path, "w") as jf:
                        json.dump(p_final_logs[method], jf)

    total_time = time.time() - t_start
    print(f"\nDone. {n_total} runs in {total_time:.0f}s  ({total_time/n_total:.1f}s/run)")
    print(f"Results written to {out_path}")


if __name__ == "__main__":
    main()
