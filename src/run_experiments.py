#!/usr/bin/env python3
"""
Run all experiments across all datasets and write results to results.csv.

CSV schema
----------
dataset       : bitcoin_otc | college_msg | eu_email
experiment    : espresso_vs_weights | espresso_vs_stc | stc_stats | informed_stc
method        : source of the binary/continuous signal being evaluated or described
p_source      : n-espresso | espresso-adam  (which p_e signal a row uses; only set
                for espresso_vs_weights/espresso_vs_stc -- informed_stc/stc_stats
                are N-ESPRESSO-only, see )
weight_src    : w  (dataset weight)  |  p_e  (ESPRESSO probability)
threshold     : top-50% | top-25% | top-10% | direct | -
n_edges       : total undirected edges
n_strong      : edges labeled strong  (NaN for pure-eval rows)
prevalence    : n_strong / n_edges
spearman_rho  : rank corr of p_e vs continuous w  (espresso_vs_weights only)
auc_roc       : AUROC of predictor vs binary label
auc_pr        : average precision (PR-AUC)
brier         : Brier score E[(pred-label)^2]
jaccard       : Jaccard(strong_w, strong_p)  (stc_stats / informed_stc rows)
notes         : free text  (n_communities, n_conflicts, runtime, ...)
"""

import argparse
import csv
import time
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from common import LARGE_DATASETS, import_hyphenated, load_nespresso_grid_cell
from espresso import StochasticWeakEdgeOptimizer
from stc_baselines import (
    DATASETS,
    bucketing_stc,
    greedy_stc,
    load_graph_and_weights,
    vertex_cover_stc,
)

NESpressoNL = import_hyphenated("nespresso_module", "n-espresso.py").NESpressoNL

OUT_CSV = Path(__file__).parent / "results" / "q1q3" / "results_q1q3.csv"

PERCENTILES = [50, 75, 90]

# N-ESPRESSO's real operating surface is (alpha, lambd); gamma is derived by
# default. These are just the argparse defaults -- override via --alpha/--lambd
# /--gamma-override for a different operating point (e.g. Q2's hard-STC
# alignment point, alpha=1.0/lambd=0.05/gamma=0.1).
OPERATING_ALPHA = 1.0
OPERATING_LAMBDA = 0.25

NESPRESSO_KWARGS = dict(p0val=0.05, err_acc=1e-4, max_iter=5000)
OPTIMIZE_KWARGS = dict(
    learning_rate=0.005,
    iterations=5000,
    tol=1e-7,
    verbose=False,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

NAN = float("nan")

FIELDNAMES = [
    "dataset", "experiment", "method", "p_source", "weight_src", "threshold",
    "n_edges", "n_strong", "prevalence",
    "spearman_rho", "auc_roc", "auc_pr", "brier",
    "jaccard", "notes",
]


def _row(**kw):
    base = {f: "" for f in FIELDNAMES}
    base.update(kw)
    return base


def _fmt(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    if isinstance(v, float):
        return f"{v:.6f}"
    return str(v)


def _metrics(pred: np.ndarray, labels: np.ndarray):
    """Return (auc_roc, auc_pr, brier) or NaNs if degenerate."""
    if labels.sum() == 0 or labels.sum() == len(labels):
        return NAN, NAN, NAN
    return (
        roc_auc_score(labels, pred),
        average_precision_score(labels, pred),
        brier_score_loss(labels, pred),
    )


def _jaccard(a: dict, b: dict) -> float:
    sa = {e for e, l in a.items() if l == 1}
    sb = {e for e, l in b.items() if l == 1}
    u = sa | sb
    return len(sa & sb) / len(u) if u else 1.0


def _load(dataset_name: str):
    args = SimpleNamespace(dataset=dataset_name, input=None)
    return load_graph_and_weights(args)


# ---------------------------------------------------------------------------
# Run N-ESPRESSO (primary) and Adam (secondary, same objective/gamma)
# ---------------------------------------------------------------------------

def run_nespresso(dataset: str, G: nx.Graph, alpha: float, lambd: float,
                   gamma_override: float = None):
    """Return (p_dict, runtime_seconds, gamma, W_max).

    Reuses the matching cell from 's hyperparameter-sensitivity grid
    (results/hyperparam_sensitivity/<dataset>/) if one exists at this exact
    (alpha, lambd) -- avoiding a duplicate N-ESPRESSO run at the same operating
    point. Falls back to a fresh run only if no such cell exists.

    When gamma_override is given, the cache is skipped entirely: it only ever
    holds the auto-derived gamma for a given (alpha, lambd), so reusing it
    here would silently substitute the wrong gamma.
    """
    if gamma_override is None:
        try:
            entry = load_nespresso_grid_cell(dataset, alpha, lambd)
            p_dict = {}
            for key, p in entry["p_final"].items():
                u, v = key.split(",")
                p_dict[tuple(sorted((int(u), int(v))))] = p
            gamma = entry["parameters"]["gamma"]
            W_max = entry["parameters"]["W_max"]
            runtime = entry["metrics"]["runtime_optimization"]
            print("  [reused from hyperparam-sensitivity grid, no fresh N-ESPRESSO run]",
                  end=" ")
            return p_dict, runtime, gamma, W_max
        except KeyError as e:
            print(f"\n  [reuse miss: {e}]\n  Running a fresh N-ESPRESSO...", end=" ")

    opt = NESpressoNL(graph=G, alpha=alpha, lambd=lambd,
                       gamma_override=gamma_override, **NESPRESSO_KWARGS)
    t0 = time.time()
    p_dict, _, _ = opt.optimize(verbose=False)
    return p_dict, time.time() - t0, opt.gamma, opt.W_max


def run_espresso(G: nx.Graph, alpha: float, lambd: float, gamma: float) -> tuple[dict, float]:
    """Return (p_dict {edge: p_e}, runtime_seconds). Uses the SAME (alpha,
    lambd, gamma) as the N-ESPRESSO run so both methods optimize the same
    objective."""
    opt = StochasticWeakEdgeOptimizer(
        G, lambd=lambd, gamma=gamma, alpha_wk=alpha, k_power=1.0, reg_type="entropy")
    t0 = time.time()
    p_dict, _, _ = opt.optimize(**OPTIMIZE_KWARGS)
    return p_dict, time.time() - t0


# ---------------------------------------------------------------------------
# Per-dataset experiment runner
# ---------------------------------------------------------------------------

def run_dataset(dataset: str, writer: csv.DictWriter, alpha: float, lambd: float,
                 gamma_override: float = None) -> None:
    print(f"\n{'='*60}")
    print(f"Dataset: {dataset}")
    print(f"{'='*60}")

    G, weights_w = _load(dataset)
    n_edges = G.number_of_edges()
    edges = sorted(weights_w.keys())
    w_arr = np.array([weights_w[e] for e in edges])
    print(f"  {G.number_of_nodes():,} nodes, {n_edges:,} edges")

    # ------------------------------------------------------------------ #
    # 1. Run N-ESPRESSO (primary) and Adam (secondary, same objective)
    # ------------------------------------------------------------------ #
    print("  Running N-ESPRESSO...", end=" ", flush=True)
    p_dict_n, nesp_rt, gamma, W_max = run_nespresso(dataset, G, alpha, lambd, gamma_override)
    p_arr_n = np.array([p_dict_n.get(e, 0.5) for e in edges])
    print(f"done ({nesp_rt:.1f}s, gamma={gamma:.4f}, W_max={W_max})")

    print("  Running Adam ESPRESSO (same objective)...", end=" ", flush=True)
    p_dict_adam, espresso_rt = run_espresso(G, alpha, lambd, gamma)
    p_arr_adam = np.array([p_dict_adam.get(e, 0.5) for e in edges])
    print(f"done ({espresso_rt:.1f}s)")

    # p_dict/p_arr below is N-ESPRESSO's -- used for Q3 (informed_stc/stc_stats),
    # which stays N-ESPRESSO-only.
    p_dict, p_arr = p_dict_n, p_arr_n

    # ------------------------------------------------------------------ #
    # 2. ESPRESSO vs dataset weights  (continuous w → percentile labels)
    # ------------------------------------------------------------------ #
    for p_source, p_arr_src in [("n-espresso", p_arr_n), ("espresso-adam", p_arr_adam)]:
        rho, rho_pval = spearmanr(p_arr_src, w_arr)
        for pct in PERCENTILES:
            thresh = np.percentile(w_arr, pct)
            labels = (w_arr >= thresh).astype(int)
            roc, pr, brier = _metrics(p_arr_src, labels)
            label_str = f"top-{100-pct:02d}%"
            writer.writerow(_row(
                dataset=dataset,
                experiment="espresso_vs_weights",
                method="espresso",
                p_source=p_source,
                weight_src="w",
                threshold=label_str,
                n_edges=n_edges,
                n_strong=int(labels.sum()),
                prevalence=_fmt(labels.mean()),
                spearman_rho=_fmt(rho),
                auc_roc=_fmt(roc),
                auc_pr=_fmt(pr),
                brier=_fmt(brier),
                notes=f"spearman_pval={rho_pval:.2e}",
            ))

    # ------------------------------------------------------------------ #
    # 3. STC baselines with dataset weights  (w-priority)
    # ------------------------------------------------------------------ #
    print("  Running STC baselines (w-priority)...", end=" ", flush=True)

    t0 = time.time()
    lab_greedy_w = greedy_stc(G, weights_w)
    rt_greedy_w = time.time() - t0

    t0 = time.time()
    n_communities = [0]
    _orig_print = __builtins__.__dict__.get("print") if hasattr(__builtins__, "__dict__") else None

    # capture n_communities from bucketing output
    import io, sys as _sys
    _buf = io.StringIO()
    _old_stdout = _sys.stdout
    _sys.stdout = _buf
    lab_bucketing_w = bucketing_stc(G, weights_w)
    _sys.stdout = _old_stdout
    bucketing_out = _buf.getvalue()
    rt_bucketing_w = time.time() - t0
    # parse communities count
    for line in bucketing_out.splitlines():
        if "communities" in line:
            try:
                n_communities[0] = int(line.split(":")[-1].strip())
            except ValueError:
                pass

    _buf2 = io.StringIO()
    _sys.stdout = _buf2
    t0 = time.time()
    lab_vc_w = vertex_cover_stc(G, weights_w)
    rt_vc_w = time.time() - t0
    _sys.stdout = _old_stdout
    vc_out = _buf2.getvalue()
    n_conflicts = 0
    for line in vc_out.splitlines():
        if "conflicts" in line:
            try:
                n_conflicts = int(line.split(":")[-1].strip().replace(",", ""))
            except ValueError:
                pass

    print("done")

    # stc_stats rows for w-based baselines
    for method, labels_dict, rt, extra in [
        ("greedy",       lab_greedy_w,   rt_greedy_w,   f"runtime={rt_greedy_w:.1f}s"),
        ("bucketing",    lab_bucketing_w, rt_bucketing_w, f"n_communities={n_communities[0]},runtime={rt_bucketing_w:.1f}s"),
        ("vertex_cover", lab_vc_w,       rt_vc_w,       f"n_conflicts={n_conflicts},runtime={rt_vc_w:.1f}s"),
    ]:
        ns = sum(labels_dict.values())
        writer.writerow(_row(
            dataset=dataset,
            experiment="stc_stats",
            method=method,
            weight_src="w",
            threshold="-",
            n_edges=n_edges,
            n_strong=ns,
            prevalence=_fmt(ns / n_edges),
            notes=extra,
        ))

    # ------------------------------------------------------------------ #
    # 4. ESPRESSO vs each STC baseline  (binary evaluation)
    # ------------------------------------------------------------------ #
    for p_source, p_arr_src in [("n-espresso", p_arr_n), ("espresso-adam", p_arr_adam)]:
        for method, labels_dict in [
            ("greedy",       lab_greedy_w),
            ("bucketing",    lab_bucketing_w),
            ("vertex_cover", lab_vc_w),
        ]:
            gt = np.array([labels_dict[e] for e in edges], dtype=int)
            roc, pr, brier = _metrics(p_arr_src, gt)
            rho_bin, _ = spearmanr(p_arr_src, gt)
            writer.writerow(_row(
                dataset=dataset,
                experiment="espresso_vs_stc",
                method=method,
                p_source=p_source,
                weight_src="w",
                threshold="direct",
                n_edges=n_edges,
                n_strong=int(gt.sum()),
                prevalence=_fmt(gt.mean()),
                spearman_rho=_fmt(rho_bin),
                auc_roc=_fmt(roc),
                auc_pr=_fmt(pr),
                brier=_fmt(brier),
            ))

    # ------------------------------------------------------------------ #
    # 5. ESPRESSO-informed STC  (p_e-priority baselines)
    # ------------------------------------------------------------------ #
    print("  Running ESPRESSO-informed STC...", end=" ", flush=True)
    weights_p = {e: p_dict.get(e, 0.5) for e in weights_w}

    lab_greedy_p = greedy_stc(G, weights_p)

    _buf3 = io.StringIO()
    _sys.stdout = _buf3
    lab_vc_p = vertex_cover_stc(G, weights_p)
    _sys.stdout = _old_stdout
    print("done")

    # stc_stats rows for p-based baselines (includes jaccard vs w-based)
    for method, lab_p, lab_w in [
        ("greedy",       lab_greedy_p, lab_greedy_w),
        ("vertex_cover", lab_vc_p,     lab_vc_w),
    ]:
        ns = sum(lab_p.values())
        jac = _jaccard(lab_w, lab_p)
        writer.writerow(_row(
            dataset=dataset,
            experiment="stc_stats",
            method=method,
            weight_src="p_e",
            threshold="-",
            n_edges=n_edges,
            n_strong=ns,
            prevalence=_fmt(ns / n_edges),
            jaccard=_fmt(jac),
            notes=f"jaccard_vs_w={jac:.4f}",
        ))

    # ------------------------------------------------------------------ #
    # 6. informed_stc: evaluate all 4 variants vs dataset-weight thresholds
    # ------------------------------------------------------------------ #
    for method, labels_dict, wsrc in [
        ("greedy",       lab_greedy_w, "w"),
        ("greedy",       lab_greedy_p, "p_e"),
        ("vertex_cover", lab_vc_w,     "w"),
        ("vertex_cover", lab_vc_p,     "p_e"),
    ]:
        pred = np.array([labels_dict[e] for e in edges], dtype=float)
        for pct in PERCENTILES:
            thresh = np.percentile(w_arr, pct)
            gt = (w_arr >= thresh).astype(int)
            roc, pr, brier = _metrics(pred, gt)
            writer.writerow(_row(
                dataset=dataset,
                experiment="informed_stc",
                method=method,
                weight_src=wsrc,
                threshold=f"top-{100-pct:02d}%",
                n_edges=n_edges,
                n_strong=sum(labels_dict[e] for e in edges),
                prevalence=_fmt(sum(labels_dict.values()) / n_edges),
                auc_roc=_fmt(roc),
                auc_pr=_fmt(pr),
                brier=_fmt(brier),
            ))

    print(f"  Dataset {dataset} complete.  ESPRESSO runtime: {espresso_rt:.1f}s")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--alpha", type=float, default=OPERATING_ALPHA)
    ap.add_argument("--lambd", type=float, default=OPERATING_LAMBDA)
    ap.add_argument("--gamma-override", type=float, default=None,
                     help="Force gamma to this value instead of deriving it from "
                          "W_max (breaks the convergence guarantee outside its "
                          "valid range) -- e.g. Q2's alpha=1.0/lambd=0.05/gamma=0.1")
    ap.add_argument("--out", default=str(OUT_CSV))
    args = ap.parse_args()

    out_csv = Path(args.out)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for dataset in DATASETS:
            if dataset in LARGE_DATASETS:
                # In-process vertex_cover_stc/bucketing_stc are unguarded (no
                # wall-clock/OOM budget) -- not safe on these. Use
                # `driver.py --type stc-scalability` for the wall-budgeted
                # path, and `driver.py --type solution-compare` for the
                # matched-iteration N-ESPRESSO/Adam/ristretto comparison.
                print(f"Skipping {dataset} (in LARGE_DATASETS -- see "
                      f"'driver.py --type stc-scalability' instead)")
                continue
            run_dataset(dataset, writer, args.alpha, args.lambd, args.gamma_override)

    print(f"\nResults written to {out_csv}")


if __name__ == "__main__":
    main()
