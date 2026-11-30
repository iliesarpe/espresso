"""
Plan §6, Experiment B: sampled-vs-exact gradient accuracy for N-ESPRESSO-R
(ristretto), on the 3 small SNAP datasets.

No full optimize() loop anywhere in this script -- the "converged p" input is
reused directly from the §1a hyperparameter-sensitivity grid, and
everything else is direct calls to gradient primitives:
  - exact oracle:   StochasticWeakEdgeOptimizer.compute_grad_V(p)
  - sampled oracle:  NESpressoNLRistretto._triangle_term(p), combined with the
                     exact S = bincount(u,p,n)+bincount(v,p,n) (computed once,
                     doesn't depend on sampling) into grad_V = S_u+S_v-2p-t.

Sweeps sample_size x seed x p_vector (uniform p0 and N-ESPRESSO's converged p)
on bitcoin_otc/college_msg/eu_email, plus twitch_gamers/gemsec_facebook/
wiki-talk/pokec (the exact oracle's own triangle listing may time out/OOM on
these -- run under `driver.py --type grad-convergence-scalability` for a wall
budget; pokec's exact listing is not actually impractical -- n-espresso.py
finishes it in ~200s on the HPC -- so it's included here too). hollywood/
bio-mouse-gene are still excluded: their exact triangle listing is
known-impractical (see driver_scalability.py).

L1 gradient error: since the full mirror-descent gradient's -alpha and
-gamma*log(...) terms are identical between exact and sampled (only the
triangle/edPress term T_e differs), ||grad_F - grad_F~||_1 = lambd *
||edPress - edPress~||_1 *exactly* -- so we store the lambd-independent
l1_error_V = ||grad_V_sampled - grad_V_exact||_1 (grad_V already IS this
edPress term) ONCE per (dataset, s, seed). Both the lambd-scaled empirical
error and the theoretical ceiling lambd*eps*m are then pure post-hoc
arithmetic at plot time (plotting.py --kind gradient_l1_ceiling) -- no
lambd sweep of runs needed here.

Usage (from src/):
    python gradient_convergence.py
    python gradient_convergence.py --datasets eu_email --sample-sizes 5 10 --seeds 1 2 3
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.special import logit

from common import ensure_dataset, load_graph_csr, import_hyphenated, load_nespresso_grid_cell
from espresso import StochasticWeakEdgeOptimizer

NESpressoNLRistretto = import_hyphenated("nespresso_r_module", "n-espresso-r.py").NESpressoNLRistretto

RESULTS_DIR = Path(__file__).parent / "results" / "gradient_convergence"

DEFAULT_DATASETS = ["bitcoin_otc", "college_msg", "eu_email",
                    "twitch_gamers", "gemsec_facebook", "wiki-talk", "pokec"]
DEFAULT_SAMPLE_SIZES = [10, 15, 20, 25]
DEFAULT_SEEDS = list(range(1, 6))  # K=5
DEFAULT_PHI = 10
# Operating point should match run_experiments.py's OPERATING_ALPHA/LAMBDA
# once §1a's grid is inspected and a real choice is made.
ALPHA, LAMBD = 1.0, 0.25


class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def load_converged_p(dataset, g, alpha, lambd):
    """Reuse a converged p, reindexed to this CSR's edge order.

    Tries the §1a hyperparam-sensitivity grid first (small datasets, plan
    §2b's run-reuse convention). Falls back to `driver.py --type
    solution-compare`'s convex-setting n-espresso output for datasets that
    aren't part of that grid (twitch_gamers/gemsec_facebook/wiki-talk),
    rather than requiring yet another fresh N-ESPRESSO run at the same point.
    """
    node_ids = g["node_ids"]
    try:
        entry = load_nespresso_grid_cell(dataset, alpha, lambd)
    except KeyError:
        solcmp_dir = Path(__file__).parent / "results" / "solution_comparison" / dataset
        matches = sorted(solcmp_dir.glob(f"nespresso_{dataset}_convex_*.json"),
                         key=lambda p: p.stat().st_mtime) if solcmp_dir.exists() else []
        if not matches:
            raise KeyError(
                f"No converged p for '{dataset}': no hyperparam-sensitivity grid "
                f"cell and no `driver.py --type solution-compare` output found. "
                f"Run one of those first.")
        with open(matches[-1]) as f:
            entry = json.load(f)[0]
    p_by_key = entry["p_final"]
    p = np.empty(g["m"], dtype=np.float64)
    for i in range(g["m"]):
        key = f"{int(node_ids[g['u'][i]])},{int(node_ids[g['v'][i]])}"
        p[i] = p_by_key[key]
    return p, entry["parameters"]["gamma"]


def compare_gradients(dataset, g, sample_size, seed, p_vec, p_tag, exact_opt, sampled_opt,
                       gamma, full_gradient=False):
    n, u, v = g["n"], g["u"], g["v"]
    S = (np.bincount(u, weights=p_vec, minlength=n) +
         np.bincount(v, weights=p_vec, minlength=n))

    np.random.seed(seed)
    sampled_opt.sample_size = sample_size
    t_sampled = sampled_opt._triangle_term(p_vec)
    grad_V_sampled = S[u] + S[v] - 2.0 * p_vec - t_sampled

    grad_V_exact = exact_opt.compute_grad_V(p_vec)

    diff = grad_V_sampled - grad_V_exact
    rel_l2 = float(np.linalg.norm(diff) / max(np.linalg.norm(grad_V_exact), 1e-12))
    denom = np.linalg.norm(grad_V_sampled) * np.linalg.norm(grad_V_exact)
    cosine = float(np.dot(grad_V_sampled, grad_V_exact) / denom) if denom > 0 else float("nan")
    # lambd-independent (see module docstring): ||grad_F - grad_F~||_1 = lambd *
    # l1_error_V exactly, and the theoretical ceiling lambd*eps*m is pure
    # post-hoc arithmetic given this + m -- no lambd sweep of runs needed.
    l1_error_V = float(np.abs(diff).sum())

    row = {
        "dataset": dataset,
        "sample_size": sample_size,
        "seed": seed,
        "p_vector": p_tag,
        "rel_l2_error": rel_l2,
        "cosine_similarity": cosine,
        "l1_error_V": l1_error_V,
        "m": int(g["m"]),
    }

    if full_gradient:
        # Full mirror-descent gradient at p: -alpha + lambd*grad_V + gamma*y,
        # y = logit(p) (the dual variable s.t. p = sigmoid(y)), matching
        # NESpressoNL's actual per-iteration gradient (n-espresso.py).
        y = logit(np.clip(p_vec, 1e-9, 1 - 1e-9))
        full_sampled = -ALPHA + LAMBD * grad_V_sampled + gamma * y
        full_exact = -ALPHA + LAMBD * grad_V_exact + gamma * y
        fdiff = full_sampled - full_exact
        row["full_gradient_rel_l2_error"] = float(
            np.linalg.norm(fdiff) / max(np.linalg.norm(full_exact), 1e-12))

    return row


def run(dataset, sample_sizes, seeds, phi, full_gradient):
    path = ensure_dataset(dataset)
    g = load_graph_csr(path)

    p_converged, gamma = load_converged_p(dataset, g, ALPHA, LAMBD)
    p0 = np.full(g["m"], 0.05)

    exact_opt = StochasticWeakEdgeOptimizer(
        csr=g, lambd=LAMBD, gamma=gamma, alpha_wk=ALPHA, k_power=1.0, reg_type="entropy")

    sampled_opt = NESpressoNLRistretto(
        **{k: v for k, v in g.items() if k != "m"},
        sample_size=sample_sizes[0], phi=phi, alpha=ALPHA, lambd=LAMBD)

    rows = []
    for p_tag, p_vec in [("p0", p0), ("converged", p_converged)]:
        for s in sample_sizes:
            for seed in seeds:
                rows.append(compare_gradients(
                    dataset, g, s, seed, p_vec, p_tag, exact_opt, sampled_opt,
                    gamma, full_gradient=full_gradient))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    ap.add_argument("--sample-sizes", nargs="+", type=int, default=DEFAULT_SAMPLE_SIZES)
    ap.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    ap.add_argument("--phi", type=int, default=DEFAULT_PHI)
    ap.add_argument("--full-gradient", action="store_true",
                     help="Also compute the secondary full-gradient robustness check")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    all_rows = []
    for dataset in args.datasets:
        print(f"{'─'*50}\nDataset: {dataset}")
        t0 = time.time()
        rows = run(dataset, args.sample_sizes, args.seeds, args.phi, args.full_gradient)
        all_rows.extend(rows)
        mean_err = np.mean([r["rel_l2_error"] for r in rows])
        print(f"  {len(rows)} (sample_size,seed,p_vector) cells, "
              f"mean rel_l2_error={mean_err:.4f}, {time.time()-t0:.1f}s")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_path = Path(args.out) if args.out else RESULTS_DIR / f"gradconv_{stamp}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"rows": all_rows, "alpha": ALPHA, "lambd": LAMBD, "phi": args.phi},
                   f, indent=2, cls=NpEncoder)
    print(f"\nSaved {len(all_rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
