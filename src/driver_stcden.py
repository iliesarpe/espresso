"""
Application A: STC-aware densest subgraph (STC-DEN) -- ESPRESSO-DEN vs the
KDD'24 baselines.

Runs, per (dataset, lambda):
  * ESPRESSO-DEN   -- stc_den.espresso_den: w_hat_e = lam + (1-lam) p_e, weighted
                      peel, then round inside U to an STC-feasible labeling and
                      report the achieved *feasible* q plus the certificate gap.
  * Greedy         -- the vendored `greedy_ver`, their Algorithm 4: the flagship
                      their experiments report. Selected with `--baselines`.
  * STC-Peel       -- the vendored `charikar_based_alg`, the cheapest of theirs.

Both baselines come from baselines/stc_den_kdd24/ **byte-unmodified**; see the
PROVENANCE.md there. Call `greedy_ver`, NOT `greedy_fast`: the latter is their
Algorithm 2 (`Grd-Naive`), the naive variant that recomputes the vertex cover at
every peeling step. The function names are inverted with respect to the paper --
PROVENANCE.md documents this and the cost of getting it wrong.

Protocol: see docs/EXPERIMENT_PROTOCOL.md before changing what is run or timed. In
particular, `runtime_s` excludes the cost of computing p; that cost is logged
separately as `p_runtime_s` and must be amortised into any quoted speedup.

Regime
------
Non-convex only. parse_operating_point.py finds no admissible convex cell on any
dataset (max std(p) = 0.072-0.078 across all 56 convex cells), and a near-constant
p makes w_hat_e near-constant, which silently turns STC-DEN into a plain
densest-subgraph run. `--regime convex` is still accepted so the degeneracy can
be produced on purpose as a documented negative.

The p vector
------------
Always the *converged* N-ESPRESSO solution (err_acc 1e-4, max_iter 500) at the
operating point, obtained through operating_point.resolve_p. It is deliberately
NOT the p_final saved by `driver.py --type solution-compare`: that run caps
iterations at 50 by design and never converges, and substituting it moves q by
up to 20% here. resolve_p enforces the distinction; see its module docstring.

Usage (from src/):
    python driver_stcden.py                                  # 4 small datasets
    python driver_stcden.py --datasets eu_email --lambdas 0.8
    python driver_stcden.py --exact                          # exact Goldberg too
    python driver_stcden.py --datasets gemsec_facebook --skip-baselines
    python driver_stcden.py --rounding both                  # prop vs maxstc
"""
import argparse
import json
import signal
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # the vendored baseline calls plt.show() internally

import networkx as nx
import numpy as np

from common import (DATA_DIR, DATASETS, ensure_dataset, env_provenance,
                    read_edge_list)
from operating_point import (OPERATING_ALPHA, OPERATING_LAMBDA, check_coverage,
                             resolve_p)
from stc_den import espresso_den

RESULTS_DIR = Path(__file__).parent / "results" / "stcden"
BASELINE_DIR = Path(__file__).parent / "baselines" / "stc_den_kdd24"

DEFAULT_DATASETS = ["bitcoin_otc", "college_msg", "eu_email", "ego_facebook"]
DEFAULT_LAMBDAS = [0.2, 0.4, 0.6, 0.8]
SEED = 130


class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def run_with_budget(fn, budget_s):
    """Run `fn` under a wall budget, classifying the outcome with the same
    vocabulary as the paper's Q4 scalability table. The baselines build the
    wedge graph Z(G), which is what makes them fall over as graphs grow -- that
    failure is a result, so it must be recorded rather than crash the sweep.

    `budget_s` is returned on every row: an `outcome: "timeout"` asserts only
    that the method is slower than this budget, so a row that does not carry it
    is uninterpretable, and two runs at different budgets must never be merged
    into one table (docs/EXPERIMENT_PROTOCOL.md R5).
    """
    t0 = time.time()
    old = signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(int(budget_s))
    try:
        value = fn()
        return {"outcome": "success", "runtime_s": time.time() - t0,
                "budget_s": budget_s}, value
    except _Timeout:
        return {"outcome": "timeout", "runtime_s": time.time() - t0,
                "budget_s": budget_s}, None
    except MemoryError:
        return {"outcome": "oom", "runtime_s": time.time() - t0,
                "budget_s": budget_s}, None
    except Exception as exc:  # noqa: BLE001 - a baseline failure is data
        return {"outcome": "error", "runtime_s": time.time() - t0,
                "budget_s": budget_s,
                "error": f"{type(exc).__name__}: {exc}"}, None
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def load_graph(dataset):
    ensure_dataset(dataset)
    edges = read_edge_list(DATA_DIR / DATASETS[dataset])
    G = nx.Graph()
    G.add_edges_from(edges)
    G.remove_edges_from(nx.selfloop_edges(G))
    return G


def _import_baselines():
    """Import the third-party KDD'24 baseline.

    Its source is not shipped with this package (the upstream archive carries no
    licence); scripts/fetch_stcden_baseline.sh downloads and patches it. Fail
    with that instruction rather than a bare ModuleNotFoundError, because this
    runs in main() before the sweep starts -- a missing module kills the whole
    job instead of being recorded as a per-cell outcome.
    """
    import sys

    if not (BASELINE_DIR / "construct_stc_den.py").exists():
        raise SystemExit(
            f"The KDD'24 STC-DEN baseline is not installed in {BASELINE_DIR}.\n"
            "Run  scripts/fetch_stcden_baseline.sh  from the repository root "
            "(needs network access), or pass --skip-baselines to run only "
            "ESPRESSO-DEN. See baselines/stc_den_kdd24/PROVENANCE.md."
        )

    sys.path.insert(0, str(BASELINE_DIR))
    import construct_stc_den as kdd  # noqa: E402

    return kdd


# The KDD'24 baselines we can invoke, by the `method` name written to the log.
#
#   greedy-ver -- `greedy_ver`: THE ALGORITHM OF THEIR PAPER. One maximal-matching
#                 2-approximate cover of the wedge graph (construct_stc_den.py:585),
#                 then maintained incrementally across vertex deletions (:717,:766)
#                 -- their Algorithm 3 (Ivkovic-Lloyd). Takes no isGdy flag.
#   greedy     -- `greedy_fast`: despite the name, recomputes the cover from
#                 scratch at every peeling iteration (:849-856); no dynamic
#                 maintenance. isGdy=True additionally picks the max-degree greedy
#                 cover, which is costlier per call than the maximal matching.
#   stc-peel   -- `charikar_based_alg` with isGdy=False, i.e. the maximal-matching
#                 2-approximation their paper specifies.
BASELINE_FNS = {
    "greedy-ver": lambda kdd, lam, G: kdd.greedy_ver(lam, G),
    "greedy":     lambda kdd, lam, G: kdd.greedy_fast(lam, G, True),
    "stc-peel":   lambda kdd, lam, G: kdd.charikar_based_alg(lam, G, False),
}
# Their Algorithm 4 + STC-Peel: the two heuristics their experiments report.
# NOT "greedy" (= greedy_fast = their naive Algorithm 2) -- that one is opt-in.
DEFAULT_BASELINES = ("greedy-ver", "stc-peel")


def run_cell(G, p, lam, dataset, regime, p_meta, kdd, budget_s,
             exact=False, skip_baselines=False, roundings=("maxstc",),
             baselines=DEFAULT_BASELINES, skip_ours=False):
    rows = []

    # --- ours -------------------------------------------------------------
    # `rounding` is recorded on every row so old logs (which predate the flag
    # and are all "prop") stay distinguishable from new ones.
    for rounding in (() if skip_ours else roundings):
        stats, value = run_with_budget(
            lambda: espresso_den(G, p, lam, exact=exact, rounding=rounding),
            budget_s)
        # The p's full identity goes on every row: (alpha, lambda, gamma) alone
        # does not pin it down, since a run stopped at a different iteration cap
        # is a materially different p (operating_point.py's module docstring).
        row = {"dataset": dataset, "lam": lam, "method": "espresso-den",
               "regime": regime, "p_source": p_meta["source"],
               "gamma": p_meta["gamma"], "alpha": p_meta["alpha"],
               "lambd_espresso": p_meta["lambd"],
               "p_max_iter": p_meta.get("max_iter"),
               "p_err_acc": p_meta.get("err_acc"),
               "rounding": rounding, **stats}
        if value is not None:
            keep = {k: v for k, v in value.items() if k != "U"}
            row.update(keep)
            row["U_size"] = value["U_size"]
        rows.append(row)

    if skip_baselines:
        return rows

    # --- theirs -----------------------------------------------------------
    for name in baselines:
        fn = (lambda n=name: BASELINE_FNS[n](kdd, lam, G.copy()))
        stats, value = run_with_budget(fn, budget_s)
        row = {"dataset": dataset, "lam": lam, "method": name, "regime": "-",
               **stats}
        if value is not None:
            density, U = value
            row["q_reported"] = float(density)
            row["U_size"] = len(U)
        rows.append(row)

    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default=",".join(DEFAULT_DATASETS),
                    help="comma-separated dataset names")
    ap.add_argument("--lambdas", default=",".join(str(x) for x in DEFAULT_LAMBDAS),
                    help="comma-separated STC-DEN lambda values")
    ap.add_argument("--regime", default="non-convex",
                    choices=["non-convex", "convex"],
                    help="ESPRESSO regime supplying p (default: non-convex; "
                         "convex has no admissible cell and is only useful as a "
                         "documented negative)")
    ap.add_argument("--alpha", type=float, default=OPERATING_ALPHA)
    ap.add_argument("--lambd", type=float, default=OPERATING_LAMBDA,
                    help="ESPRESSO's lambda (distinct from STC-DEN's --lambdas)")
    ap.add_argument("--gamma", type=float, default=None,
                    help="ESPRESSO gamma; default is the operating point chosen "
                         "by parse_operating_point.py. The reported results use "
                         "0.1, matching the rest of the paper's non-convex runs")
    ap.add_argument("--exact", action="store_true",
                    help="also solve the weighted densest subgraph exactly "
                         "(Goldberg max-flow); small graphs only")
    ap.add_argument("--skip-baselines", action="store_true",
                    help="run only ESPRESSO-DEN (for graphs where the baselines "
                         "cannot finish)")
    ap.add_argument("--baselines", default=",".join(DEFAULT_BASELINES),
                    help="comma-separated baselines to run: "
                         f"{'|'.join(BASELINE_FNS)} (default: "
                         f"{','.join(DEFAULT_BASELINES)}). Use this to re-run a "
                         "single baseline: parse_stcden_table.py merges logs "
                         "newest-wins per (dataset, lambda, method), so the "
                         "cells you do not re-run keep their existing rows")
    ap.add_argument("--skip-ours", action="store_true",
                    help="run only the baselines, reusing the ESPRESSO-DEN rows "
                         "already in results/stcden/")
    ap.add_argument("--budget", type=float, default=3600,
                    help="per-method wall budget in seconds (default: 3600)")
    ap.add_argument("--rounding", default="maxstc",
                    choices=["maxstc", "prop", "both"],
                    help="how to round inside U: 'maxstc' (default) is MaxSTC on "
                         "G[U] prioritised by p; 'prop' is the derandomisation "
                         "of prop:rounding, the one the certificate is proved "
                         "for; 'both' runs each and logs a row per rounding")
    ap.add_argument("--out-dir", default=str(RESULTS_DIR))
    args = ap.parse_args()

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    lambdas = [float(x) for x in args.lambdas.split(",") if x.strip()]
    roundings = (("maxstc", "prop") if args.rounding == "both"
                 else (args.rounding,))
    baselines = tuple(b.strip() for b in args.baselines.split(",") if b.strip())
    unknown = [b for b in baselines if b not in BASELINE_FNS]
    if unknown:
        raise SystemExit(f"unknown baseline(s) {unknown}; "
                         f"choose from {sorted(BASELINE_FNS)}")
    kdd = None if args.skip_baselines else _import_baselines()
    env = env_provenance()
    print(f"env: {env['host']} container={env['in_container']} "
          f"commit={env['git_commit']}{' DIRTY' if env['git_dirty'] else ''}")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    for dataset in datasets:
        print(f"\n=== {dataset} ({args.regime}) ===")
        G = load_graph(dataset)
        print(f"  n={G.number_of_nodes()} m={G.number_of_edges()}")
        # docs/EXPERIMENT_PROTOCOL.md R3: p is outside the timed region of
        # espresso_den (it is computed once and reused across every lam), but
        # its cost is still logged, so a speedup can be quoted amortised
        # instead of silently omitting it.
        _t_p = time.perf_counter()
        p, p_meta = resolve_p(dataset, regime=args.regime, alpha=args.alpha,
                              lambd=args.lambd, gamma=args.gamma)
        p_runtime_s = time.perf_counter() - _t_p
        print(f"  p: {p_runtime_s:.2f}s ({p_meta['source']})")
        check_coverage(G, p)

        out_dir = Path(args.out_dir) / dataset
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"stcden_{args.regime}_{stamp}.json"

        rows = []
        for lam in lambdas:
            print(f"  lambda={lam}")
            new = run_cell(G, p, lam, dataset, args.regime, p_meta, kdd,
                           args.budget, exact=args.exact,
                           skip_baselines=args.skip_baselines,
                           roundings=roundings, baselines=baselines,
                           skip_ours=args.skip_ours)
            for r in new:
                extra = ""
                label = r["method"]
                if r["method"] == "espresso-den":
                    label = f"{label}/{r['rounding']}"
                    if r["outcome"] == "success":
                        extra = (f" q={r['q_feasible']:.4f} |U|={r['U_size']} "
                                 f"gap={r['certificate_gap']:.4f} "
                                 f"weak={r['frac_weak_in_U']:.3f} "
                                 f"viol={r['violations']}")
                elif r["outcome"] == "success":
                    extra = f" q={r.get('q_reported', float('nan')):.4f} |U|={r['U_size']}"
                print(f"    {label:22s} {r['outcome']:8s} "
                      f"{r['runtime_s']:8.2f}s{extra}")
            # docs/EXPERIMENT_PROTOCOL.md R1/R3: every row carries the machine that
            # produced it and the cost of p, so timings from different hosts can
            # never be silently combined and a speedup can always be recomputed.
            for r in new:
                r["p_runtime_s"] = p_runtime_s
                r["n_lambdas"] = len(lambdas)
                r["env"] = env
            rows += new
            # incremental write: a long sweep must survive being interrupted
            with open(out_path, "w") as f:
                json.dump(rows, f, indent=2, cls=NpEncoder)

        print(f"  -> {out_path}")


if __name__ == "__main__":
    main()
