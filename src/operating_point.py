"""
The ESPRESSO operating point used by the two application drivers
(driver_stcden.py, driver_backbone.py), and the logic for obtaining the
corresponding p vector.

The point itself is chosen by parse_operating_point.py, which scores every cell
of the existing parameter grid by the entropy of the 21-bin histogram of p.
Its finding, recorded here so the drivers do not silently rely on a bad cell:

  * The **convex** regime has NO admissible cell on any dataset. Across all 56
    convex cells x 3 datasets the maximum std(p) is 0.072-0.078 -- p is always a
    narrow band. This is consistent with the paper's own observation that the
    convex regime is always unimodal (`the manuscript`).

    For STC-DEN this is disqualifying: w_hat_e = lam + (1-lam) p_e would be
    nearly constant, the peel would be driven by degree alone, and STC-DEN would
    silently degenerate into a plain densest-subgraph run while still printing
    plausible q values. So Application A runs non-convex only.

    Application D is unaffected: it ranks edges, and a narrow band still induces
    an ordering.

  * The **non-convex** regime is admissible, and the same cell wins on all three
    small datasets: alpha = 1.0, lambda = 0.05, with gamma = 0.25 scoring
    highest (H ~ 4.1 bits of 4.39, 19 of 21 bins occupied).

Note gamma: the already-computed `solution_comparison` runs use gamma = 0.1,
which parse_operating_point.py also rates admissible (it ranks third, H ~ 3.90,
20 bins occupied) and which the rest of the paper's non-convex results already
use. `resolve_p` therefore reuses those runs when the parameters match and only
computes a fresh p otherwise -- re-running an existing configuration is the
thing the repo explicitly avoids.

Convergence is part of the operating point
------------------------------------------
The applications use a **converged** p: N-ESPRESSO run to `err_acc = 1e-4` with
`max_iter = 500`. The saved `solution_comparison` runs are NOT that: they come
from `driver.py --type solution-compare`, which caps the anchor at `-i 50` *by
design* (it is an iteration-matched 3-way comparison), and every saved
non-convex log stops at exactly `iterations == max_iter == 50` without ever
reaching `err_acc`. Their p_final is that experiment's own output, not a
converged solution.

The two are materially different: on bitcoin_otc the 50-iteration p has
mean 0.314 against the converged 0.406, with 51% of edges moving by more than
0.1. Feeding one instead of the other moves STC-DEN's `q` by up to 20% (its
peel lands on a different U). So (alpha, lambda, gamma) does NOT identify a p,
and `resolve_p` matches on `max_iter`/`err_acc` too. A saved run that stopped
early therefore does not satisfy a request for the converged point, and is
recomputed rather than silently substituted.

This matters because the mismatch is otherwise invisible and environment
dependent: `results/` is untracked, so on the HPC container the reuse glob finds
nothing and p is computed, while the same command on a laptop with a populated
`results/` reuses the 50-iteration p and reports different numbers.
"""
from pathlib import Path

from common import DATA_DIR, DATASETS, ensure_dataset, import_hyphenated

# Chosen by parse_operating_point.py; see the module docstring.
OPERATING_ALPHA = 1.0
OPERATING_LAMBDA = 0.05
# Highest-entropy admissible cell. The saved solution_comparison runs use 0.1,
# also admissible -- pass --gamma 0.1 to reuse them instead of computing.
OPERATING_GAMMA_NONCONVEX = 0.25

SOLCMP_DIR = Path(__file__).parent / "results" / "solution_comparison"

# N-ESPRESSO settings for a fresh run, matching run_experiments.py. These are
# part of the operating point, not implementation detail -- see the module
# docstring: a saved run that stopped at a different cap is a different p.
P0 = 0.05
ERR_ACC = 1e-4
MAX_ITER = 500


def _derived_gamma_matches(logged, requested):
    return logged is not None and abs(float(logged) - float(requested)) < 1e-9


def _p_final_of(entry):
    """Parse an already-loaded solution-compare entry's p_final into
    {(u, v) sorted tuple: float}. Deliberately takes the entry rather than
    re-globbing the directory the way common.load_solcmp_p_final does: the
    caller has already validated *this* log's parameters, and with several
    logs per (dataset, regime) a second glob can hand back a different run's
    p than the one that was checked."""
    p = {}
    for key, val in entry.get("p_final", {}).items():
        a, b = key.split(",")
        p[tuple(sorted((int(a), int(b))))] = float(val)
    return p


def resolve_p(dataset, regime="non-convex", alpha=OPERATING_ALPHA,
              lambd=OPERATING_LAMBDA, gamma=None, allow_run=True,
              solcmp_dir=SOLCMP_DIR, verbose=True,
              max_iter=MAX_ITER, err_acc=ERR_ACC):
    """Return (p, meta) for `dataset` at the requested operating point.

    Reuses a saved `driver.py --type solution-compare` p_final only when its
    logged (alpha, lambda, gamma, max_iter, err_acc) ALL match the request;
    otherwise runs N-ESPRESSO once. `gamma=None` means "whatever the regime
    implies": derived from W_max in the convex regime,
    OPERATING_GAMMA_NONCONVEX in the non-convex one.

    max_iter/err_acc are matched because they change p materially, and the
    saved non-convex runs all stopped at the solution-compare cap of 50
    iterations without converging -- see the module docstring. Requesting the
    default (500, 1e-4) therefore recomputes rather than reusing them, which is
    the intended behaviour: the applications are defined against the converged
    p.

    meta records source ('reused' or 'computed') and the full identity of the p
    (alpha, lambd, gamma, max_iter, err_acc), so every downstream record says
    not just where its p came from but which p it is.
    """
    import glob
    import json

    if regime not in ("convex", "non-convex"):
        raise ValueError(f"regime must be 'convex' or 'non-convex', got {regime!r}")
    if gamma is None and regime == "non-convex":
        gamma = OPERATING_GAMMA_NONCONVEX

    # --- try to reuse a saved run -------------------------------------------
    skipped = []  # (log, why) for saved runs rejected on a parameter mismatch
    pattern = str(Path(solcmp_dir, dataset) / f"nespresso_{dataset}_{regime}_*.json")
    for path in sorted(glob.glob(pattern), key=lambda q: Path(q).stat().st_mtime,
                       reverse=True):
        with open(path) as f:
            entry = json.load(f)[0]
        params = entry.get("parameters", {})
        if abs(params.get("alpha", -1) - alpha) > 1e-12:
            continue
        if abs(params.get("lambd", -1) - lambd) > 1e-12:
            continue
        # In the convex regime gamma is derived, so any logged value is the
        # right one for this (alpha, lambda); in the non-convex regime it is a
        # free parameter and must match what was asked for.
        if regime == "non-convex" and not _derived_gamma_matches(params.get("gamma"), gamma):
            continue
        # Convergence is part of the operating point. A run that stopped at a
        # different cap -- as every saved solution-compare run does, at 50 --
        # is a different p, not a cached copy of this one.
        if int(params.get("max_iter", -1)) != int(max_iter):
            skipped.append((Path(path).name, f"max_iter={params.get('max_iter')}"))
            continue
        if abs(float(params.get("err_acc", -1)) - err_acc) > 1e-15:
            skipped.append((Path(path).name, f"err_acc={params.get('err_acc')}"))
            continue
        p = _p_final_of(entry)
        if p:
            if verbose:
                print(f"  [p] reused {Path(path).name} "
                      f"(alpha={alpha}, lambda={lambd}, gamma={params.get('gamma')}, "
                      f"max_iter={max_iter}, err_acc={err_acc})")
            return p, {"source": "reused", "path": str(path),
                       "alpha": alpha, "lambd": lambd,
                       "gamma": params.get("gamma"), "regime": regime,
                       "max_iter": int(params.get("max_iter", max_iter)),
                       "err_acc": float(params.get("err_acc", err_acc))}

    if not allow_run:
        raise KeyError(
            f"No saved p for {dataset} / {regime} at alpha={alpha}, "
            f"lambda={lambd}, gamma={gamma}, max_iter={max_iter}, "
            f"err_acc={err_acc}, and allow_run=False. Either run "
            f"driver.py --type solution-compare for it, or pass parameters "
            f"matching an existing run."
            + (f" Rejected: {skipped}." if skipped else "")
        )

    # --- otherwise compute it once ------------------------------------------
    if verbose:
        print(f"  [p] computing N-ESPRESSO for {dataset} / {regime} "
              f"(alpha={alpha}, lambda={lambd}, gamma={gamma}, "
              f"max_iter={max_iter}, err_acc={err_acc})")
        for name, why in skipped:
            print(f"        (not reusing {name}: {why})")
    import networkx as nx

    from common import read_edge_list

    ensure_dataset(dataset)
    edges = read_edge_list(DATA_DIR / DATASETS[dataset])
    G = nx.Graph()
    G.add_edges_from(edges)
    G.remove_edges_from(nx.selfloop_edges(G))

    nespresso = import_hyphenated("n_espresso", "n-espresso.py")
    opt = nespresso.NESpressoNL(
        graph=G, alpha=alpha, lambd=lambd, p0val=P0, err_acc=err_acc,
        max_iter=max_iter,
        gamma_override=(gamma if regime == "non-convex" else None),
    )
    p_dict, _, _ = opt.optimize(verbose=False)
    p = {tuple(sorted(e)): float(val) for e, val in p_dict.items()}
    return p, {"source": "computed", "path": None, "alpha": alpha,
               "lambd": lambd, "gamma": opt.gamma, "regime": regime,
               "max_iter": int(max_iter), "err_acc": float(err_acc)}


def check_coverage(G, p):
    """Every edge of G must have a probability, or downstream scores are wrong
    in a way that is easy to miss (a KeyError at best, a silently truncated
    edge set at worst)."""
    missing = [(u, v) for u, v in G.edges()
               if tuple(sorted((u, v))) not in p]
    if missing:
        raise KeyError(
            f"p covers {len(p)} edges but {len(missing)} edge(s) of the graph "
            f"are missing from it, e.g. {missing[:3]}. The saved run was "
            f"probably made on a different preprocessing of this dataset."
        )
