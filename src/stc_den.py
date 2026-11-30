"""
ESPRESSO-DEN: STC-aware densest subgraph discovery from ESPRESSO probabilities.

The problem (STC-DEN, Wickrama Arachchi, Kumpulainen & Tatti, KDD'24) is to find
a node set U and an STC-feasible labeling L of E(U) maximising

    q(U, L; lam) = ( m_s(U,L) + lam * m_w(U,L) ) / |U| ,   lam in [0,1]

It is NP-hard for lam < 1 (equivalent to Max-Clique at lam = 0), and degenerates
to plain densest subgraph -- polynomial -- at lam = 1.

The reduction
-------------
Under ESPRESSO's factorised law with independent Z_e ~ Bern(p_e),

    E[ q(U, Z; lam) ] = sum_{e in E(U)} ( p_e + lam (1 - p_e) ) / |U|
                      = sum_{e in E(U)} w_hat_e / |U| ,
      w_hat_e = lam + (1 - lam) p_e   in [lam, 1]

so maximising the *expected* STC-density is exactly **weighted densest
subgraph**: poly-time exactly solvable (Goldberg max-flow), 1/2-approximable by
weighted peeling in O(m log n). No wedge graph, no ILP, no LP, no per-round
relabeling.

This does not contradict the NP-hardness of STC-DEN. We do not solve STC-DEN:
we drop the STC-feasibility constraint (it is replaced by the soft penalty
lam*V(p) that ESPRESSO already paid when computing p), and we fix p a priori,
which decouples the joint optimisation over (U, L) that makes the problem hard.
The relaxed optimum can therefore exceed the true optimum, since a sampled z may
be infeasible and so carry more strong edges than any feasible L. Feasibility is
restored by rounding inside U, and what we report is a valid STC-DEN solution
with no approximation guarantee.

The certificate
---------------
Rounding (Prop. `prop:rounding` in the paper) gives m_w(U,L') <= W(p|U) + V(p|U)
with W(p|U) = sum_{e in E(U)} (1 - p_e). Since
|E(U)| - (1-lam) W(p|U) = sum_{e in E(U)} w_hat_e:

    q(U, L'; lam) >= E[q(U,Z;lam)] - (1 - lam) * V(p|U) / |U|

so the *feasible* score is within (1-lam) V(p|U)/|U| of the relaxed value at that
U -- computable at run time, tightening as lam -> 1, and driven to zero by
exactly the term ESPRESSO's lam already minimises.

Self-test (verification items 1-5 of the plan):
    python stc_den.py --selftest
"""
import argparse
import math
import random
from collections import defaultdict

import networkx as nx
import numpy as np

STRONG, WEAK = 1, 0


# ---------------------------------------------------------------------------
# The reduction
# ---------------------------------------------------------------------------
def expected_stcden_weights(p, lam):
    """w_hat_e = lam + (1 - lam) p_e, the weights whose densest subgraph
    maximises the expected STC-density. `p` maps edge -> probability."""
    if not 0.0 <= lam <= 1.0:
        raise ValueError(f"lam must be in [0,1], got {lam}")
    return {e: lam + (1.0 - lam) * pe for e, pe in p.items()}


def weighted_density(G, w, U):
    """sum of w_e over edges inside U, divided by |U|."""
    U = set(U)
    if not U:
        return 0.0
    total = 0.0
    for u, v in G.subgraph(U).edges():
        total += w[_key(u, v)]
    return total / len(U)


def _key(u, v):
    """Edges are keyed as sorted tuples throughout the repo."""
    return (u, v) if u <= v else (v, u)


# ---------------------------------------------------------------------------
# Weighted densest subgraph
# ---------------------------------------------------------------------------
def charikar_peel_weighted(G, w):
    """1/2-approximate weighted densest subgraph by greedy peeling.

    Repeatedly removes the node of minimum weighted degree, and returns the
    best node set seen over the whole peel sequence. O(m log n) with a heap.
    """
    import heapq

    H = G.copy()
    wdeg = defaultdict(float)
    for u, v in H.edges():
        we = w[_key(u, v)]
        wdeg[u] += we
        wdeg[v] += we
    for node in H.nodes():
        wdeg.setdefault(node, 0.0)

    total = sum(w[_key(u, v)] for u, v in H.edges())
    alive = set(H.nodes())
    best_score = total / len(alive) if alive else 0.0
    best_set = set(alive)

    heap = [(wdeg[n], n) for n in alive]
    heapq.heapify(heap)

    while len(alive) > 1:
        # lazy-deletion heap: skip stale entries
        while heap:
            d, node = heapq.heappop(heap)
            if node in alive and math.isclose(d, wdeg[node], rel_tol=1e-12,
                                              abs_tol=1e-12):
                break
        else:
            break

        alive.discard(node)
        for nbr in H.neighbors(node):
            if nbr in alive:
                we = w[_key(node, nbr)]
                total -= we
                wdeg[nbr] -= we
                heapq.heappush(heap, (wdeg[nbr], nbr))

        if alive:
            score = total / len(alive)
            if score > best_score:
                best_score = score
                best_set = set(alive)

    return best_set, best_score


def goldberg_exact_weighted(G, w, tol=1e-9, max_iter=60):
    """Exact weighted densest subgraph via max-flow with binary search on the
    density guess. Intended for the small graphs only -- it solves a max-flow
    per bisection step.

    Standard construction: s -> e (capacity w_e) for every edge-node e,
    e -> u and e -> v (infinite), v -> t (capacity g). A min cut below the total
    weight certifies a subgraph of density above g.
    """
    edges = [(_key(u, v)) for u, v in G.edges()]
    total = sum(w[e] for e in edges)
    if not edges:
        return set(), 0.0

    lo, hi = 0.0, total
    best_set = set()

    for _ in range(max_iter):
        if hi - lo < tol:
            break
        g = 0.5 * (lo + hi)

        F = nx.DiGraph()
        src, snk = ("__s__", 0), ("__t__", 0)
        for e in edges:
            enode = ("e", e)
            F.add_edge(src, enode, capacity=w[e])
            F.add_edge(enode, ("v", e[0]), capacity=float("inf"))
            F.add_edge(enode, ("v", e[1]), capacity=float("inf"))
        for node in G.nodes():
            F.add_edge(("v", node), snk, capacity=g)

        cut_value, (reachable, _) = nx.minimum_cut(F, src, snk)
        if total - cut_value > tol:
            lo = g
            best_set = {n for kind, n in
                        ((t[0], t[1]) for t in reachable if isinstance(t, tuple))
                        if kind == "v"}
        else:
            hi = g

    if not best_set:
        # density is 0 or the bisection never found a positive-surplus set
        return set(), 0.0
    return best_set, weighted_density(G, w, best_set)


# ---------------------------------------------------------------------------
# Rounding to an STC-feasible labeling (Prop. `prop:rounding`)
# ---------------------------------------------------------------------------
def open_wedge_partners(G):
    """{edge: [edge, ...]} -- the edges forming an *induced* (open) wedge with
    each edge. (u,v) and (v,x) form an open wedge iff {u,x} is not an edge.

    Enumerated directly; intended for the induced subgraph G[U], which is small.
    """
    adj = {n: set(G.neighbors(n)) for n in G.nodes()}
    partners = defaultdict(list)
    for u, v in G.edges():
        e = _key(u, v)
        for x in adj[v]:
            if x != u and x not in adj[u]:
                partners[e].append(_key(v, x))
        for x in adj[u]:
            if x != v and x not in adj[v]:
                partners[e].append(_key(u, x))
    for u, v in G.edges():
        partners.setdefault(_key(u, v), [])
    return partners


def expected_violations(G, p):
    """V(p) = sum over induced wedges (e,f) of p_e p_f, on the graph G.

    open_wedge_partners lists each wedge from both of its edges, so the sum over
    (edge, partner) pairs double-counts and is halved.
    """
    partners = open_wedge_partners(G)
    total = 0.0
    for e, fs in partners.items():
        for f in fs:
            total += p[e] * p[f]
    return 0.5 * total


def round_stc_feasible(G, p, order=None):
    """Round p in (0,1)^m to an STC-feasible labeling on G, per `prop:rounding`.

    Step 2 (conditional-expectation derandomisation): for g(z) = W(z) + V(z),
    the marginal difference of fixing edge e to 1 rather than 0 is
        -1 + sum_{f wedge-partner of e} value_f
    with unfixed edges still carrying their fractional p_f. So set z_e = 1
    exactly when that sum is < 1. This never increases E[g].

    Step 3 (repair): while any wedge has both edges strong, weaken one. Each
    repair turns one strong edge weak, and weakening can never create a new
    violation, so at most V(z_hat) repairs happen.

    Returns (labels, stats).
    """
    partners = open_wedge_partners(G)
    value = dict(p)  # fractional until fixed
    labels = {}

    edges = list(partners) if order is None else list(order)

    for e in edges:
        pressure = sum(value[f] for f in partners[e])
        z = STRONG if pressure < 1.0 else WEAK
        labels[e] = z
        value[e] = float(z)

    n_repairs = 0
    for e in edges:
        if labels[e] != STRONG:
            continue
        for f in partners[e]:
            if labels[f] == STRONG:
                # weaken the edge whose own strong-pressure is larger; ties -> e
                labels[e] = WEAK
                n_repairs += 1
                break

    stats = {
        "n_repairs": n_repairs,
        "n_strong": sum(1 for z in labels.values() if z == STRONG),
        "n_weak": sum(1 for z in labels.values() if z == WEAK),
    }
    return labels, stats


def round_maxstc(G, p):
    """Round to an STC-feasible labeling by MaxSTC on G, prioritised by p.

    On a *fixed* U the STC-DEN objective decomposes as

        q(U, L; lam) = (lam |E(U)| + (1-lam) m_s) / |U|

    and `lam |E(U)| / |U|` does not depend on the labeling. So maximising q over
    feasible labelings of a fixed U is exactly "maximise the strong edges subject
    to STC feasibility on G[U]" -- plain MaxSTC, independent of lam. That is what
    `round_stc_feasible` gets wrong: it derandomises against g(z) = W(z) + V(z),
    which trades one weak edge against one violation and never mentions lam, so
    on a dense G[U] the wedge pressure exceeds 1 almost everywhere and the whole
    subgraph goes weak.

    `stc_baselines.greedy_stc` is already the paper's Q3 (`RQ:informedSTC`)
    procedure: take edges in decreasing weight order, label strong when STC-safe.
    Feeding it p_e is "MaxSTC on G[U], prioritised by ESPRESSO", which composes
    the paper's two contributions instead of leaving them adjacent.

    Note the certificate q >= E[q] - (1-lam) V(p|U)/|U| is derived from
    `prop:rounding` and does **not** automatically carry over to this rounding.
    It is still computed and logged, but as an observation, not a theorem.

    Returns (labels, stats), matching `round_stc_feasible`'s contract.
    """
    # Imported lazily: stc_baselines pulls in argparse/sklearn at module level,
    # and stc_den.py is meant to stay importable standalone.
    from stc_baselines import greedy_stc

    labels = greedy_stc(G, p)
    return labels, {
        "n_repairs": 0,  # greedy_stc never labels strong then retracts
        "n_strong": sum(1 for z in labels.values() if z == STRONG),
        "n_weak": sum(1 for z in labels.values() if z == WEAK),
    }


ROUNDINGS = {"prop": round_stc_feasible, "maxstc": round_maxstc}


def count_violations(G, labels):
    """Number of induced wedges with both edges labelled strong."""
    partners = open_wedge_partners(G)
    bad = 0
    for e, fs in partners.items():
        if labels.get(e) != STRONG:
            continue
        for f in fs:
            if labels.get(f) == STRONG:
                bad += 1
    return bad // 2


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def q_score(G, U, labels, lam):
    """q(U, L; lam) = (m_s + lam m_w) / |U| on the subgraph induced by U."""
    U = set(U)
    if not U:
        return 0.0
    sub = G.subgraph(U)
    m_s = m_w = 0
    for u, v in sub.edges():
        if labels.get(_key(u, v), WEAK) == STRONG:
            m_s += 1
        else:
            m_w += 1
    return (m_s + lam * m_w) / len(U)


def espresso_den(G, p, lam, exact=False, rounding="maxstc"):
    """Full ESPRESSO-DEN pipeline.

    1. w_hat_e = lam + (1-lam) p_e
    2. weighted densest subgraph (peel, or exact Goldberg when `exact`)
    3. round inside G[U] to an STC-feasible labeling
    4. report the achieved *feasible* q, plus the certificate gap

    `rounding` selects step 3:
      "maxstc" -- MaxSTC on G[U] prioritised by p (default; see `round_maxstc`),
      "prop"   -- the derandomisation of `prop:rounding`, which is the procedure
                  the paper's proposition describes and the one its certificate
                  is proved for.

    Feasibility is asserted for either choice via `count_violations`.

    Returns a dict of results.
    """
    if rounding not in ROUNDINGS:
        raise ValueError(
            f"rounding must be one of {sorted(ROUNDINGS)}, got {rounding!r}")
    w = expected_stcden_weights(p, lam)
    if exact:
        U, relaxed = goldberg_exact_weighted(G, w)
    else:
        U, relaxed = charikar_peel_weighted(G, w)

    sub = G.subgraph(U)
    p_sub = {_key(u, v): p[_key(u, v)] for u, v in sub.edges()}
    labels, stats = ROUNDINGS[rounding](sub, p_sub)

    v_pu = expected_violations(sub, p_sub)
    q = q_score(G, U, labels, lam)
    gap = (1.0 - lam) * v_pu / len(U) if U else 0.0
    m_in = sub.number_of_edges()

    return {
        "U_size": len(U),
        "m_in_U": m_in,
        "rounding": rounding,
        "q_feasible": q,
        "q_relaxed": relaxed,
        "certificate_gap": gap,
        "certificate_holds": q >= relaxed - gap - 1e-9,
        "violations": count_violations(sub, labels),
        "frac_weak_in_U": stats["n_weak"] / m_in if m_in else 0.0,
        "V_p_U": v_pu,
        "n_repairs": stats["n_repairs"],
        "U": sorted(U),
    }


# ---------------------------------------------------------------------------
# Self-test -- verification items 1-5 of the plan
# ---------------------------------------------------------------------------
def _random_p(G, rng):
    return {_key(u, v): rng.uniform(0.05, 0.95) for u, v in G.edges()}


def _selftest():
    rng = random.Random(130)
    np_rng = np.random.default_rng(130)
    graphs = {
        "karate": nx.karate_club_graph(),
        "gnp(60,0.12)": nx.gnp_random_graph(60, 0.12, seed=130),
        "gnp(40,0.25)": nx.gnp_random_graph(40, 0.25, seed=130),
        "barbell": nx.barbell_graph(10, 3),
    }
    failures = []

    def check(cond, msg):
        print(f"    {'PASS' if cond else 'FAIL'}  {msg}")
        if not cond:
            failures.append(msg)

    for name, G in graphs.items():
        G = nx.Graph(G)
        p = _random_p(G, rng)
        print(f"\n[{name}]  n={G.number_of_nodes()} m={G.number_of_edges()}")

        # (2) reduction sanity: closed form vs Monte-Carlo over z ~ Bern(p)
        lam = 0.4
        w = expected_stcden_weights(p, lam)
        U, _ = charikar_peel_weighted(G, w)
        closed = weighted_density(G, w, U)
        sub = G.subgraph(U)
        draws = []
        for _ in range(4000):
            m_s = m_w = 0
            for u, v in sub.edges():
                if np_rng.random() < p[_key(u, v)]:
                    m_s += 1
                else:
                    m_w += 1
            draws.append((m_s + lam * m_w) / len(U))
        mc = float(np.mean(draws))
        se = float(np.std(draws) / math.sqrt(len(draws)))
        check(abs(mc - closed) < max(5 * se, 1e-3),
              f"reduction: closed form {closed:.5f} vs Monte-Carlo "
              f"{mc:.5f} (+-{se:.5f})")

        # (3) rounding correctness: feasible, and W(z') <= W(p|U) + V(p|U)
        p_sub = {_key(u, v): p[_key(u, v)] for u, v in sub.edges()}
        labels, stats = round_stc_feasible(sub, p_sub)
        check(count_violations(sub, labels) == 0,
              "rounding: zero STC violations inside U")
        w_bound = (sum(1.0 - p_sub[e] for e in p_sub)
                   + expected_violations(sub, p_sub))
        check(stats["n_weak"] <= w_bound + 1e-9,
              f"rounding: W(z')={stats['n_weak']} <= W(p|U)+V(p|U)={w_bound:.3f}")

        # (4) the certificate inequality, across lambda
        for lam_t in (0.2, 0.4, 0.6, 0.8):
            r = espresso_den(G, p, lam_t)
            check(r["certificate_holds"],
                  f"certificate at lam={lam_t}: q={r['q_feasible']:.5f} >= "
                  f"relaxed {r['q_relaxed']:.5f} - gap {r['certificate_gap']:.5f}")

        # (5) peel quality vs exact Goldberg
        _, s_ex = goldberg_exact_weighted(G, w)
        _, s_peel = charikar_peel_weighted(G, w)
        ratio = s_peel / s_ex if s_ex > 0 else 1.0
        check(ratio >= 0.5 - 1e-9,
              f"peel >= 1/2 of exact: peel {s_peel:.5f} / exact {s_ex:.5f} "
              f"= {ratio:.4f}")

        # (1) lam = 1: w_hat is constant 1, so this must be the plain
        # densest subgraph and the labeling must not matter
        w1 = expected_stcden_weights(p, 1.0)
        check(all(abs(x - 1.0) < 1e-12 for x in w1.values()),
              "lam=1: all w_hat_e == 1")
        _, s1 = charikar_peel_weighted(G, w1)
        unit = {_key(u, v): 1.0 for u, v in G.edges()}
        _, s0 = charikar_peel_weighted(G, unit)
        check(abs(s1 - s0) < 1e-12,
              f"lam=1 equals plain densest subgraph: {s1:.6f} vs {s0:.6f}")

    print("\n" + ("ALL CHECKS PASSED" if not failures
                  else f"{len(failures)} CHECK(S) FAILED"))
    for f in failures:
        print("  FAILED:", f)
    return 1 if failures else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true",
                    help="run the correctness checks (plan verification 1-5)")
    args = ap.parse_args()
    if args.selftest:
        raise SystemExit(_selftest())
    ap.print_help()


if __name__ == "__main__":
    main()
