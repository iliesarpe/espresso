"""Brute-force exact hard-STC optimum finder for the teaser figure's toy graph.

Feasibility definition (matches stc_baselines.py's vertex_cover_stc "open wedge"
notion verbatim, stc_baselines.py: "Each open wedge
(u-v-w, no edge u-w) is a conflict: edges (u,v) and (v,w) cannot both be
strong."): a subset S of edges marked "strong" is a *valid* hard-STC labeling
iff, for every vertex v and every two strong edges (u,v),(v,w) sharing v with
u != w, the edge (u,w) must EXIST in the original graph -- its own label
(weak or strong) doesn't matter, only a genuinely missing edge (a structural
hole) is a violation. "Optimal" = maximizes |S| (unweighted, consistent with
n-espresso.py's own unweighted structural objective -- see graph_teaser.txt's
header comment).

The graph here has only 8 edges, so brute-forcing all 2**8=256 labelings is
trivial; no pruning or cleverness is needed.
"""
from collections import defaultdict
from itertools import combinations


def is_valid_hard_stc(strong_edges: frozenset, adj: dict) -> bool:
    """strong_edges: frozenset of sorted (u, v) tuples.
    adj: node -> set of neighbors in the ORIGINAL graph.
    True iff strong_edges has no open wedge, i.e. every pair of strong edges
    sharing a vertex has its closing edge present in the original graph
    (regardless of that closing edge's own label).
    """
    strong_adj = defaultdict(set)
    for u, v in strong_edges:
        strong_adj[u].add(v)
        strong_adj[v].add(u)
    for v, nbrs in strong_adj.items():
        for a, b in combinations(nbrs, 2):
            if b not in adj.get(a, ()):
                return False
    return True


def brute_force_hard_stc_optima(edges: list) -> list:
    """edges: list of sorted (u, v) tuples (node ids, letters or ints).

    Returns the list of frozensets of edges, each a maximum-size valid hard-STC
    labeling (there may be several tied for the maximum).
    """
    edges = [tuple(sorted(e)) for e in edges]
    m = len(edges)
    adj = defaultdict(set)
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)

    best_size, optima = -1, []
    for mask in range(1 << m):
        strong = frozenset(edges[i] for i in range(m) if mask & (1 << i))
        if not is_valid_hard_stc(strong, adj):
            continue
        if len(strong) > best_size:
            best_size, optima = len(strong), [strong]
        elif len(strong) == best_size:
            optima.append(strong)
    return optima


if __name__ == "__main__":
    # Standalone manual check against graph_teaser.txt's letter edges.
    edges = [("q", "v"), ("v", "u"), ("v", "w"), ("v", "t"),
             ("u", "t"), ("w", "t"), ("w", "s"), ("t", "s")]
    optima = brute_force_hard_stc_optima(edges)
    print(f"{len(optima)} optimal hard-STC labeling(s), each with "
          f"{len(optima[0]) if optima else 0} strong edges:")
    for i, opt in enumerate(optima, start=1):
        print(f"  [{i}] strong = {sorted(opt)}")
