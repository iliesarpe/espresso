# Third-party baseline: STC-DEN (KDD'24)

Reference implementation of the baselines used in Application A (STC-aware
densest subgraph).

**The source files are not shipped with this package.** The upstream archive
carries no licence, so it is fetched rather than redistributed — run

    scripts/fetch_stcden_baseline.sh

from the repository root. That script downloads the archive, checks the two
upstream SHA-256 digests recorded below, applies the single documented
modification, and checks the post-patch digest. Everything else in this file
describes what the fetched code is and how it is used, and is what the paper's
reproducibility appendix (`appsubsec:baselines`) refers to.

## Source

- Paper: Chamalee Wickrama Arachchi, Iiro Kumpulainen, Nikolaj Tatti.
  *Dense Subgraph Discovery Meets Strong Triadic Closure.*
  Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data
  Mining (KDD '24), Barcelona, Spain. https://doi.org/10.1145/3637528.3671697
  Cited in the paper as the STC-DEN baseline.
- Code: https://version.helsinki.fi/dacs/ (per footnote 1 of the paper),
  obtained as the `dense-stc-subgraph-main` archive.

## What is fetched, and what IS modified

`utils.py` is used **byte-for-byte unmodified**. `construct_stc_den.py` has
**exactly one line deleted** — see "The one modification" below.

| File | SHA-256 (after the fetch script runs) | vs upstream |
|------|---------------------------|-------------|
| `construct_stc_den.py` | `d0132dcaa2f7adbacb6ff616e245ed9c4c9921a81cbd80f0379f51ff51b2f41e` | 1 line deleted |
| `utils.py`             | `a6235b59290548bc7520993c475180fa60e6aeaca28cc138f6e8b2fd2db185dc` | unmodified |

Upstream `construct_stc_den.py` as distributed hashes to
`c0100953200c7ee04983862f24fe887ec71031a68cbce109790ec73006e84077`. Applying the
single deletion below to that file reproduces our hash exactly, so the edit stays
independently checkable.

Keeping the **algorithm** code unmodified is the point: it makes the head-to-head
comparison defensible. No algorithmic line has been touched — no parameter, no
tie-break, no data structure. Any adaptation happens on our side (we build an
`nx.Graph` with `common.load_graph` and pass it in), never in these files.
Re-verify with:

    shasum -a 256 construct_stc_den.py utils.py

## The one modification: the `gurobipy` import

Deleted from the import block (was line 12):

    from gurobipy import *

**Why.** It is a star import used only by `lp_approach` / `lp_stc_subgraph` and
`ip_based` / `ip`, none of which we call (see "Which functions we call"). Keeping
it would force a 15 MB solver package into the Apptainer image purely to satisfy
an import that never executes, and `espresso.sif` does not ship it — see
"Dependencies" below.

**Why it is safe.** Nothing on the two code paths we call resolves a name from
`gurobipy`. Verified directly: with the line removed *and* `gurobipy` absent from
`sys.path`, the module imports, and `greedy_fast(0.7, karate)` still reproduces
the authors' own recorded reference exactly — density `2.23`, size `10`, the same
node set, the same 16/9 strong/weak split (the check described below).
`charikar_based_alg(0.7, karate)` likewise runs and returns `1.944` on the
18-node set. The Gurobi-backed functions remain present and unaltered; they would
now raise `NameError: GRB` rather than `ImportError` if anyone called them, which
is the only behavioural difference.

**Disclosure.** This deletion is stated in the paper's reproducibility appendix
(`appsubsec:baselines`) and the patched source is shipped with the code release,
so the modification is visible to anyone reproducing the comparison.

Not copied: their per-dataset driver scripts (`real-*.py`,
`case-study-final-weighted.py`, `synthetic-large.py`) and their `Data/`
directory. We run their algorithms on **our** datasets, so their loaders are
not needed.

## Which functions we call

Only the two scalable heuristics:

- `greedy_ver(lam, G)` — **"Greedy", Algorithm 4 of the paper**, `O(nm)`; the one
  their experiments report as `GR`.
- `charikar_based_alg(lam, G, isGdy=False)` — "STC-Peel", the cheapest of the three.

### The function names are inverted relative to the paper — read this before changing them

**`greedy_fast` is NOT their fast algorithm.** Despite the name, it is
Algorithm 2, `Grd-Naive`, the naive stepping stone the paper's contribution
improves on: its loop is literally the paper's `while there are nodes do |
L <- Apr-MinSTC(G(U)); u <- argmin deg_lambda(v); U <- U \ {u}`, i.e. the vertex
cover is recomputed **from scratch every iteration** (`construct_stc_den.py:849-856`).

`greedy_ver` is Algorithm 4, `Greedy`: one `Apr-MinSTC` maximal-matching cover
up front (`:585`), then a priority queue and *incremental* maintenance of the
matching across vertex deletions (`:717-718` remove, `:766-768` re-add) — the
paper's Algorithm 3 (Ivkovic-Lloyd dynamic vertex cover). This is what makes it
fast, and it is the algorithm the paper evaluates.

**This repo previously called `greedy_fast` and reported it as their flagship.**
The rationale recorded here was that `greedy_fast` reproduces the number left in
`real-karate.py` (density 2.23; `greedy_ver` gives 2.14). That reasoning was
wrong: the karate number is from an example script, not from the paper — the
paper's only karate content is Figure 1, produced with their *exact* (ILP)
algorithm, so there is no published karate result for Greedy to match. Matching
an example script's output selected their explicitly-naive baseline.

The cost of that choice, measured on `eu_email` (986 nodes, 16k edges; wedge
graph 16,064 vertices / 866,833 edges, built in 7.9s):

| cover routine | `isGdy` | cover size | time for ONE cover |
|---|---|---|---|
| `minimum_vertex_cover_greedy` (max-degree) | `True` | 14,059 | **1546.35 s** |
| `minimum_vertex_cover_approximation` (maximal matching, the paper's `Apr-MinSTC`) | `False` | 15,710 | **1.21 s** |

1274x slower per cover for an 11% smaller cover — and `greedy_fast` recomputes
it once per peeling iteration. A single cover already exceeds the 600s per-cell
budget by 2.6x, so the method never completed its first iteration. The timeouts
we recorded were a property of that configuration, not of the wedge graph (7.9s)
and not of the algorithm their paper evaluates.

**Therefore: call `greedy_ver`.** `charikar_based_alg` keeps `isGdy=False`, which
is already `Apr-MinSTC` as the paper specifies. `driver_stcden.py`'s
`BASELINE_FNS` registry holds all three so the naive variant stays runnable for
comparison, under the log name `greedy`.

Deliberately not used: `lp_approach` / `lp_stc_subgraph` (STC-LP) and
`ip_based` / `ip` (STC-ILP) are non-scalable by the authors' own account, and
`gb_based_alg` (STC-Cut) is redundant with STC-Peel — their Fig. 2a reports the
two producing equal scores.

## Dependencies

`construct_stc_den.py` imports at module level, so both of these must be
importable:

    pip install networkx heapdict fibonacci-heap-mod matplotlib

- `fibonacci_heap_mod` is **genuinely executed** on our path: `utils.py:156,203`
  in `charikar` / `charikar_weighted`, which STC-Peel calls.
- `heapdict` only *runs* inside `greedy_ver` (line ~643), which we never call,
  but it is a plain module-level `import` so it must still be present.
- `gurobipy` is **no longer needed** — see "The one modification" above.

`heapdict` and `fibonacci-heap-mod` are declared in `environment.yml`, so both
are in `espresso.sif`. This matters because `driver_stcden.py` imports the
baselines in `main()` *outside* `run_with_budget` — a missing module kills the
whole job before any cell runs instead of being recorded as an outcome.
`container/stcden.slurm` import-checks the baseline before the sweep starts.

## Verification against the authors' own reference output

`real-karate.py` (not vendored) carries a commented-out record of the expected
result on Zachary's karate club at `lam = 0.7`. Karate ships with networkx, so
this is reproducible **without any of their data files**:

    lam: 0.7 density : 2.23 size: 10
    {0, 1, 2, 3, 32, 33, 7, 8, 13, 30}
    Greeedy fast: strong weak 16 9

Running the vendored copy reproduces all of it exactly — density `2.23`, size
`10`, the same node set, the same 16/9 strong/weak split, and the identical
strong and weak edge lists. This is a **wiring check only**: it confirms the
vendored code is intact and imports correctly.

It is **not** evidence about which function to call, and it must not be used that
way again — see "The function names are inverted" above. The recorded 2.23 comes
from `greedy_fast` = `Grd-Naive` (Algorithm 2); `greedy_ver` = `Greedy`
(Algorithm 4) returns 2.14 on the same graph in 1/8th the time. Both are correct
outputs of two different algorithms that the paper describes, so agreeing with
the script says nothing about which one the paper evaluates. It evaluates
Algorithm 4.

For contrast, `greedy_ver(0.7, karate)` returns density `2.14` on the same
graph. The two functions genuinely differ; `greedy_fast` is the reference.

    python -c "
    import sys; sys.path.insert(0,'baselines/stc_den_kdd24')
    import matplotlib; matplotlib.use('Agg')
    import networkx as nx, construct_stc_den as k
    print(k.greedy_fast(0.7, nx.karate_club_graph(), True))"

## Gotcha: force a non-interactive matplotlib backend

Their code calls `plt.show()` internally (`construct_stc_den.py:257`). Any
driver importing this module must set a headless backend **before** the import,
or a batch run will block on a GUI window:

    import matplotlib; matplotlib.use("Agg")

## Licence

**The distributed archive contains no LICENSE file**, so redistribution terms
are unknown. For that reason this package does not ship the source: option (b)
below was taken.

(a) obtain the authors' permission or confirm the upstream licence, or
(b) fetch at setup time from https://version.helsinki.fi/dacs/ instead of
    redistributing the source. — **this is what `scripts/fetch_stcden_baseline.sh`
    does.**

Nothing in this directory other than this file and `__init__.py` is under the
upstream authors' copyright.
