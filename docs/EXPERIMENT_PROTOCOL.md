# Experiment protocol

Conventions followed by the experiments of the paper: what every result row
records, how timings are combined, and the fixed parameters of the STC-DEN and
exact hard-STC experiments. The commands are in [REPRODUCE.md](../REPRODUCE.md).

## Rules that apply to every experiment

**R1 — Every result row records its environment.** Hostname, whether it ran
inside the container, CPU model, and the git commit of the code. Without these,
rows from the cluster and from a laptop are indistinguishable in the JSON and
can be silently combined. Enforced by `common.env_provenance()`.

**R2 — Never compose timings measured on different machines.** A speedup is only
valid if numerator and denominator come from the same run on the same host. If
you need a component's cost, log it in that run; do not measure it separately
afterwards and divide.

**R3 — Time every component, including ones outside the headline number.** If a
stage is deliberately excluded from the reported time (because it is amortised,
reused, or precomputed), it still gets logged, and the exclusion is stated in
the paper's setup paragraph — not left implicit in the caption.

**R4 — When calling a third-party baseline, record which routine and why.** Name
the function, the flags, and the algorithm number in their paper. If the release
contains more than one candidate, say which one their experiments report and
justify the pick against the paper, not against an example script. See
`baselines/stc_den_kdd24/PROVENANCE.md` for the case that motivated this.

**R5 — A budget is a claim.** Reporting "did not finish in T" asserts the method
is slower than T. Set T against the authors' own published runtimes for that
method, not against convenience, and state T in the caption. `budget_s` is
logged on every row: rows produced under different budgets must never be merged
into one table, and a `timeout` row without it cannot be interpreted at all.

**R6 — Partial re-runs are the default.** Parsers merge logs newest-wins per
cell key, so re-run only the cells that changed and say in the commit message
which cells those were.

---

## STC-DEN (Application A) — `driver_stcden.py`, `tab:stcden`

### What is compared

| method | what it is | routine |
|---|---|---|
| `espresso-den` | ours: reduction (Lemma expDense) -> weighted Charikar peel -> label `E[U]` | `stc_den.espresso_den` |
| `greedy-ver` | their **Algorithm 4 "Greedy"**, the one their experiments report | `greedy_ver(lam, G)` |
| `stc-peel` | their **STC-Peel** | `charikar_based_alg(lam, G, isGdy=False)` |
| `greedy` | their **Algorithm 2 "Grd-Naive"** — naive, NOT a published flagship | `greedy_fast(lam, G, True)` |

`greedy` is kept runnable for comparison only. It must not be reported as their
flagship; see `baselines/stc_den_kdd24/PROVENANCE.md`.

### Timing convention — READ BEFORE QUOTING A SPEEDUP

`espresso_den` consumes a probability vector `p` that `resolve_p` computes once
per dataset, independently of `lam`. Two costs, and they are not the same thing:

- `runtime_s` — the timed region: reduction + peel + rounding. Excludes `p`.
- `p_runtime_s` — wall time of `resolve_p` for that dataset. Logged per row.

`p` is computed once and reused across all values of `lam`, so the amortised
charge (`p_runtime_s / n_lambdas` per cell) would also be defensible. **The
table does not use it.** `tab:stcden` charges each cell the **full**
`p_runtime_s`:

    t_ours = runtime_s + p_runtime_s      printed as "total (round)"

with the labeling-only time in parentheses, so the cost of `p` is readable as
the difference. This over-charges by a factor of four (the four `lam` values
share one `p`), deliberately, since it is the conservative direction. The
convention is stated in the setup paragraph of the STC-DEN experiment in the paper, as R3 requires.

The cost matters most where `p` is expensive relative to the reduction — on
`ego_facebook` `p` is 32.6s against a 1.9s peel, so that dataset's speedup is
2.5–2.8× under this convention against 7.4–9.3× amortised and 18–49× if `p` is
excluded entirely.

The **speedup** denominator is the *fastest* baseline that finished, not the one
with the best `q`. With `greedy-ver` at 110–856s and `stc-peel` at 14–101s,
tying it to the `q` winner makes the column swing between 34× and 900× for
reasons that concern neither method's speed.

### Fixed parameters

- Datasets: `bitcoin_otc`, `college_msg`, `eu_email`, `ego_facebook`
- `lam` (the STC-DEN weight, paper's `lamD`): 0.2, 0.4, 0.6, 0.8
- `p`: non-convex regime, `alpha=1`, `lambda=0.05`, `gamma=0.1`, `err_acc=1e-4`,
  `max_iter=500` (converged, NOT the `solcmp` cap of 50 — a capped `p` is a
  materially different vector and `parse_stcden_table.py` rejects those rows)
- Budget: see R5. Their Figure 3 reports Greedy runtimes reaching ~4000s on
  graphs of ~1e5 edges, so a 600s budget is too tight to support a
  "does not finish" claim; use `--budget 3600`. **The reported run used 900s**,
  so the claim the table supports is therefore "exhausted the 900s
  budget", never "does not finish".
- Both roundings logged (`--rounding both`): `maxstc` is what ESPRESSO-DEN uses,
  `prop` is the certificate of `lemma:stcdenCertificate`.

### Running it

```bash
# full grid, submitted from the repository root
sbatch slurm/stcden.slurm --budget 900

# partial re-run: one baseline, reusing existing espresso-den rows (R6)
sbatch slurm/stcden.slurm --skip-ours --baselines greedy-ver --budget 900

# regenerate both tables (from src/)
python parse_stcden_table.py --latex
```

`parse_stcden_table.py` merges logs newest-wins per
`(dataset, lam, method, rounding)`, so a partial run leaves untouched cells
standing. It enforces the merge rules directly: rows with no `env` are dropped,
the kept rows must span one host, and the non-success rows must share one
`budget_s`. `--allow-mixed-env` downgrades both to warnings, for inspecting old
logs only.

---

## Exact hard-STC validation — `experiments/verify_hard_stc/run_nespresso.py`, `tab:hardOptimaValidation`

### What is compared

On graphs small enough to enumerate all $2^m$ labelings, the ESPRESSO solution
$\pv^*$ is compared with the complete set $\mathcal Z^*$ of minimizers of the
penalized hard-STC cost (Thresh., Top-$k$, Pearson/Spearman and MAE against the
hard-optimum marginals). Instances, exact optima and metrics are those of
`experiments.verify_hard_stc.run`; this script changes only the solver.

### Why a separate script

`run.py` computes $\pv^*$ with an independent multi-start L-BFGS-B reference
solver (`espresso_reference.solve_multistart`), while the paper states that the
probabilities are computed with N-ESPRESSO. `run_nespresso.py` computes them
with `NESpressoNL` (`n-espresso.py`) so the table reports the
paper's algorithm. The reference objective of each instance is logged next to
it (`reference_objective`) as a cross-check only; it is not reported.

A single N-ESPRESSO run from $\pv^0=\tfrac12\bm 1$ is not sufficient in the
non-convex regime: the iterates keep symmetric edges equal, and on graphs with
symmetric optima they converge to a saddle point between them (6 of the 100
graphs at $\gamma=0.5$, 12 of the 30 low-temperature instances, found in a
trial run). The protocol therefore follows the paper's statement "when
$\gamma<\gamma_c$, we use multiple initializations and retain the solution with
smallest objective".

### Fixed parameters

- Graphs: the 100 random graphs of `run.py` (25 each ER, SBM, planted,
  Watts--Strogatz; 7--9 nodes, at most 17 edges; seeds from 130), plus the
  six-node example.
- $\alpha=0.7$, $\lambda=1$; $\gamma=0.5$ (`random_primary`);
  $\gamma=0.01\max(\alpha,\gamma_c)$ on the first 30 graphs
  (`random_zero_temperature`); $\gamma=\max(\alpha,\gamma_c)\cdot
  \{2,1,0.5,0.25,0.1,0.05,0.02,0.01\}$ on the six-node graph (`temperature`).
- Convex regime ($\gamma\ge\gamma_c$, the label used by `run.py`): one run
  from $\pv^0=\tfrac12\bm 1$.
- Non-convex regime: 20 runs from $\tfrac12\bm 1$, $0.1\cdot\bm 1$,
  $0.9\cdot\bm 1$ and 17 random starts with logits $\sim\mathcal N(0,2.5^2)$
  (`espresso_reference._default_starts`, seeds as in `run.py`); the run with
  smallest $\obj$ is retained. No warm starts.
- Stopping: $|\obj(\pv^{k+1})-\obj(\pv^k)|/(|\obj(\pv^k)|+1)\le10^{-11}$, at
  most 20000 iterations. The paper default ($10^{-4}$, 500) terminates before
  the minimizer on 98 of 100 graphs (objective above the reference), which is
  inadequate for an exactness comparison.
- Logged per instance: number of starts, convergence of every start,
  iterations, fixed-point residual, smallest Hessian eigenvalue (local-minimum
  check, $p_e(1-p_e)$ clipped at the logit-$\pm35$ value), objective, reference
  objective, per-stage times, and `env_provenance()` (R1).

### Running it

```bash
# from src/  (about 15 s on a laptop)
python -m experiments.verify_hard_stc.run --random-graphs 100   # instances, exact optima, cache
python -m experiments.verify_hard_stc.run_nespresso
# writes results/verify_hard_stc/results_nespresso/{runs,edge_results,statistical_summary}.csv, run_meta.json

# regenerate the table and print the numbers quoted in the text
python parse_hard_stc_tables.py --latex
```
