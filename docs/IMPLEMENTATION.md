# Implementation notes

**[Back to the README](../README.md)** | **[Reproducing the paper](../REPRODUCE.md)** | **[Experiment protocol](EXPERIMENT_PROTOCOL.md)**

All the code is in `src/`, and every command runs from `src/` with `src/` on
`PYTHONPATH` (`reproduce.sh` sets both).

## Algorithms

| File | Name in the paper | Role |
|---|---|---|
| `n-espresso.py` | **N-ESPRESSO** (`NESpressoNL`) | Exact mirror-descent (NoLips) optimizer. The step-size constant is derived from the wedge structure of the graph (`W_max`), so there is no step size to tune. |
| `n-espresso-r.py` | **N-ESPRESSO-R** (`NESpressoNLRistretto`) | The scalable variant, without exact triangle listing. The constants come from the degree-only bound `B = 2(d_max-1)` (`--B` overrides it); the triangles of an edge are listed exactly when `min(d_u, d_v) <= phi` and sampled (sample size `s`) otherwise. `--phi auto` sets `phi = ceil(s / c_hat)` from the estimated clustering `c_hat`. |
| `espresso.py` | **ESPRESSO-GD** (`StochasticWeakEdgeOptimizer`) | Projected-gradient (Adam) baseline on the same objective, with a manually set `gamma` and no convergence guarantee. |

All three minimize the same objective, `alpha*W(p) + lambda*V(p) - gamma*R(p)`: `W`
penalizes weak edges, `V` penalizes violations of strong triadic closure, and `R` is an
uncertainty regularizer.

## Module map

The optimizer filenames contain hyphens and cannot be `import`ed normally; the other
modules load them through `common.import_hyphenated(module_name, "n-espresso.py")`.

### Shared library

- `common.py` — graph I/O (`load_graph_csr`, `read_edge_list`), `ensure_dataset` (the
  self-healing dataset guard every runner goes through), `chiba_nishizeki_csr` and
  `TriangleGenerator` for degeneracy-ordered triangle listing, `env_provenance`
  (protocol rule R1), `import_hyphenated`, and the dataset label/order tables.
- `download_datasets.py` — download + preprocessing for all ten graphs, keyed by the
  `LOADERS` registry. Writes to `src/data/`.
- `wedge_interaction.py` — the wedge matrix `M` and its spectral quantities; used by the
  transition, Gallai and Gibbs studies.
- `stc_baselines.py` — three binary hard-STC baselines (`greedy`, `bucketing`,
  `vertex_cover`).
- `stc_den.py` — ESPRESSO-DEN: the reduction, weighted Charikar peel, and both roundings.
- `operating_point.py` — selects the (α, λ, γ) that the applications take their `p` from,
  by re-reading existing logs. `driver_stcden.py` imports it.
- `dataset_stats.cpp` — exact counts (degeneracy, triangles, wedges, `W_max`) without
  materialising the triangle list; `collectdatastats.py` compiles it on first use, so a
  C++17 `g++` must be on `PATH`.
- `baselines/stc_den_kdd24/` — provenance for the third-party KDD'24 baseline. The source
  is **not** in this repository; `scripts/fetch_stcden_baseline.sh` (repository root) downloads and
  patches it. Read `PROVENANCE.md` before changing which routine is benchmarked.

### Experiment runners

`driver.py` is a dispatcher (`python driver.py --type <mnemonic>`); `scripts/experiment.sh`
lists the calls used for the paper. Every script below also runs on its own.

| Script | Produces |
|---|---|
| `driver.py --type hyperparam` | α×λ grid on the small graphs, `fig:collapse-vs-spread-app` |
| `sweep.py` (`--type gamma-free`) | λ×γ sweep, Fig. 2a and `fig:gamma-free-bimodal-app` |
| `run_experiments.py` (`--type q1q3`) | p_e against the edge weights, `tab:espresso_vs_weights` |
| `driver.py --type solution-compare` | N-ESPRESSO against ESPRESSO-GD, `tab:solution_comparison` |
| `driver.py --type stc-scalability` | hard-STC baselines with and without p_e, `tab:informed_stc` |
| `gradient_convergence.py` (`--type grad-convergence-scalability`) | sampled against exact gradient, `fig:gradient_l1_ceiling` |
| `driver_scalability.py` (`--type scalability`) | exact methods against N-ESPRESSO-R on dense graphs, `tab:scalability` |
| `driver_autophi.py` | automatic choice of φ, `tab:phiAblation` |
| `driver_stcden.py` | STC-densest subgraph, `tab:stcden` and `tab:stcden_rounding` |
| `collectdatastats.py` | dataset statistics, `tab:datastats` |
| `transition_experiment.py`, `run_q1_absolute_gamma.sh` | spectral transition, Fig. 2c, `fig:spectral-collapse`, `fig:synth-residual` |
| `gallai_irregularity_experiment.py` | controlled Gallai transition, Fig. 2b |
| `gibbs_marginal_experiment.py` | exact Gibbs marginals, `tab:gibbsMarginals` |
| `experiments/verify_hard_stc/` | exact hard-STC optima on small graphs, `tab:hardOptimaValidation` |
| `run_karate_nespresso.py`, `independent_karate_lp2/` | Karate Club comparison with LP2, `fig:karate_comparison` |
| `experiments/teaser/` | Figure 1 |

`driver_scalability.py` and `driver_autophi.py` are configured by constants at the top
of the file.

### Tables and figures

`parse_*.py` read the logs under `results/` and write the LaTeX tables of the paper
(`--latex`; without it they print a summary). They merge logs **newest-wins per cell**,
so a partial re-run of some cells updates a table. `plotting.py --kind <kind>` writes
every data figure; `generate_teaser_tikz.py` and `generate_karate_tikz.py` write the two
TikZ figures. `plot_gallai_irregularity.py` and `plot_gibbs_marginals.py` are diagnostic
plots called by their experiment scripts.

### Where output goes

| Path (in `src/`) | Written by |
|---|---|
| `results/<experiment>/` | the experiment runners |
| `results/paper/tables/`, `results/paper/figures/` | `scripts/report.sh` (`ESPRESSO_TABLES_DIR`, `ESPRESSO_FIGURES_DIR`) |
| `data/` | `download_datasets.py` (`ESPRESSO_DATA_DIR`); only the four small graphs are committed |

Graphs are undirected, edge weights are normalized to `[0, 1]`, and every edge is stored
as `tuple(sorted((u, v)))`. The random seed is `130` throughout.
