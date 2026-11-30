# Reproducing the paper

**[Back to the README](README.md)** | **[Implementation notes](docs/IMPLEMENTATION.md)** | **[Experiment protocol](docs/EXPERIMENT_PROTOCOL.md)**

This guide describes how to reproduce every figure and table of the paper **"ESPRESSO:
Probabilistic Edge Strength under Triadic Pressure"**. All the steps are run with
`./reproduce.sh` from the root of the repository.

```sh
./reproduce.sh container            # build the Apptainer image espresso.sif
./reproduce.sh data [NAME...]       # download and preprocess the datasets into src/data/
./reproduce.sh test                 # unit tests
./reproduce.sh smoke                # a small end-to-end run to test the setup
./reproduce.sh run    EXP|small     # the steps of an experiment, on this machine
./reproduce.sh submit EXP|large     # an experiment as a SLURM job
./reproduce.sh report EXP|all       # its tables and figures, written to src/results/paper/
```

`small` stands for the experiments on small graphs (`teaser transition gibbs hardstc
karate regimes weights`) and `large` for those on large graphs (`datastats solcmp
informed gradient scalability phi stcden`). The commands that each experiment runs are
listed in `scripts/experiment.sh`, and the commands that write its tables and figures in
`scripts/report.sh`.

## Requirements

- [Apptainer](https://apptainer.org/), to build and run the image `container/espresso.def`.
  The image contains Python 3.10 with the packages of `container/environment.yml`, `g++`
  and TeX Live (the figures are typeset with Libertine). Every command of `reproduce.sh`
  runs inside the image, with the repository mounted at `/workspace` and `src/` as the
  working directory. The variable `ESPRESSO_SIF` specifies a different image.
- **Without Apptainer**, set `ESPRESSO_NO_CONTAINER=1` to run on the host, with a Python
  environment created from `container/environment.yml`, `g++` (C++17) and a LaTeX
  installation with the packages `libertine` and `newtx`. The variable `PYTHON` specifies
  the interpreter:
  ```sh
  conda env create -f container/environment.yml
  ESPRESSO_NO_CONTAINER=1 PYTHON=$(conda run -n espresso which python) ./reproduce.sh smoke
  ```
- Network access for the datasets and for `scripts/fetch_stcden_baseline.sh`. Compute
  nodes of a cluster often have no outbound network: run `./reproduce.sh data` on a
  login node before `submit`.
- For `submit`: SLURM. Partition and account come from the environment
  (`export SBATCH_PARTITION=... SBATCH_ACCOUNT=...`); `reproduce.sh` sets the memory of
  each job (up to 3 TB for `scalability`, see `mem()` in `reproduce.sh`).

## Figures and tables of the paper

Numbers refer to the extended version of the paper, including the appendix. Outputs are
in `src/results/paper/`.

| Figure or table | Experiment | Output |
|---|---|---|
| Fig. 1: toy example | `teaser` | `figures/teaser_tikz.tex` |
| Fig. 2a and 5: probability distributions over γ | `regimes` | `figures/gamma_free_bimodal_*.pdf`, `legend_gamma_free_bimodal.pdf` |
| Fig. 2b: controlled transition on Gallai graphs | `transition` | `figures/transition_gallai_irregularity.pdf` |
| Fig. 2c: predicted vs. observed onset | `transition` | `figures/transition_predicted_vs_empirical_with_real.pdf` |
| Fig. 3: Zachary's Karate Club | `karate` | `figures/karate_comparison_tikz.tex` |
| Fig. 4: probabilities over the α×λ grid | `regimes` | `figures/collapse_vs_spread_*.pdf`, `legend_collapse_vs_spread.pdf` |
| Fig. 6: Ψ(p) against γ/γ_c | `transition` | `figures/transition_data_collapse.pdf` |
| Fig. 7: Ψ(p) against the Gallai irregularity | `transition` | `figures/transition_random_residual.pdf` |
| Fig. 8: accuracy of the sampled gradient | `gradient` | `figures/gradient_l1_ceiling_{pokec,wiki-talk}.pdf`, legends |
| Table 1: datasets | `datastats` | `tables/tab_dataset_stats.tex` |
| Tables 2 and 9: STC-densest subgraph | `stcden` | `tables/tab_stcden.tex`, `tab_stcden_rounding.tex` |
| Table 3: scalability on dense graphs | `scalability` | `tables/tab_scalability.tex` |
| Table 4: choice of φ | `phi` | `tables/tab_phi_ablation.tex` |
| Table 5: exact hard-STC optima | `hardstc` | `tables/tab_hard_optima.tex` |
| Table 6: exact Gibbs marginals | `gibbs` | `tables/tab_gibbs_marginals.tex` |
| Table 7: probabilities and edge weights | `weights` | `tables/tab_espresso_vs_weights.tex` |
| Table 8: hard-STC baselines informed by the probabilities | `informed` | `tables/tab_informed_stc.tex` |
| Table 10: N-ESPRESSO vs. ESPRESSO-GD | `solcmp` | `tables/tab_solution_comparison.tex` |

Some experiments use the outputs of others: `weights` reuses a cell of the `regimes`
grid, `informed` reads the probabilities computed by `solcmp`, and `stcden` takes its
operating point from the `regimes` logs. `report karate` also checks the computed
probabilities against the figure it writes.

## Experiments

**Small graphs** (minutes to a few hours each on a laptop; the paper used an Apple M2
with 16 GB RAM).

- `teaser`: N-ESPRESSO with λ ∈ {0.1, 1, 3}, α = 0.7, γ = 0.5 on the six-node graph of
  Fig. 1, and the brute-force optimal hard-STC labelings (all 256 labelings).
- `transition`: the spectral transition. `run_q1_absolute_gamma.sh` runs 80 synthetic
  graphs (ER, SBM, BA, random geometric) and three real graphs on the same 81-point grid
  of γ, retrying with 10,000 iterations the values of γ for which no start converged; it
  pins BLAS to one thread and writes `provenance.txt` next to the results. The other two
  runs are the 80-graph design with its default grid of γ (Fig. 7) and the regular
  bipartite graphs with degree-preserving swaps that vary the Gallai irregularity
  (Fig. 2b).
- `gibbs`: the exact Gibbs marginals of 100 graphs with at most 20 edges (all binary
  states), compared at ten temperatures with the best of ten deterministic starts of
  the optimizer.
- `hardstc`: 100 random graphs with at most 17 edges, all their optimal hard labelings,
  and N-ESPRESSO with 20 initializations below γ_c (protocol in
  [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md)).
- `karate`: LP2 of Adriaens et al. with Chebyshev-center post-processing (an independent
  implementation that uses only SciPy) and N-ESPRESSO at γ = 1.05 γ_c on Zachary's Karate
  Club.
- `regimes`: the α×λ grid and the λ×γ sweep on Bitcoin OTC, CollegeMsg and EU email.
- `weights`: Spearman correlation and AUC of the probabilities against the edge weights.

**Large graphs** (the paper used one machine with 4× Intel Xeon Gold 6252N CPUs and
3 TB RAM, Ubuntu 22.04, in the Apptainer image).

- `datastats`: downloads all the datasets and computes their statistics with
  `src/dataset_stats.cpp`.
- `solcmp`: N-ESPRESSO and ESPRESSO-GD on the seven graphs of Tables 8 and 10, below
  and above γ_c, with a budget of one hour per run.
- `informed`: the hard-STC baselines (Greedy, VertexCover, Bucketing) with and without
  the probabilities, one-hour budget.
- `gradient`: error of the sampled gradient of N-ESPRESSO-R against the exact gradient on
  Wiki-Talk and Pokec, five seeds per sample size.
- `scalability`: N-ESPRESSO, ESPRESSO-GD and N-ESPRESSO-R on Hollywood and Bio-Mouse-Gene,
  10 iterations, one-hour budget. Each method runs as its own process, which is killed at
  the budget; the peak memory is sampled and every outcome is classified as success,
  timeout, out of memory or error.
- `phi`: N-ESPRESSO-R with the automatic choice of φ on Pokec and Hollywood, two runs.
- `stcden`: ESPRESSO-DEN against the KDD'24 baselines on four graphs, budget 900 s per
  baseline run. Run `scripts/fetch_stcden_baseline.sh` once before.

Runtimes depend on the hardware. Timings measured on different machines must not be
combined in one table; every result row records its host
([docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md)).

The library versions in `container/environment.yml` are not pinned. A new environment
can change the results in the last digits, and the iteration count of runs that stop
near the tolerance by one.

## Datasets

`./reproduce.sh data` runs `src/download_datasets.py`, which stores the preprocessed
graphs in `src/data/` (one edge `u v w` per line, weights normalized to [0, 1]). Every
script also downloads a missing dataset on first use. The four small graphs are
included in the repository.

| Dataset | Source | Used by |
|---|---|---|
| Bitcoin OTC, CollegeMsg, EU email | [SNAP](https://snap.stanford.edu/data/) (included) | `regimes`, `weights`, `transition`, `solcmp`, `informed`, `stcden` |
| ego-Facebook | [SNAP](https://snap.stanford.edu/data/ego-Facebook.html) (included) | `stcden` |
| Twitch gamers, GEMSEC Facebook | [SNAP](https://snap.stanford.edu/data/) | `solcmp`, `informed` |
| Wiki-Talk, Pokec | [SNAP](https://snap.stanford.edu/data/) | `solcmp`, `informed`, `gradient`, `phi` (Pokec) |
| Hollywood, Bio-Mouse-Gene | [Network Repository](https://networkrepository.com/) | `scalability`, `phi` (Hollywood) |
| Zachary's Karate Club | `networkx.karate_club_graph()` | `karate` |

The synthetic graphs of `transition`, `gibbs` and `hardstc` are generated from fixed
seeds. The random seed is 130 throughout.
