<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.svg">
    <img src="docs/logo-light.svg" width="180" alt="ESPRESSO logo: a cup of coffee holding a graph with strong (solid) and weak (dashed) edges">
  </picture>
</p>

# ESPRESSO: probabilistic edge strength under triadic pressure

[![tests](https://github.com/iliesarpe/espresso/actions/workflows/tests.yml/badge.svg)](https://github.com/iliesarpe/espresso/actions/workflows/tests.yml)
[![WSDM 2027](https://img.shields.io/badge/WSDM-2027-4b44ce.svg)](#citation)
[![arXiv](https://img.shields.io/badge/arXiv-2611.40916-b31b1b.svg?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.40916)
[![Python 3.10](https://img.shields.io/badge/python-3.10-3776AB.svg?logo=python&logoColor=white)](container/environment.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**[Reproducing the paper](REPRODUCE.md)** | **[Implementation notes](docs/IMPLEMENTATION.md)** | **[Citation](#citation)**

Code of the paper **"ESPRESSO: Probabilistic Edge Strength under Triadic Pressure"**
(Oettershagen and Sarpe, WSDM 2027).

Strong Triadic Closure (STC) labels each edge of a social network as *strong* or *weak*:
if a node has strong ties to two other nodes, then those nodes must be connected.
ESPRESSO assigns each edge a *probability* of being strong instead of a hard label. The
probabilities minimize an objective that combines the expected STC cost of the induced
distribution over labelings with entropy regularization. The repository contains
- **N-ESPRESSO**, the exact algorithm: mirror descent with a closed-form learning rate,
  with linear convergence above a regularization threshold;
- **N-ESPRESSO-R**, the sampling-based variant, which avoids listing the triangles of the
  graph and scales to large and dense graphs;
- all the code of the experiments of the paper.

## Citation

```bibtex
@inproceedings{oettershagen2027espresso,
  title     = {{ESPRESSO}: Probabilistic Edge Strength under Triadic Pressure},
  author    = {Oettershagen, Lutz and Sarpe, Ilie},
  booktitle = {Proceedings of the Twentieth ACM International Conference on Web Search and Data Mining (WSDM '27)},
  year      = {2027},
  doi       = {10.1145/3862322.3863473}
}
```

## Simple example

```sh
conda env create -f container/environment.yml && conda activate espresso
cd src
python n-espresso.py --dataset bitcoin_otc --alpha 1 -l 0.25 -q --output p.txt
```

The command computes the probabilities of the 21,492 edges of the Bitcoin OTC trust
network (shipped in `src/data/`) and writes one line `u v p_e` per edge to `p.txt`:

```
1 2 0.400340
1 3 0.402190
1 4 0.399271
...
```

## Methods included

$m$ is the number of edges, $\alpha$ the weight of the weak edges, $\lambda$ the weight
of the STC violations and $\gamma$ the weight of the entropy.

| Method | Script | Description |
|---|---|---|
| N-ESPRESSO | `src/n-espresso.py` | exact gradient; $\gamma$ is set from the wedge structure of the graph unless `--gamma_override` is given |
| N-ESPRESSO-R | `src/n-espresso-r.py` | exact triangles only for edges with $\min(d_u,d_v)\le\phi$, a sample of size $s$ (`-s`) for the others; `--phi auto` chooses $\phi$ from the clustering of the graph |
| ESPRESSO-GD | `src/espresso.py` | projected-gradient (Adam) baseline, without convergence guarantee |

Both N-ESPRESSO scripts take `--dataset NAME` (a graph of `src/download_datasets.py`,
downloaded on first use) or `--input FILE`, a text file with one edge `u v [w]` per line;
`--alpha`, `-l/--lambd`, `-i/--iterations`; `--output FILE` for the probabilities and
`--json_log FILE` for parameters, runtimes and the objective at each iteration.
`python src/n-espresso.py --help` lists all the options.

## Installation

The code requires Python 3.10 with NetworkX, NumPy, SciPy, pandas, scikit-learn,
Matplotlib and seaborn (`container/environment.yml`). The experiments also require a
C++17 compiler for the dataset statistics and LaTeX for the figures; the Apptainer image
`container/espresso.def` provides everything:

```sh
./reproduce.sh container    # builds espresso.sif
./reproduce.sh test         # unit tests
./reproduce.sh smoke        # small end-to-end run
```

Set `ESPRESSO_NO_CONTAINER=1` (and `PYTHON=...`) to run the same commands on the host.

## Reproducing the paper

```sh
./reproduce.sh run small        # the experiments on small graphs (a laptop)
./reproduce.sh submit large     # the experiments on large graphs (SLURM)
./reproduce.sh report all       # every table and figure, in src/results/paper/
```

[REPRODUCE.md](REPRODUCE.md) lists which experiment produces which figure or table, the
datasets, and the hardware of the paper.

## License

MIT, see [LICENSE](LICENSE). The STC-DEN baseline of Wickrama Arachchi et al. (KDD 2024)
is not redistributed; `scripts/fetch_stcden_baseline.sh` downloads it from its authors
(see `src/baselines/stc_den_kdd24/PROVENANCE.md`).

The logo is drawn by `docs/make_logo.py`: the edges in the cup are labeled by
N-ESPRESSO with the parameters of Figure 1, solid for strong ties ($p_e > 1/2$) and
dashed for weak ties.
