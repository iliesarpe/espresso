#!/bin/bash
# Reproduces the experiments of the paper. See REPRODUCE.md.
#
#   ./reproduce.sh container            build the Apptainer image espresso.sif
#   ./reproduce.sh data [NAME...]       download and preprocess the datasets into src/data/
#   ./reproduce.sh test                 the unit tests
#   ./reproduce.sh smoke                a small end-to-end run to test the setup
#   ./reproduce.sh run    EXP|small     the steps of EXP on this machine
#   ./reproduce.sh submit EXP|large     EXP as a SLURM job
#   ./reproduce.sh report EXP|all       tables and figures, written to src/results/paper/
#
#   small: teaser transition gibbs hardstc karate regimes weights
#   large: datastats solcmp informed gradient scalability phi stcden
#
# Every command runs in the image (ESPRESSO_SIF, default ./espresso.sif); set
# ESPRESSO_NO_CONTAINER=1 (and PYTHON) to run on the host instead.
set -e
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$REPO"
source scripts/common.sh

SMALL="teaser transition gibbs hardstc karate regimes weights"
LARGE="datastats solcmp informed gradient scalability phi stcden"
# memory of each SLURM job; the large graphs need far more than the default
mem() {
   case $1 in
      scalability) echo 3000G ;;
      solcmp|informed|gradient|phi) echo 500G ;;
      datastats) echo 200G ;;
      stcden) echo 40G ;;
      *) echo 100G ;;
   esac
}

usage() { sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }

run() {
   case $1 in
      small) for e in $SMALL; do run "$e"; done ;;
      large) for e in $LARGE; do run "$e"; done ;;
      *) esp bash ../scripts/experiment.sh "$1" ;;
   esac
}

submit() {
   mkdir -p logs
   case $1 in
      large) for e in $LARGE; do submit "$e"; done ;;
      small) for e in $SMALL; do submit "$e"; done ;;
      *) sbatch --job-name="espresso-$1" --mem="$(mem "$1")" slurm/experiment.slurm "$1" ;;
   esac
}

tests() {
   esp $PY -m unittest discover -s . -p 'test_*.py'
   esp $PY -m unittest experiments.verify_hard_stc.test_verify_hard_stc
}

smoke() {
   # the core optimizers on a small graph, then a small hard-STC check and the teaser
   local out=results/smoke
   esp mkdir -p $out
   esp $PY n-espresso.py --dataset bitcoin_otc --alpha 1.0 -l 0.25 --p0 0.05 \
      --json_log $out/n-espresso.json
   esp $PY n-espresso-r.py --dataset bitcoin_otc --alpha 1.0 -l 0.25 -s 20 --phi 10 \
      --json_log $out/n-espresso-r.json
   esp $PY experiments/teaser/run_teaser.py
   esp $PY experiments/teaser/generate_teaser_tikz.py
   echo "smoke run complete: src/$out/, src/results/paper/figures/teaser_tikz.tex"
}

cmd=${1:-}; shift || true
case $cmd in
   container) apptainer build --fakeroot "$IMAGE" container/espresso.def ;;
   data) esp $PY download_datasets.py "$@" ;;
   test) tests ;;
   smoke) smoke ;;
   run) run "${1:?EXP required}" ;;
   submit) submit "${1:?EXP required}" ;;
   report) esp bash ../scripts/report.sh "${@:-all}" ;;
   *) usage ;;
esac
