#!/bin/bash
# Writes the tables and figures of the paper from the outputs of the
# experiments, from src/. Called through esp by reproduce.sh.
#
#   scripts/report.sh EXP...       EXP as in scripts/experiment.sh, or all
#
# Tables go to results/paper/tables/ (ESPRESSO_TABLES_DIR), figures to
# results/paper/figures/ (ESPRESSO_FIGURES_DIR). With all, an experiment whose
# outputs are missing is reported and skipped.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../src"
PY=${PY:-python}
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/matplotlib}
export ESPRESSO_TABLES_DIR=${ESPRESSO_TABLES_DIR:-$PWD/results/paper/tables}
export ESPRESSO_FIGURES_DIR=${ESPRESSO_FIGURES_DIR:-$PWD/results/paper/figures}
T=$ESPRESSO_TABLES_DIR
F=$ESPRESSO_FIGURES_DIR
mkdir -p "$T" "$F"

ALL="teaser transition gibbs hardstc karate regimes weights datastats solcmp informed gradient scalability phi stcden"

report() {
   case $1 in
      teaser)      $PY experiments/teaser/generate_teaser_tikz.py ;;
      transition)
         local abs=results/transition_designed80_absolute_gamma real=results/transition_real_absolute_gamma
         $PY plotting.py --kind transition_onset --transition-dir $abs --real-transition-dir $real --out "$F" &&
         $PY plotting.py --kind transition_collapse --transition-dir $abs --real-transition-dir $real --out "$F" &&
         $PY plotting.py --kind transition_residual --transition-dir results/transition_designed80 --out "$F" &&
         $PY plotting.py --kind transition_irregularity --transition-dir results/gallai_irregularity --out "$F" ;;
      gibbs)       $PY parse_gibbs_marginals_table.py --latex --out-dir "$T" ;;
      hardstc)     $PY parse_hard_stc_tables.py --latex --out-dir "$T" ;;
      karate)      $PY generate_karate_tikz.py && $PY run_karate_nespresso.py ;;
      regimes)     $PY plotting.py --kind regimes --out "$F" ;;
      weights)     $PY parse_espresso_vs_weights_table.py --latex --out-dir "$T" ;;
      datastats)   $PY parse_dataset_stats_table.py --latex --out-dir "$T" ;;
      solcmp)      $PY parse_solution_comparison_table.py --latex --out-dir "$T" ;;
      informed)    $PY parse_informed_stc_table.py --latex --out-dir "$T" ;;
      gradient)
         for d in pokec wiki-talk; do
            $PY plotting.py --kind gradient_l1_ceiling --dataset $d \
               --lambdas 0.05 0.25 --eps-targets 15 --out "$F" || return 1
         done ;;
      scalability) $PY parse_scalability_table.py --latex --out-dir "$T" ;;
      phi)         $PY parse_autophi_table.py --latex --out-dir "$T" ;;
      stcden)      $PY parse_stcden_table.py --latex --out-dir "$T" ;;
      *) echo "unknown experiment: $1 (one of: $ALL)" >&2; return 2 ;;
   esac
}

[ $# -gt 0 ] || set -- all
if [ "$1" = all ]; then
   failed=""
   for e in $ALL; do
      echo "== report $e"
      report "$e" || failed="$failed $e"
   done
   [ -z "$failed" ] || echo "skipped (outputs missing or incomplete):$failed"
else
   for e in "$@"; do report "$e" || exit 1; done
fi
echo "tables in $T, figures in $F"
