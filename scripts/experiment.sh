#!/bin/bash
# Runs all the steps of one experiment, from src/. Called through esp by
# reproduce.sh and slurm/experiment.slurm; see REPRODUCE.md for what each
# experiment computes and which figure or table it feeds.
#
#   scripts/experiment.sh EXP      EXP is one of the experiments listed below
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../src"
PY=${PY:-python}
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/matplotlib}

SMALL="bitcoin_otc college_msg eu_email"
LARGE="twitch_gamers gemsec_facebook wiki-talk pokec"

case ${1:-} in
   # --- small experiments (a laptop) ------------------------------------------
   teaser)
      $PY experiments/teaser/run_teaser.py ;;
   transition)
      PY=$PY ./run_q1_absolute_gamma.sh
      $PY transition_experiment.py --mode full --synthetic-design designed80 \
         --output-dir results/transition_designed80 --overwrite
      $PY gallai_irregularity_experiment.py --mode full \
         --output-dir results/gallai_irregularity --overwrite ;;
   gibbs)
      $PY gibbs_marginal_experiment.py --mode full --output-dir results/gibbs_marginals --overwrite ;;
   hardstc)
      $PY -m experiments.verify_hard_stc.run --random-graphs 100
      $PY -m experiments.verify_hard_stc.run_nespresso ;;
   karate)
      $PY independent_karate_lp2/verify_karate_lp2.py
      $PY run_karate_nespresso.py ;;
   regimes)
      $PY driver.py --type hyperparam
      $PY driver.py --type gamma-free ;;
   weights)   # reuses the operating cell of the hyperparam sweep (run regimes first)
      $PY driver.py --type q1q3 ;;
   # --- large experiments (the HPC machine) -----------------------------------
   datastats)
      $PY download_datasets.py
      $PY collectdatastats.py --out results/dataset_stats/dataset_stats.json ;;
   solcmp)
      $PY driver.py --type solution-compare --datasets $SMALL $LARGE --budget-s 3600 ;;
   informed)  # reads the probabilities written by solcmp (run it first)
      $PY driver.py --type stc-scalability --datasets $SMALL $LARGE --budget-s 3600 ;;
   gradient)
      $PY driver.py --type grad-convergence-scalability --datasets wiki-talk \
         --sample-sizes 3 4 5 10 15 --budget-s 3600
      $PY driver.py --type grad-convergence-scalability --datasets pokec \
         --sample-sizes 2 4 5 6 7 --budget-s 10000 ;;
   scalability)
      $PY driver.py --type scalability ;;
   phi)
      $PY driver_autophi.py ;;
   stcden)    # needs ../scripts/fetch_stcden_baseline.sh and the regimes logs (operating point)
      [ -f baselines/stc_den_kdd24/construct_stc_den.py ] || {
         echo "the KDD'24 baseline is missing: run scripts/fetch_stcden_baseline.sh first" >&2; exit 1; }
      $PY driver_stcden.py --datasets bitcoin_otc,college_msg,eu_email,ego_facebook \
         --lambdas 0.2,0.4,0.6,0.8 --gamma 0.1 --rounding both --budget 900 ;;
   *)
      sed -n '2,7p' "$0" | sed 's/^# \{0,1\}//'
      echo "experiments: teaser transition gibbs hardstc karate regimes weights" \
           "datastats solcmp informed gradient scalability phi stcden" >&2
      exit 2 ;;
esac
