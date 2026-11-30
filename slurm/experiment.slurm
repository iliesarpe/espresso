#!/bin/bash
#SBATCH --job-name=espresso
#SBATCH --output=logs/%x_%j.txt
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=100G
#SBATCH --time=2-00:00:00
# Runs one experiment (scripts/experiment.sh EXP) in the Apptainer image.
# Submitted by `./reproduce.sh submit EXP` from the root of the repository;
# reproduce.sh sets the job name and memory of each experiment. The partition
# and the account come from the environment (SBATCH_PARTITION, SBATCH_ACCOUNT).
set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$PWD}
source "$REPO/scripts/common.sh"
esp bash ../scripts/experiment.sh "$1"
