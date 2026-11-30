#!/usr/bin/env bash
# Q1 absolute-gamma grid: produces the logs behind Fig. 2c, the appendix figure
# fig:spectral-collapse and the Q1 numbers of the paper (see REPRODUCE.md).
#
# Determinism: every graph and start is seeded from --seed 130 (np.random.default_rng);
# nothing depends on wall-clock time. BLAS is pinned to one thread so that floating-point
# reductions (and hence iteration counts at tol 1e-8) are identical run to run.
# Environment: small experiment, run on a laptop (an Apple M2 for the paper).
# Provenance (git hash, script hash, versions, per-step runtime) -> $R/provenance.txt
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PY=${PY:-python}

R=results/transition_designed80_absolute_gamma
RR=results/transition_real_absolute_gamma
G=(--gamma-grid absolute --gamma-min 0.05 --gamma-max 16 --gamma-points 81 --no-tight-check)
mkdir -p "$R" "$RR"
LOG="$R/provenance.txt"

{
  echo "start_utc: $(date -u +%FT%TZ)"
  echo "git_head: $(git rev-parse HEAD 2>/dev/null || echo none)"
  echo "transition_experiment.py sha256: $("$PY" -c "import hashlib;print(hashlib.sha256(open('transition_experiment.py','rb').read()).hexdigest())")"
  echo "uncommitted changes to transition_experiment.py:"; git diff --stat -- transition_experiment.py 2>/dev/null || true
  echo "host: $(uname -srm)"
  "$PY" -c "import sys,numpy,scipy,pandas;print('python',sys.version.split()[0],'numpy',numpy.__version__,'scipy',scipy.__version__,'pandas',pandas.__version__)"
  echo "threads: OMP=$OMP_NUM_THREADS OPENBLAS=$OPENBLAS_NUM_THREADS VECLIB=$VECLIB_MAXIMUM_THREADS"
} > "$LOG"

step() {
  local name=$1; shift
  local t0; t0=$(date +%s)
  "$PY" transition_experiment.py "$@"
  echo "runtime_s $name: $(( $(date +%s) - t0 ))" >> "$LOG"
}

step synthetic_run   --mode full --stage run --components synthetic --synthetic-design designed80 "${G[@]}" --max-iterations 1000 --output-dir "$R"
step synthetic_retry --mode full --stage run --components synthetic --synthetic-design designed80 "${G[@]}" --retry-unconverged --max-iterations 10000 --output-dir "$R"
step synthetic_analyze --mode full --stage analyze --components synthetic --synthetic-design designed80 --gamma-grid absolute --output-dir "$R"
step real_all --mode full --stage all --components real --datasets bitcoin_otc college_msg eu_email "${G[@]}" --real-balanced-comparison --max-iterations 1000 --output-dir "$RR"
# Same retry as for the synthetic graphs. Without it, 7 gamma values of eu_email
# (0.05..0.147) have no converged start and its onset lands inside that gap (0.144
# instead of 0.368). The paper's figure uses the retried run.
step real_retry --mode full --stage run --components real --datasets bitcoin_otc college_msg eu_email "${G[@]}" --real-balanced-comparison --retry-unconverged --max-iterations 10000 --output-dir "$RR"
step real_analyze --mode full --stage analyze --components real --datasets bitcoin_otc college_msg eu_email --real-balanced-comparison --gamma-grid absolute --output-dir "$RR"

echo "end_utc: $(date -u +%FT%TZ)" >> "$LOG"
cp "$LOG" "$RR/provenance.txt"
