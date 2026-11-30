# Sourced by reproduce.sh and slurm/experiment.slurm, with REPO set to the root
# of the repository. Defines esp, which runs a command from src/ inside the
# Apptainer image (or on the host when ESPRESSO_NO_CONTAINER=1), and PY, the
# Python interpreter to call through it.
#
#   ESPRESSO_SIF            the image (default: <repo>/espresso.sif)
#   ESPRESSO_NO_CONTAINER   1 to run on the host instead of in the image
#   PYTHON                  the host interpreter when ESPRESSO_NO_CONTAINER=1 (default: python3)

: "${REPO:?REPO must be set to the root of the repository}"
IMAGE=${ESPRESSO_SIF:-$REPO/espresso.sif}

if [ "${ESPRESSO_NO_CONTAINER:-0}" = "1" ]; then
   PY=${PYTHON:-python3}
   esp() { (cd "$REPO/src" && PY="$PY" MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}" "$@"); }
else
   PY=python
   esp() {
      if [ ! -f "$IMAGE" ]; then
         echo "no image at $IMAGE: run ./reproduce.sh container, set ESPRESSO_SIF," \
              "or set ESPRESSO_NO_CONTAINER=1 to run on the host" >&2
         return 1
      fi
      APPTAINERENV_PY=python apptainer exec --bind "$REPO:/workspace" --pwd /workspace/src "$IMAGE" "$@"
   }
fi
