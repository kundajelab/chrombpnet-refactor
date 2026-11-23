#!/bin/bash
#SBATCH --time=4:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64GB
#SBATCH --job-name=engines_center
#SBATCH --output=engines_center.%j.out
#SBATCH --error=engines_center.%j.err

# Section 5's reproducibility again, in the confident part of each region:
# the central 400 bp, and positions whose contribution score passes 0.005
# (run_center_summarize.py says exactly what it compares). Writes
# predictions_center.tsv, contributions_center.tsv and summary.txt to
# ${ROOT}/analysis/center-<N>, beside run_summarize.sh's tables, and checks its
# whole-window rows against profile-stopgrad-off/'s.
#
#   sbatch run_center_summarize.sh       # on a CPU node
#   ./run_center_summarize.sh            # here (CPU only)
#   ./run_center_summarize.sh --center 200 --min-score 0.01
#
#   ROOT=...      run tree to read     (default: site.env's ENGINES_ROOT)
#   OUT_DIR=...   where the TSVs go    (default: ${ROOT}/analysis/center-<N>)
#   CONDA_ENV=... python env           (default: site.env's CONDA_ROOT/envs/chrombpnet-pytorch)
#   WORKERS=N     datasets x folds at once (default: the job's CPUs, else 6; each holds up to ~8 GB)

set -euo pipefail

if [[ -z "${BLOG_SCRIPTS:-}" ]]; then
  if [[ -n "${SLURM_JOB_ID:-}" ]]; then BLOG_SCRIPTS="$(cd "${SLURM_SUBMIT_DIR}/.." && pwd)"
  else BLOG_SCRIPTS="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"; fi
fi
source "${BLOG_SCRIPTS}/_site.sh"
ENGINES_DIR="${ENGINES_DIR:-${BLOG_SCRIPTS}/engines}"
# shellcheck source=_common.sh
source "${ENGINES_DIR}/_common.sh"
require_sweep
[[ -n "${CONDA_ENV:-}" ]] || require_site CONDA_ROOT

CENTER=400
for (( i = 1; i <= $#; i++ )); do
  case "${!i}" in
    --center) j=$(( i + 1 )); CENTER="${!j:-}" ;;
    --center=*) CENTER="${!i#--center=}" ;;
  esac
done
ANALYSIS_DIR="${ANALYSIS_DIR:-${ROOT}/analysis}"
OUT_DIR="${OUT_DIR:-center-${CENTER}}"
[[ "${OUT_DIR}" == /* ]] || OUT_DIR="${ANALYSIS_DIR}/${OUT_DIR}"
mkdir -p "${OUT_DIR}"
CONDA_ENV="${CONDA_ENV:-${CONDA_ROOT}/envs/chrombpnet-pytorch}"
export PATH="${CONDA_ENV}/bin:${PATH}"
export CUDA_VISIBLE_DEVICES=""   # CPU only: nothing here uses a GPU
WORKERS="${WORKERS:-${SLURM_CPUS_PER_TASK:-6}}"

exec python "${ENGINES_DIR}/run_center_summarize.py" --root "${ROOT}" --ids "${IDS_FILE}" \
  --biosamples "${ENGINES_DIR}/biosamples.tsv" --out-dir "${OUT_DIR}" --workers "${WORKERS}" \
  --results "${ANALYSIS_DIR}/profile-stopgrad-off/results.tsv" \
  --contributions "${ANALYSIS_DIR}/profile-stopgrad-off/contributions.tsv" "$@"
