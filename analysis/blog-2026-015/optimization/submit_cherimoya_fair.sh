#!/bin/bash
# Blog 2026-015, the like-for-like head-to-head with cherimoya: the only new
# measurements it needs, cherimoya's side of them. One job per fold on an L40S
# node (run_cherimoya.sh's array, 0-4), two arms on evaluate's parameters and
# 20,000 peaks, each warmed up untimed, then 3 rounds in a rotating order:
#   forward          cherimoya's forward alone, as forward_timer.py timed
#                    chrombpnet-refactor's for Sections 3 and 4
#   evaluate_phases  cherimoya evaluate itself, unchanged, each phase timed
# Its own run tag (<gpu>_<arch>_cherimoya-fair), so the earlier cherimoya job's
# medians are left as they are; it reuses that job's per-fold kernel cache, so
# nothing is compiled again where the cache still holds. Everything else the
# comparison quotes is reused from earlier jobs (summarize_headtohead.py lists
# which): both chrombpnet packages' commands (run_headtohead.sh), their forwards
# (run_sections34.sh) and cherimoya's commands (run_cherimoya.sh).
#
#   bash submit_cherimoya_fair.sh
#   python summarize_headtohead.py <OPTIMIZATION_OUT>
# site.env: SBATCH_L40S, SBATCH_SITE_ARGS, LOG_DIR, and run_cherimoya.sh's.
set -eo pipefail
cd "$(dirname "$(readlink -f "$0")")"   # sbatch from this folder: the jobs find ../_site.sh through it
if [[ -z "${BLOG_SCRIPTS:-}" ]]; then
  if [[ -n "${SLURM_JOB_ID:-}" ]]; then BLOG_SCRIPTS="$(cd "${SLURM_SUBMIT_DIR}/.." && pwd)"
  else BLOG_SCRIPTS="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"; fi
fi
source "${BLOG_SCRIPTS}/_site.sh"
# Slurm logs into site.env's LOG_DIR when it names one (else in this folder).
log_args () {  # %j | %A_%a -> LOGS
  LOGS=()
  [[ -n "${LOG_DIR:-}" ]] && LOGS=(-o "${LOG_DIR}/%x.$1.out" -e "${LOG_DIR}/%x.$1.err")
  return 0
}
require_site SBATCH_L40S
log_args %A_%a
# shellcheck disable=SC2086  # the site's options are word-split on purpose
ARMS=forward,evaluate_phases RUN_KIND=fair \
  sbatch ${SBATCH_SITE_ARGS} ${SBATCH_L40S} "${LOGS[@]}" --time=01:30:00 --job-name=chrombpnet_cherimoya_fair \
  run_cherimoya.sh slurm
