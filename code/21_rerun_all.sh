#!/usr/bin/env bash
# Re-run the whole experiment pipeline of the paper (in code/). Two phases:
#   A  everything that does not measure running time (independent chains run in parallel)
#   B  the timing experiments, run one after another on an otherwise idle machine
# Usage: bash 21_rerun_all.sh A|B|variants
# The processed graphs (04) and the predictions (05) are assumed to exist; variants are re-run with --skip-train.
set -u
cd "$(dirname "$0")"
LOG=../results/tables/_rerun_logs
mkdir -p "$LOG"
run() { echo "[$(date +%H:%M:%S)] $*"; "$@" > "$LOG/$(echo "$*" | tr ' /' '__').log" 2>&1 || echo "FAILED: $*" ; }

case "${1:-}" in
A)
  ( run python3 07_experiments.py main recovery ilp
    run python3 08_experiments_supplement.py baselines B_sensitivity makespan_bound
    run python3 12_case_study.py
    run python3 15_rl_baseline.py main 40 ) &
  ( run python3 11_submission_supplement.py seeds calib D expreal
    run python3 13_selection_gain.py 4
    run python3 16_calibration_methods.py ) &
  ( run python3 14_budget_vs_random.py 2
    run python3 13_selection_gain.py 2
    run python3 14_budget_vs_random.py 1
    run python3 13_selection_gain.py 1 ) &
  wait
  ;;
B)
  run python3 07_experiments.py incremental scaling
  run python3 08_experiments_supplement.py realgraph_cost
  run python3 09_metaheuristic.py tune 40
  run python3 09_metaheuristic.py main 40
  run python3 09_metaheuristic.py time 8
  run python3 08_figures.py --sr ../srep/figures
  ;;
variants)
  ( for v in lr50 transe complex distmult_lr01; do run python3 17_variant_pipeline.py "$v" --skip-train; done ) &
  ( run python3 17_variant_pipeline.py top10 --skip-train
    run python3 17_variant_pipeline.py top20 --skip-train
    LPDP_PREDS=../data/processed/preds_top20 LPDP_TABLES=../results/tables/top20 run python3 16_calibration_methods.py
    run python3 17_variant_pipeline.py strict --skip-train ) &
  wait
  ;;
*) echo "usage: bash 21_rerun_all.sh A|B|variants"; exit 1 ;;
esac
echo "[$(date +%H:%M:%S)] phase $1 finished"
