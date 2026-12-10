#!/bin/bash
# The reference baselines (persistence, hourly and smoothed climatology, ERA5-Land skin
# temperature) of the eval sets in use, one job per set: scripts/assets/run_baselines.sh.
# Existing files are overwritten. Every set is written per pixel (--force_sparse), as the
# inference writes its forecast stores.
#
#   bash scripts/assets/launch_baselines.sh [test_year] [sbatch dependency]
#   bash scripts/assets/launch_baselines.sh                 # test year 2024
#
# An eval set of another year (eval_mtg_val, eval_mtg_new: the validation year 2023) is
# submitted on its own:
#   sbatch scripts/assets/run_baselines.sh --region eval_mtg_val --test_year 2023 --overwrite --force_sparse

EVAL_SETS="train_mtg_new eval_mtg_new_val sahel_niger yangambi zambia"   # conf/eval/<name>.yaml
TEST_YEAR=${1:-2024}
DEPENDENCY=${2:-}

for EVAL_SET in ${EVAL_SETS}; do
    JOB_ID=$(sbatch --parsable ${DEPENDENCY:+--dependency=${DEPENDENCY}} \
        --job-name=baselines_${EVAL_SET} \
        scripts/assets/run_baselines.sh --region ${EVAL_SET} --test_year ${TEST_YEAR} --overwrite --force_sparse)
    echo "baselines_${EVAL_SET}: job ${JOB_ID}"
done
