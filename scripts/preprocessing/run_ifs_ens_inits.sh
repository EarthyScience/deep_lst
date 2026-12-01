#!/bin/bash
#SBATCH --partition=work
#SBATCH --cpus-per-task=4
#SBATCH --mem=16GB
#SBATCH --time=12:00:00
#SBATCH --array=0-3
#SBATCH --job-name=ifs_ens_inits
#SBATCH --output=/Net/Groups/BGI/people/mwessel/deep_lst/scripts/out/ifs_ens_inits_%A_%a.out

# One array task of the IFS ENS extraction: reads and writes every N_TASKS-th initialisation
# from FIRST to LAST into ifs_ens_control_2024.zarr (step "inits" of preprocess_ifs_ens.py).
# One initialisation needs about 4 minutes and 4 GB. A repeated task skips what has a marker.
# Run "python scripts/preprocessing/preprocess_ifs_ens.py setup" once before, and the steps
# "indices" and "check" after all tasks.
#
# Usage, from the repository (the number of tasks follows --array):
#   sbatch scripts/preprocessing/run_ifs_ens_inits.sh 2024-07-01T00 2024-08-31T12
#   sbatch --array=0-7 scripts/preprocessing/run_ifs_ens_inits.sh 2024-04-01T00 2024-12-31T12
# WORKDIR may point to another checkout of deep_lst: WORKDIR=<path> sbatch ...

FIRST=$1
LAST=$2
WORKDIR=${WORKDIR:-/Net/Groups/BGI/people/mwessel/deep_lst}
N_TASKS=$((SLURM_ARRAY_TASK_MAX + 1))

echo "task ${SLURM_ARRAY_TASK_ID} of ${N_TASKS} on $(hostname): ${FIRST} to ${LAST}, code in ${WORKDIR}"
export PYTHONPATH=${WORKDIR}
${WORKDIR}/.venv/bin/python -u ${WORKDIR}/scripts/preprocessing/preprocess_ifs_ens.py inits \
    --first ${FIRST} --last ${LAST} --task ${SLURM_ARRAY_TASK_ID} --n_tasks ${N_TASKS}
