#!/bin/bash
# The one SLURM job script of deep_lst. deep_lst/launch.py submits every stage through it:
#
#   sbatch <options of a conf/slurm profile> --chdir=<repository> scripts/job.sh <command ...>
#
# Resources and thread settings come from the profile, on the sbatch command line. The job
# starts in the repository (--chdir), activates its environment and runs the command.

source .venv/bin/activate
export PYTHONPATH="$PWD"
unset SLURM_MEM_PER_GPU SLURM_MEM_PER_CPU

"$@"
