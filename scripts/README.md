# scripts

## Submitting an experiment with `job.sh`

`job.sh` is the one SLURM job script of the pipeline. It activates the environment of the
repository and runs the command it is given. It sets no resources: they go on the `sbatch`
command line.

Train the experiment `conf/experiments/<run>.yaml` as one job, from the repository root:

```
mkdir -p scripts/out
sbatch --partition=gpu --gres=gpu:1 --cpus-per-task=32 --mem=256G --time=24:00:00 \
       --output=scripts/out/train_<run>.%j scripts/job.sh \
       srun python3 deep_lst/train.py +experiments=<run>
```

- Submit from the repository root: `job.sh` looks for `.venv` in the directory the job starts in.
- `scripts/out/` has to exist, or the job dies without a log.
- Everything after `scripts/job.sh` is the command of the job. Any other entry point works the
  same way, for example `srun python3 deep_lst/infer.py eval=<eval> experiment=<run>`.

For training, inference and evaluation as chained jobs, do not write these lines by hand: give
the experiment a `launch` block and let the launcher submit it through `job.sh`, with the
resources of the profiles in `conf/slurm/`.

```
python -m deep_lst.launch <run> --dry-run   # prints the sbatch lines
python -m deep_lst.launch <run>             # submits
```

Experiment files and profiles are described in `docs/RUNBOOK.md`, section 5.
