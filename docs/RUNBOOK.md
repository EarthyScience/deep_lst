# Runbook

Operating deep_lst on the BGI cluster of the MPI for Biogeochemistry: prerequisites,
installation, directories, data and assets, and every stage of the pipeline under SLURM.
The overview is in `README.md`.

---

## 1. Before you start (cluster prerequisites)

Everything runs on the BGI cluster under SLURM. You need:

- **A cluster account** with access to the `gpu`, `work` and `big` partitions.
- **Outbound network via the proxy.** Nothing on the cluster reaches the internet unless the
  proxy module is loaded. Add this to your `~/.bashrc`; it is needed for `git`, `uv` and
  `wandb`:
  ```
  ml proxy
  ```
- **[uv](https://docs.astral.sh/uv/)**, which installs Python and every dependency.
- **Two storage areas.** Code and small outputs live in your people directory. Large
  intermediate files (the preload cache, tens of GB per training selection) go to your
  `tscratch` space, see section 4.6.

---

## 2. Installation

`uv sync` downloads the pinned Python 3.12 itself and creates `.venv` in the clone with
everything deep_lst needs:

```
cd /Net/Groups/BGI/people/<you>
git clone git@github.com:MWesselkamp/deep_lst.git
cd deep_lst
uv sync
```

Everything under `deep_lst/` runs in that venv, i.e. `source .venv/bin/activate` (what the
SLURM jobs do) or `uv run` from inside `deep_lst`.

Verify:

```
uv run pytest            # tests that need the data stores are skipped without them
```

deep_lst reads its data stores with its own readers (`deep_lst/stores/`) and does not depend
on [eodata](https://github.com/EarthyScience/eodata). eodata is still what draws a new spatial
or temporal selection (`docs/ONBOARDING.md`); it is a separate clone with an environment of
its own and is only needed for that.

Development tooling: `uv run pre-commit run --all-files` (ruff format + lint).

---

## 3. Directory structure and what the repository does not contain

The repository tracks the Python package, `conf/`, `tests/` and `scripts/` (Python entry points
and SLURM launchers). The directories below are gitignored and have to be set up per clone:

| Directory | Content | Where it comes from |
|---|---|---|
| `assets/` | index files, normalisation statistics, baselines (section 4) | **provided by the maintainer on request**, or computed (statistics, baselines) |
| `scripts/out/` | SLURM job logs | create it yourself; SLURM does not create it and jobs die silently without it |
| `experiments/` | per-run outputs: config, metrics, checkpoints; under `<run>/<version>/results/<eval>/` the forecasts, verification, tables and plots of that run, under `<run>/<version>/results/analyses/` its analyses and the variants of its inference | created by training, inference and evaluation |
| `results/` | output that belongs to no single run: exploration and analyses across runs | created by the exploration and analysis scripts |
| `wandb/` | local W&B run files | created by training |

Create the skeleton after cloning:

```
cd deep_lst
mkdir -p assets/spatial assets/temporal assets/statistics assets/baselines \
         experiments results scripts/out
```

and place the provided files as

```
assets/spatial/indices_<name>.npz         pixel selections (training selections and evaluation sets)
assets/temporal/time_indices_<split>.npz  hourly index sets for the train / val / test / statistics splits
assets/statistics/<modality>_stats_<name>.zarr   z-score statistics per (modality, training selection)
assets/baselines/<kind>/<name>.nc         persistence / climatology / ERA5(-Land) reference forecasts
```

Check these locations in a new clone:

1. Check `conf/paths.yaml` for the common store directory, any store-specific directories
   and the preload cache. The BGC cache defaults to `./cache`. On the cluster, set
   `preload_cache_root` to your scratch directory to keep using your existing product-store cache.
   See `docs/CONFIGURATION.md` for precedence and examples.
2. The launcher of the pipeline (`deep_lst/launch.py`, section 5) needs no path. The other
   SLURM launchers under `scripts/` (assets, exploration) hard-code the path of the
   maintainer's clone, most of them as `WORKDIR=` near the top; replace it with the path of your
   clone.

All other paths in `ExperimentPaths` (`assets/`, `experiments/`, `results/`) are relative to
the current working directory. **Always run from the repository root**; the launchers `cd`
there and Hydra pins its run dir to it.

---

## 4. Data and assets

### 4.1 The data stores

Training reads product stores: one zarr store per product, each a cube
`data[time, lat, lon]` on a regular latitude-longitude grid, with one field per variable. A
modality of the model reads one or several of them:

| Modality | Native grid | Stores | Role |
|---|---|---|---|
| `seviri` | 0.05 deg, Africa disc | hourly LST, daily FVC, static DEM, land/water mask, land cover | LST (the prognostic), FVC, DEM, land/water mask, land cover |
| `era5` | 0.25 deg | hourly fields, static fields | synoptic forcing, static soil/vegetation classes |
| `era5_land` | 0.1 deg | hourly fields | near-surface state (soil temperature/moisture, t2m, d2m) |
| `glofas_v4` | 0.05 deg, daily | daily fields | optional, only with `data=full_glofas` |

Which stores a modality reads and which variables come from each is set in
`conf/sources/product.yaml`; the folder of the stores is `product_root` in `conf/paths.yaml`
(`docs/CONFIGURATION.md`, sections 2 and 3.1). The README files in that folder describe every
store. The time index of a store counts hours (or days) since 1970-01-01; a cell is addressed
by its row, `lat_index * n_lon + lon_index`. The `data=` group decides which of the loaded
variables the model actually sees.

Most stores hold data on land cells only. An anchor on a masked cell has no data from that
store: without LST it contributes no sample, and a missing forcing enters the model as the
mean of that variable.

### 4.2 Asset overview and dependencies

```
assets/
  spatial/    indices_<name>.npz              which pixels   (per selection / evaluation set)
  temporal/   time_indices_<split>.npz        which hours    (fixed)
  statistics/ <modality>_stats_<name>.zarr    normalisation  (per training selection)
  baselines/  <kind>/<name>.nc                reference forecasts (per selection of an evaluation set)
  static/     <kind>_init_state_<name>.nc     site states at init (optional, verification only)
```

The important dependency: **statistics and the preload cache are keyed on the training
selection.** A new selection needs new statistics (section 4.4) and builds a new cache
(section 4.6). Baselines are keyed on the pixel selections of the evaluation sets and are
untouched by a new training selection.

`assets/static/` is optional: the vegetation and hydrological states at init that the
verification attaches where they exist, written by `scripts/assets/fvc_init_state.py` and
`scripts/assets/hydro_init_state.py`.

### 4.3 Spatial indices

One `assets/spatial/indices_<name>.npz` per selection. deep_lst reads a single key,
`src_indices`, holding **anchor-grid cell ids**:

- **Training selections** are ids on the global 5 km MajorTom grid, as eodata numbers its
  cells (`deep_lst/stores/majortom.py`); `anchor: mtg` in the config.
- **Evaluation sets** are either MajorTom selections as well (a holdout of sites) or dense
  SEVIRI pixel ids for a region (`anchor: seviri`). Their config lives in `conf/eval/<name>.yaml`
  and is selected with `eval=<name>` at inference; its `splits.test.spatial` key names the
  selection, which `ExperimentPaths.spatial_indices_path` resolves to `indices_<spatial>.npz`
  (a training selection such as `mtg_new` is evaluated by naming it there).

At preload, every modality maps the anchor ids to its own store rows by nearest neighbour
(`deep_lst/stores/anchors.py::map_to_store_rows`), so one file serves all modalities and no
per-modality index files exist. The other keys in the file (`kg_classes`, `modis_lc_classes`,
`dem_values`, ...) are per-pixel stratification classes used for evaluation-by-class and for
balance analysis; class labels, seed, axes, `n_sites` and per-class counts are recorded in
the sidecar `indices_<name>_meta.json` written by the selection script.

A training selection must not contain sites of the holdout it is validated on (`_spatial_val`
in `conf/train.yaml`) or of the holdout evaluation set it is scored on;
`docs/ONBOARDING.md`, section 1, has the check.

### 4.4 Normalisation statistics

`assets/statistics/<modality>_stats_<name>.zarr`: per-variable mean/std/min/max computed on
the **raw store values over the selection's pixels and the `statistics` timesteps**, plus the
increment statistics used to weight the loss. Computed by `scripts/assets/compute_statistics.py`
with `conf/statistics.yaml`, one modality per run:

```
python scripts/assets/compute_statistics.py modality=seviri    spatial=<name>
python scripts/assets/compute_statistics.py modality=era5      spatial=<name>
python scripts/assets/compute_statistics.py modality=era5_land spatial=<name>
```

A run needs no GPU and takes a few minutes for 3000 sites (2 min for `seviri`, about 5 min
for `era5_land`, 8 CPUs, 16 GB). `scripts/assets/compute_statistics_distributed.sh` is the
SLURM launcher for one modality, and `bash scripts/assets/launch_statistics_mtg.sh <name>`
submits all three. Training resolves `stats_spatial` from `_spatial`, so all three zarrs must
exist before you train on a selection, and a fourth from `modality=glofas_v4` for
`data=full_glofas`.

The stores, the variables (`load`), the value transform and the variables that get increment
statistics come from `conf/sources/product.yaml`, the same file training composes. Statistics
are written for the variables of the leaves `data`, `data_daily` and `data_static`. The transform is recorded in the
zarr; training stops before the preload if it differs from the transform of the run's source.
Recomputing statistics changes the preload fingerprint (below), so the cache is rebuilt
afterwards.

### 4.5 Temporal indices

`assets/temporal/time_indices_<split>.npz`, key `time_indices` (hourly positions on the store
time axis). The names used by the config are `_temporal_train`, `_temporal_val`,
`splits.test.temporal` in `conf/train.yaml` and `temporal: statistics` in
`conf/statistics.yaml`. They are generated with the temporal-selection scripts in
`eodata_slim/scripts/time_selection/` and provided together with the other assets; you should
not need to regenerate them. A period inside an existing split is written by
`scripts/assets/temporal_period.py`, which needs no eodata, for example the July and August of
the test year that `eval_mtg_new_val_jul_aug` reads:

```
python scripts/assets/temporal_period.py --name test_jul_aug --start 2024-07-01 --end 2024-09-01
```

It keeps every hour of the parent split (`--parent`, default `test`) in the period, so a bad day
of the parent stays out, and writes `time_indices_<name>.npz` with its `_meta.json`.

### 4.6 The preload cache

The datasets do not read zarr during training. At start-up `MultimodalDataset.preload_shared`
(`deep_lst/dataset/dataset.py`) loads every needed column for every selected pixel into RAM,
normalised, and saves that dict once as

```
<preload_cache_root>/preload_<spatial>_<fingerprint>.pt
```

The fingerprint hashes the anchor ids and, per modality, the stores with their variables, the
`load` list, the `transform` where one is set and the modification time of the statistics zarr.
Any change to those rebuilds the cache (about 20 min for 3000 sites); changes to model, loss, lookback, horizon or `data=`
inputs reuse it, unless the `data=` option adds a modality, as `full_glofas` does. A 3000-site selection produces a
20-30 GB file, which is why training jobs request 256 GB of RAM. There is no separate
"precache" command: the first training or inference job on a selection builds the cache as a
side effect, all later jobs load it in seconds.

**Concurrent cache builds:** each writer stages its own file and publishes it only after
the write completes. Jobs can still build the same missing cache concurrently. Run one job
first (a `smoke=true` run is enough to warm the cache), or chain jobs with
`sbatch --dependency=afterany:<jobid>` to avoid duplicate work.

Old caches are never deleted automatically; watch your tscratch quota.

### 4.7 Baselines

`assets/baselines/{persistence,climatology_hourly,climatology_smoothed_hourly,era5_land}/<name>.nc`
are physical reference forecasts per evaluation set, extracted by
`scripts/assets/run_baselines.py --region <eval name> --test_year <year> --force_sparse` (SLURM
job: `scripts/assets/run_baselines.sh`; all evaluation sets in use:
`scripts/assets/launch_baselines.sh`). The files are named after the pixel selection of the
evaluation set (`splits.test.spatial` of `conf/eval/<eval name>.yaml`), and every evaluation set
on that selection uses them: `eval_mtg_new_val_jul_aug` those of `eval_mtg_new_val`. An eval
name without an eval file (results of other branches) is looked up by the name, as before
(`ExperimentPaths.baseline_spatial`). A file holds one test year; the verification stops when
it holds none of the valid times of a forecast, as for the sets of the validation year
`eval_mtg_val` and `eval_mtg_new`. The files are written per pixel like the forecast stores. They are extracted from
the data stores, so they have to be extracted again when the stores change. Only verification
and the analyses need them; training does not.

---

## 5. Running the pipeline

The stages are: statistics (once per training selection) -> training -> inference on an
evaluation set -> verification and evaluation -> analyses of the run (optional, section 5.8).
All entry points are Python scripts taking Hydra overrides or arguments, run from the
repository root inside the deep_lst venv. On the cluster, training, inference, evaluation and
the analyses run as SLURM jobs that `deep_lst/launch.py` submits from one file per experiment, `conf/experiments/<run>.yaml`. The file holds what is
specific to the experiment, in the order of the pipeline
(`conf/experiments/v18_mlp_rollout_smoothl1_h24_full.yaml` is an example):

```yaml
# @package _global_
defaults:
  - override /model: mlp
  - override /objective: rollout
  - override /loss: smoothl1
  - override /horizon: h24
  - override /data: full

_version: <version>
tag: <tag>

# 1. data: what differs from the data option above
features:
  era5_land:
    inputs: [swvl1, swvl2, t2m, d2m, solar_zenith]
    context_vars: [swvl1, swvl2, t2m, d2m, solar_zenith]

# 2. training
_spatial: <selection>
_spatial_val: <holdout>

# 3. the stages to submit, and the evaluation sets of inference and evaluation
launch:
  stages: [train, infer, evaluate]
  evals: [<eval>, <eval>]
```

```
python -m deep_lst.launch <run> --dry-run   # prints every sbatch line and the number of jobs
python -m deep_lst.launch <run>             # submits
```

An experiment file that names the run it starts from (`from_run: <run>/<version>`) is a
fine-tuning: its stage is `finetune` in place of `train` (docs/CONFIGURATION.md, section 4).

The jobs are chained with `afterok`: the inference waits for the training, the verification
for the inference, the evaluation for the verification. A stage whose output exists is
skipped, so an experiment can be launched again to fill gaps, for example after adding an
evaluation set. `--stages <stage> ...` restricts a launch to some of the stages; `--overwrite`
repeats inference, evaluation and analyses whose output exists (a training is never repeated).
An unfinished or unconfirmed forecast stops an inference or evaluation plan before
submission, even with `--overwrite`. See section 5.5 for recovery.

Optional keys of the launch block:

| Key | Meaning |
|---|---|
| `seeds: [42, 7]` | the run is trained once per seed; a seed other than the run's own gives the replicate `<run>_s<seed>` |
| `slurm: {train: <profile>, infer: <profile>}` | profiles other than the defaults (`gpu_<model>` for the training, `gpu_infer` for the inference) |
| `variants: {<variant>: {...}}` | the same run with inputs changed relative to the forecast start, or with another init fill (section 5.9) |
| `evaluate: {months: [1, 2, 3, 4]}` | verification windows for these months, on top of the windows of the evaluation set |
| `analyses: [<analysis>]` | with the stage `analyse`: analyses of the run (section 5.8) |
| `compare: {...}` | with the stage `compare`: the plain forecast and the variants in one table and figure (section 5.10) |

The resources of every kind of job are a profile, `conf/slurm/<profile>.yaml`: `sbatch` options
and thread settings. Every job runs through `scripts/job.sh`, which activates the venv of the
repository and runs the command it is given; the job log is `scripts/out/<job name>.<jobid>`.
The launcher does not order jobs around a missing preload cache: on a new selection, launch
one experiment first (section 4.6).

A campaign, `conf/campaign/<campaign>.yaml`, is for stages on runs that exist already, with or
without an experiment file, or on several runs at once. It has the keys of a launch block and
the runs, and is launched by its name in the same way:

```yaml
stages: [infer, evaluate, analyse]
runs: [<run>, <run>]
evals: [<eval>]
analyses: [<analysis>]
```

### 5.1 Weights & Biases

Training logs to the W&B project **`deep_lst`** (set in `deep_lst/train.py`) under the account
you are logged in as; the run name is the one from `docs/ARCHITECTURE.md`, section 1. One-time setup:

```
ml proxy
uv run wandb login          # paste your API key; it is stored in ~/.netrc
```

The code sets neither entity nor mode, but the W&B SDK reads environment variables: export
`WANDB_ENTITY=<team>` before launching if the runs should land in a shared team, and
`WANDB_MODE=offline` to log locally only (the jobs inherit the environment they are submitted from). Local run files go to `wandb/` in the repo.
`smoke=true` or `wandb_logger=false` disable W&B; the CSV logger stays on.

### 5.2 Smoke test

Before anything else, check that your clone works end to end on a selection whose statistics
exist. `scripts/job.sh` runs any entry point as a job, here the training with overrides and
without an experiment file:

```
sbatch --partition=gpu --gres=gpu:1 --cpus-per-task=32 --mem=256G --time=02:00:00 \
       --output=scripts/out/smoke.%j scripts/job.sh \
       srun python3 deep_lst/train.py _spatial=<selection> smoke=true
squeue -u $USER
tail -f scripts/out/smoke.<jobid>
```

This is a 1-epoch, 3-batch run; the first one on a selection also builds the preload cache,
so expect 30-60 min. Success is `experiments/<run>_smoke/version_0/` containing
`metrics.csv` and `checkpoints/`.

### 5.3 Training

Write the experiment file of the run as shown at the top of this section. Its `defaults` name
every group of the run name, and it sets `_version`; any other key of `conf/train.yaml` can be
set in it (`window: {lookback: 72}`). A change of the data that only this experiment has is
written into the file as the difference from the data option, per modality; a feature set that
several experiments share is a file in `conf/data/`. The file name has to be the run name these
choices compose, `tag` included: the launcher refuses another name and prints the expected
one. `python deep_lst/train.py +experiments=<run> --cfg job --resolve` prints the complete
config of the experiment without running anything, and without the last two options it trains
the run outside SLURM.

The training profile is `conf/slurm/gpu_mlp.yaml` or `conf/slurm/gpu_transformer.yaml`, by the
model of the run. The global batch is 512 for both models. The MLP trains on one GPU at 512
(32 CPUs, 256 GB). The transformer trains on four GPUs with a batch of 128 each: its experiment
file sets `training: {batch_size: 128}`, and its profile asks for four GPUs and one SLURM task
per GPU (`ntasks-per-node: 4`, with 32 CPUs per task). The tasks matter: under `srun`,
Lightning starts one rank per SLURM task, so four GPUs with a single task train on one GPU.
One GPU is not enough for the transformer: on an A40 (44 GB) at lookback 168, batches of 512
and 256 run out of GPU memory and a batch of 128 takes 32.5 GB.

Since v18 the recipe (`window.lookback=168`, `model.static_encoding=integer`,
`objective.terms.increment=0`, `training.max_epochs=70`) is the config default; encode any
deviation from it in `tag`. Measured: ~8 min/epoch for the MLP (~7 h for 70 epochs with the
preload cache present). One rank of the transformer at batch 128 on an A40 takes 0.97 s per
training step and 43 min per epoch (50 h for 70 epochs), and waits for the dataloader under
1 % of the time.

The patched transformer (`model=patchtst`) trains like the transformer, on four GPUs with a
batch of 128 each, with `conf/slurm/gpu_patchtst.yaml`: every run of the patch series has the
same layout and the same global batch. Its cost is set by the number of history tokens,
`window.lookback / model.patch_size`. Measured on 2026-11-30 on one GPU at batch 512 unless the
row says otherwise, at patch size 6, on 200 training steps after 60 warm-up steps and 50
validation steps:

| `window.lookback` | History tokens | GPU | Training step | Peak GPU memory | 70 epochs |
|---|---|---|---|---|---|
| 24 | 4 | A100 80 GB | 0.31 s | 4 GB | 16 h |
| 168 | 28 | A40 | 0.73 s | 22 GB | 38 h |
| 336 | 56 | A100 80 GB | 0.65 s | 44 GB | 34 h |
| 720 | 120 | A40, A100 80 GB | out of memory | above 77 GB | not possible |
| 720, batch 256 | 120 | A100 80 GB | 0.65 s | 47 GB | 34 h |
| 720, batch 128 | 120 | A100 80 GB | 0.41 s | 24 GB | 21 h |

The time for 70 epochs is 70 x (2500 training steps + 500 validation steps). In every run the
wait for the dataloader was below 1 % of the step, so the GPU sets the pace, also at four
tokens. Memory grows by about 0.8 GB per history token: a lookback of 336 hours does not fit
on an A40 (44 GB), and one of 720 hours fits on no single GPU at batch 512. With a smaller
batch on one GPU an epoch of 2500 steps sees fewer samples; on four GPUs with a batch of 128
each the global batch and the samples per epoch are kept, and every lookback fits on an A40.
The four-GPU layout itself was not timed for the patched runs. The preload cache
does not depend on the lookback or on the model, so all of these runs read the cache of the
selection.

### 5.4 Monitoring and learning curves

- `squeue -u $USER`; job log in `scripts/out/`.
- W&B: the run appears under its run name.
- `experiments/<run>/version_N/metrics.csv`: sparse CSV with per-step rows
  (`train_loss_step_step`) and per-epoch rows (`train_loss_step_epoch`,
  `val_loss_step_epoch`, `val_loss_logits`, `val_loss_rollout`, ...). Drop NaNs per column
  before plotting; group by `epoch`. The checkpoint monitor is `val_loss_step_epoch_log`
  (the log of `val_loss_step_epoch`).

There is no plotting utility for learning curves in the package yet. The random seed is the
config key `seed` (default 42, passed to `pl.seed_everything` in `deep_lst/train.py`); for repeat
runs list `seeds:` in the launch block. The seed is not part of the run name, so the launcher puts
it into the tag of a replicate; with `deep_lst/train.py` by hand, pass `seed=<n>` and a `tag` that names it.

### 5.5 Inference

Roll a trained model out over an evaluation set (`conf/eval/<eval>.yaml`):

```
python deep_lst/infer.py eval=<eval> experiment=<run> version=version_0 \
    best=true inference_horizon=240 'splits.test.init_hours=[0, 6, 12, 18]'
```

For the launcher this is the stage `infer`: one job per run and evaluation set with the profile
`conf/slurm/gpu_infer.yaml` (1 GPU, 32 CPUs, 256 GB, 8 h), started with the defaults of
`conf/infer.yaml`. `conf/slurm/cpu_infer.yaml` runs the MLP on a CPU node when the GPU queue is
deep; name it under `slurm:` in the launch block.
Output: `experiments/<run>/<version>/results/<eval>/forecast.zarr`; a variant of the inference
writes to a folder of its own (section 5.9). The inference preload
cache is keyed on the evaluation set. Warm it with one job per set to avoid building it
more than once. Use a validation-period evaluation set for model selection and keep the test-year
sets for final numbers.

#### Checking a saved forecast

The writer creates `forecast.zarr.incomplete` beside the store before writing. It adds
`_SUCCESS` inside the store after rechunking, then removes the incomplete marker.
The same rule applies to variants and to each `<modality>.<variable>.zarr` in sensitivity.
An interrupted store can still open with the expected dimensions. Missing values can also
be valid masked pixels.

- If the incomplete marker exists, check whether the job is still running. Wait for an
  active writer. After a confirmed failure, keep the store, its marker, any
  `.rechunk.tmp` directory and dependent results together outside the active output
  folder. Retry in a clean destination. Check the planned jobs with `--dry-run` first.
- An older store without a completion record needs review. Keep it intact and confirm
  its origin with the run owner. Do not add a marker by hand.
- A completion record covers the write only. Check the checkpoint, settings and input
  data before reuse. Avoid overwriting a store while another job is reading it.

### 5.6 Verification

Three verification jobs per run, then one evaluation job depending on them:

```
python -m deep_lst.evaluation.verif_init  --experiment <run> --eval_name <eval> --version version_0 --windows all day night
python -m deep_lst.evaluation.verif_pixel --experiment <run> --eval_name <eval> --version version_0 --windows all day night
python -m deep_lst.evaluation.verif_anom  --experiment <run> --eval_name <eval> --version version_0 --windows all day night
python -m deep_lst.evaluate    --experiment <run> --eval_name <eval> --version version_0
```

A fourth pass, `verif_diurnal` (called with `--experiment`, `--eval_name` and `--version`), feeds
the diurnal figures; `evaluate` skips them when it has not run.

The passes write sums, not scores, into `verif/`, so that scores can be pooled exactly later:
`by_init.nc` per (window, init, lead), `by_pixel.nc` per (window, lead, pixel), the anomaly
moments of `anom.nc` per (window, init, lead), and `diurnal.nc` per (month of the init, solar
hour, forecast day, pixel). `evaluate` pools the init and the month out first; a grouping by
the month or the hour of the init pools within the group (section 5.10), and a correlation is
formed from the pooled moments, never averaged. The init dimension makes `anom.nc` of
`eval_mtg_new_val` (63 windows, 1460 inits) about 1 GB; the month makes `diurnal.nc` twelve
times larger, 0.3 GB on its 500 sites. The dense regions leave the month out (it would give
about 10 GB on the 16,240 pixels of `zambia`): `verification.diurnal_months` of the evaluation
set, `docs/CONFIGURATION.md`, section 5.1.

For the launcher this is the stage `evaluate`: the four passes per run and evaluation set, and
`evaluate` as a job that depends on them. The windows and the memory of the passes come from
the `verification` block of the evaluation set (`conf/eval/<eval>.yaml`):

```yaml
verification:
  windows: [plain, kg]
  memory: 500G
  monthly_maps: true
```

`windows` lists window sets (`plain`, `kg`, `fvc`, `green`; `WINDOW_SETS` in
`deep_lst/evaluation/masks.py`) or single windows, `memory` is the request of one pass, and
`monthly_maps` adds a `verif_pixel` pass with the twelve month windows for the month gifs. An
evaluation set without this block cannot be evaluated through the launcher.

The verification jobs are memory-bound (`big` partition, several hundred GB to 1 TB for dense
regions; a holdout of a few hundred sites needs much less). `evaluate` derives skill against
climatology and persistence, tables and figures into
`experiments/<run>/<version>/results/<eval>/{verif,scores,tables,plots}`. Windows such as `kg_arid`,
`kg_tropical`, `kg_temperate` give per-climate-class skill, which is what relates model
performance to the composition of the training set.

Gaps in the observations are treated in one of two ways, by the kind of quantity
(`deep_lst/evaluation/masks.py`):

- Scores in a window (`day`, `night`, a regime) pool the hourly samples of the window. A day
  counts with the hours it has; there is no minimum number of hours.
- A daily value of a window, the mean of a pixel's hourly values in the window on one day,
  needs `MIN_WINDOW_HOURS` (3) valid hours. It is formed by one function,
  `window_daily_mean`, for the drought index (section 5.8) and for the reference spreads in
  the climatology file it is standardized with. The baselines write the rule into that file,
  and the drought index refuses a file written under another rule: rerun
  `scripts/assets/run_baselines.py` for the region after changing it.

The diurnal amplitude of a forecast day has its own rule (`MIN_OBSERVED_HOURS` in
`deep_lst/evaluation/stats.py`).

---

### 5.7 Diagnostic regression, the joint head and init fill

The model is a one-step function: a window ending at hour tau, the forcings at tau+1, outputs
for tau+1. A prognostic (LST in `prognostics`) is carried forward as `state(tau) + increment`, so
the rollout needs a number at the init hour and a missing observation there makes the whole
forecast NaN. A diagnostic (`diagnostics`) is an immediate value with no prior. A diagnostic's
observed past enters the state window like a prognostic's (`model.diagnostic_history`, default
on; off = drivers only), hidden from t0+1 on because it is never carried.

- `prognostics: []`, `diagnostics: [LST]` (`conf/data/full_lstdiag.yaml`): the diagnostic
  regression, LST at every lead as an immediate estimate from the LST history and the drivers;
  `deep_lst/losses/rollout.py` skips the state and rollout terms (`objective=diagnostic` is the
  rollout objective with the rollout term off, for this data option). Forecasts exist at every init.
- LST in both lists (`conf/data/full_joint.yaml`): the joint head. The diagnostic copy is written
  as `LST_diag`; its history is not added to the window twice.
- `init_fill` (`none | gated | always`) is one question asked in two phases: where does the
  rollout take its first prior? In training (`objective.init_fill`, variants `objective=rollout_gated` and
  `objective=rollout_always`) gated starts from the observation where present and from the analysis
  elsewhere, so cloudy inits enter the rollout term; always starts every sample from the
  analysis. Both train the analysis head, the diagnostic copy at t0 from the window ending at
  t0, with the t0 slot hidden in `init_hide_fraction` of the samples so filling has a target. At
  inference (`init_fill` in `conf/infer.yaml`, null = as trained) the nowcast is the analysis for
  such models and the history nowcast (the lead-1 diagnostic one hour early) for any other joint
  model, which allows `gated` without retraining; `always` needs the analysis. An inference whose
  `init_fill` deviates from the trained one is a variant of the run's forecast, with a name and
  a folder of its own (section 5.9).

Every rollout store written since 2026-10-23 has a uniform lead axis 0..H: lead 0 holds the state
the rollout started from (`LST_pred`), the init observation (`LST_obs`), the nowcast (`LST_diag_pred`,
NaN without filling) and a boolean `LST_init_filled` per init and pixel. The evaluation drops lead 0,
so scores are unchanged, and older stores remain readable. A variant with a state mode
(`climatology`, `mask`) starts every forecast from the climatology: its `LST_init_filled` is True
wherever it has a forecast, as in an `init_fill: always` run, and its `LST_obs` at lead 0 is
still the init observation. Compare filling runs to observation-
anchored runs in the `init_obs` window (`--windows all init_obs init_gap init_filled`), and read the
dependence on the gap length from the `gap_*` windows (tables `scores_gap`, `skill_gap`).

---

### 5.8 Analyses of a trained run

An analysis asks a question of a run that exists and needs its own inference settings for it:
longer rollouts, other forecast starts, perturbed inputs. It uses the run's checkpoint and
writes everything it produces into the run's folder:

```
experiments/<run>/<version>/results/analyses/<analysis>/<eval>/
```

An analysis is a package under `deep_lst/analyses/` and an option of the same name in
`conf/analyses/`, which holds the study: the evaluation set it runs on and its settings
(`docs/CONFIGURATION.md`, section 6). It consists of steps; one step is run with
`analyses=<analysis> step=<step>`, for example

```
python deep_lst/analyse.py analyses=drought experiment=<run> step=index
```

On the cluster the steps are the stage `analyse`: name the analyses under `analyses:` in the
launch block of an experiment or in a campaign. The launcher submits one job per step, each
behind the one before it and the first behind the inference on the evaluation set of the
analysis. That set has to be listed under `evals:` unless the run's forecast on it exists. A
step whose output exists is skipped. `conf/campaign/drought_zambia.yaml` is an example.

| Analysis | Steps | What it gives |
|---|---|---|
| `sensitivity` | `forecast`, `figures` | per input of the model, the increase of the forecast error when the days of that input are shuffled: one perturbed forecast store per input, `scores.nc`, `summary.csv` and the relevance figures |
| `drought` | `forecast`, `index`, `figures` | on a dense region and for the months of a study, the standardized daytime LST anomaly of the observations and of the forecasts: at fixed leads from the standard inference, and from one long rollout per seasonal init (`forecast_seasonal.zarr`). Product `index.nc`, figures in `plots/`. |

The step `figures` reads the products only and can be repeated on the login node. Scores for
the months of a study come from the evaluation, not from the analysis: set
`evaluate: {months: [...]}` next to the analysis.

To refresh sensitivity scores from the existing reference and perturbed forecast stores, run
the forecast step with `sensitivity.score_only=true`. It scores every existing perturbed
store in each configured block, even with `sensitivity.score=false`. The variables list
selects inputs for generation. When rescoring, it tells the command which inputs must
be present. Other completed stores in the block are still scored. With `variables=null`,
the command cannot detect an input that was never written. Check the reference forecast
and keep different seeds or selections in separate runs.

```
python deep_lst/analyse.py analyses=sensitivity experiment=<run> step=forecast sensitivity.score_only=true
```

Figures and tables over several runs, for example seeds, are not launched; for the sensitivity:

```
python -m deep_lst.analyses.sensitivity.figures --experiment <run> <run> --eval_name <eval>
python -m deep_lst.analyses.sensitivity.summarise_runs --experiments <run> <run> --eval_name <eval> --out <file>.csv
```

### 5.9 Variants of the inference

A variant is the forecast of the same checkpoint with something changed: inputs held at
their value at the forecast start or taken from another source (`overrides`), or another
init fill than the trained one (`init_fill`). It needs no new code and no training. It is
written under `variants:` in the launch block of an experiment or in a campaign
(`docs/CONFIGURATION.md`, sections 2.6 and 8.2):

```yaml
stages: [infer, evaluate]
runs: [<run>]
evals: [<eval>]
variants:
  soil_persist:
    overrides:
      - {modality: era5_land, variables: [stl1, stl2, swvl1, swvl2], mode: persist_init}
```

The stages `infer` and `evaluate` then run for the plain forecast and for every variant, on
every evaluation set. A variant has the folder of an analysis, laid out like the folder of an
evaluation set, so the verification and every figure and table exist for it as well:

```
experiments/<run>/<version>/results/analyses/<variant>/<eval>/
    config.yml  forecast.zarr  verif/  scores/  tables/  plots/
```

`config.yml` is the resolved config of the inference of the variant. The jobs carry the
variant in their name (`infer_<run>_<eval>_<variant>`), a stage whose output exists in the
folder of the variant is skipped. By hand, a variant is `variant=<name>` with `overrides=...`
or `init_fill=...` for `deep_lst/infer.py`, and `--variant <name>` for the verify passes and
`deep_lst/evaluate.py`. `conf/campaign/review_future_inputs.yaml` is an example.

### 5.10 Comparing arms (stage `compare`)

The stage `compare` of a campaign puts its arms, the plain forecast of every run and every
variant (`<run>` and `<run>/<variant>`), into one table and one figure per evaluation set, each
arm scored on the samples of a reference arm (`docs/CONFIGURATION.md`, section 8.2):

```yaml
stages: [infer, evaluate, compare]
runs: [<run>]
evals: [eval_mtg_new_val_jul_aug]
variants:
  soil_persist:
    overrides:
      - {modality: era5_land, variables: [stl1, stl2, swvl1, swvl2], mode: persist_init}
compare:
  reference: <run>                       # default: the plain forecast of the first run
  group_by: [init_hour, init_month, solar_hour]
```

Per evaluation set the stage submits, for every arm but the reference, the verify passes
`verif_init`, `verif_anom` and `verif_diurnal` once more with `--campaign <campaign> --mask
<reference>`: they keep the arm's forecast only where the reference has one and write to
`results/campaigns/<campaign>/<eval>/arms/<arm>/verif/`, never next to the arm's store. Each of
these jobs (`cinit_`, `canom_`, `cdiur_<campaign>_<run>_<eval>[_<variant>]`) waits for the
inference of its arm and for that of the reference. The job `compare_<campaign>_<eval>`
(profile `evaluate`, `deep_lst/evaluation/compare.py`) waits for them and for the verify passes
of the reference, whose own verification it reads. Its outputs are in
`results/campaigns/<campaign>/<eval>/` (`docs/CONFIGURATION.md`, section 8.2). A finished arm
(its three files) is skipped; the compare job runs at every launch and rewrites the tables and
figures, so a new plot or new labels need only `uv run launch <campaign> --stages compare`.
By hand:

```
python -m deep_lst.evaluation.verif_init --experiment <run> --eval_name <eval> --variant <variant> \
    --windows <windows> --campaign <campaign> --mask <reference>
python -m deep_lst.evaluation.compare --campaign <campaign> --eval_name <eval> \
    --arms <reference> <run>/<variant> --group_by init_hour
```

The first arm after `--arms` is the reference. On the July-August set, the three passes of an
arm take under one minute each and compare under one minute.
