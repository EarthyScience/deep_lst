# Configuration

Every entry point is configured with [Hydra](https://hydra.cc) from the files in `conf/`. This
document describes every root file, every group, every option and every key. The yaml files
themselves carry no explanation; this is the place for it.

Related: how a run is named and how a `config.yml` of an older layout is read is in
`docs/ARCHITECTURE.md`, section 1. The assets that keys point to (index files, statistics,
preload cache) are in `docs/RUNBOOK.md`, section 4.

---

## 1. Layout

One root file per entry point:

| Root file | Entry point | Composes |
|---|---|---|
| `conf/train.yaml` | `deep_lst/train.py` | the groups `sources`, `model`, `objective`, `loss`, `optim`, `horizon`, `data` |
| `conf/finetune.yaml` | `deep_lst/finetune.py` | all of `conf/train.yaml`, plus its own keys |
| `conf/infer.yaml` | `deep_lst/infer.py` | the group `eval` |
| `conf/analyse.yaml` | `deep_lst/analyse.py` | all of `conf/infer.yaml`, plus the group `analyses` |
| `conf/statistics.yaml` | `scripts/assets/compute_statistics.py` | the group `sources` |

A group is a directory under `conf/`; an option is one file in it. Each group writes one
section of the config and nothing else:

| Group | Section it writes | Default | Options |
|---|---|---|---|
| `sources` | `sources` | `product` | `product` |
| `model` | `model` | `mlp` | `mlp`, `transformer`, `patchtst` |
| `objective` | `objective` | `rollout` | `rollout`, `rollout_gated`, `rollout_always`, `diagnostic` |
| `loss` | `objective.pointwise` | `smoothl1` | `smoothl1`, `mse`, `mae` |
| `optim` | `optim` | `adamw_cosine` | `adamw_cosine` |
| `horizon` | `window` (the key `horizon`) | `h24` | `h4`, `h8`, `h12`, `h24`, `h48`, `h72`, `h120` |
| `data` | `features` (one option also `modality_ids`) | `full` | section 3.2 |
| `eval` | `splits.test` and `eval_name` | `gobabeb` | section 5.1 |
| `analyses` | the section named like the option; it also chooses the option of `eval` | required | section 6 |

On the command line, `group=option` picks a file and `key=value` overrides one value, with dots
for nested keys:

```
python deep_lst/train.py model=transformer objective=rollout loss=smoothl1 horizon=h48 data=full \
    window.lookback=72 training.max_epochs=40 tag=<tag>
```

`python deep_lst/train.py --cfg job --resolve` prints the composed config without running
anything, and `--help` lists the options of every group. Every run saves its composed config as
`config.yml` in its run directory; that file, not `conf/`, is the record of what a run did.

The SLURM launcher `deep_lst/launch.py` reads `conf/experiments/` (one file per experiment, a
Hydra group as well), `conf/campaign/` and `conf/slurm/`. They are described in section 8.

Every root file ends with a `hydra:` block that keeps Hydra from changing the working directory,
from writing its own output directory and from logging below warning level. It is not meant to
be edited.

---

## 2. `conf/train.yaml`

### Data and cache paths

Training, fine-tuning, inference, the analyses, statistics and baseline generation select
a paths profile. The default `paths=bgc` reads the site settings from `conf/paths.yaml`.
Use `paths=local` for stores under `./data` and a separate cache at `./cache/local`.
The baseline script uses `--paths local`.

`product_root` is the common directory of the stores; every store is read
from `<product_root>/<store name>.zarr`. Add an entry to `store_roots` for a store that lives
elsewhere:

```yaml
store_roots:
  seviri_product_hourly_lst: /data/other
```

Here the LST store is read from the separate directory and all other stores from
`product_root`. A null entry explicitly selects the common root. The store names of every
modality are in `conf/sources/product.yaml` (section 3.1).

Set `preload_cache_root` in the paths config or override it on the command line.
The BGC default is `./cache`. The previous per-user scratch directory and
`DEEP_LST_CACHE_ROOT` are no longer selected automatically. To keep using an existing
product-store cache, set `preload_cache_root` to its directory. Relative paths start at
the working directory.

```
uv run python deep_lst/train.py paths=local
uv run python deep_lst/train.py paths.product_root=/data/stores paths.preload_cache_root=/scratch/deep_lst-cache
uv run python scripts/assets/compute_statistics.py modality=seviri +paths.store_roots.seviri_product_hourly_lst=/data/other
```

Use `+` to add a store to `store_roots` and leave it off to override an existing entry.
If you change the common `product_root`, set a separate `preload_cache_root` to avoid reusing
a cache generated from the old stores. A store-specific root is included in the cache key.
Use a fresh cache directory also when replacing data in place. A cache hit does not
check the contents of the product files.

For inference and sensitivity, `+paths.experiment_root=/path/to/experiments` selects
the parent of `<run>/<version>/` for both `config.yml` and `checkpoints/`.

### 2.1 Selections and splits

| Key | Default | Meaning |
|---|---|---|
| `config_version` | `3` | layout of the config; written into every `config.yml`. Not to be overridden. A `config.yml` of an earlier version is lifted to the current one when it is loaded (`docs/ARCHITECTURE.md`, section 1). |
| `_spatial` | `mtg_new` | training pixel selection: the index file `indices_<_spatial>.npz` under `assets/spatial/` |
| `_spatial_val` | `eval_mtg_new_val` | pixel selection that training validates and tests on. The default is a spatial holdout of 500 sites disjoint from the default `_spatial`. Set it to the value of `_spatial` to validate on the training pixels. |
| `_temporal_train` | `train_full_2023b10` | hours of the training split: the index file `time_indices_<name>.npz` under `assets/temporal/`. The default is every hour of 2016 to 2022. |
| `_temporal_val` | `val_2023b10` | hours of the validation split. The default is days 11 to 20 of every month of 2023 (2880 hours), so every season is validated. |
| `_version` | `v18` | data and selection generation; first token of the run name |

These five keys are shorthands. They are used through `splits`, which says for each of `train`,
`val` and `test` which pixels and hours it reads:

| Key under `splits.<split>` | Meaning |
|---|---|
| `spatial` | pixel selection of the split |
| `stats_spatial` | selection whose statistics normalise the data. It is the training selection for all three splits, and it stays the training selection when an evaluation set replaces `spatial` at inference. |
| `anchor` | grid the selection's cell ids live on: `mtg` (MajorTom 5 km grid, used for site selections) or `seviri` (SEVIRI pixel ids, used for dense regions) |
| `temporal` | hours of the split (name of a temporal index file) |
| `init_hours` | optional; keep only forecast starts at these UTC hours. Set by `conf/infer.yaml`, not used in training. |

Defaults: `train` reads `_spatial` and `_temporal_train`; `val` reads `_spatial_val` and
`_temporal_val`; `test` reads `_spatial_val` and `test_period_00` (the first 14 days of the test
year 2024), which is the short test pass at the end of training. The full test year is
evaluated by inference (section 5).

Train, validation and test are separated by calendar year, so no gap for lookback or horizon is
needed between them.

### 2.2 `window`

| Key | Default | Meaning |
|---|---|---|
| `window.lookback` | `168` | hours of history the model sees before the forecast start |
| `window.horizon` | `24` (group `horizon`) | hours forecast during training. Every training sample spans `lookback + horizon + 1` hours. |

Both values hold for every modality. `horizon=h48` sets `window.horizon` to 48; the options are
listed in section 1. Inference can roll out further than the trained horizon (section 5).

### 2.3 `modality_ids`

Default `[era5, era5_land, seviri]`: the modalities that are loaded and preloaded. A modality
that is defined in `sources` but missing here is not read. `data=full_glofas` adds `glofas_v4`.

### 2.4 `training`

| Key | Default | Meaning |
|---|---|---|
| `training.max_epochs` | `70` | number of epochs. Also sets the length of the learning-rate schedule (section 3.6). |
| `training.batch_size` | `512` | batch size per process. With several GPUs every GPU gets a batch of this size. |
| `training.limit_train_batches` | `2500` | batches per epoch. **An epoch is this fixed number of batches, not a pass over the data.** Keep it an integer: the schedule length is `max_epochs` x `limit_train_batches`. |
| `training.limit_val_batches` | `500` | validation batches per epoch |
| `training.limit_test_batches` | `1.0` | share of the test split used after training (`1.0` = all of it) |
| `training.overfit_batches` | `0.0` | debugging: train and validate on this share of the data only |
| `training.num_workers` | `24` | data-loading worker processes per split |
| `training.pin_memory` | `true` | page-locked memory for the transfer to the GPU |
| `training.prefetch_factor` | `2` | batches each worker prepares ahead |

Set in `deep_lst/train.py` and not configurable: mixed precision (bf16), gradient clipping at
norm 1.0, and one process per visible GPU.

### 2.5 Logging and run flags

| Key | Default | Meaning |
|---|---|---|
| `wandb_logger` | `true` | log to the W&B project `deep_lst` |
| `csv_logger` | `true` | write the run directory with `config.yml`, `metadata.json`, `metrics.csv` and the checkpoints. Leave it on. |
| `early_stopping` | `false` | stop when `objective.checkpoint_monitor` has not improved for 7 epochs. Off because the learning-rate schedule is sized to `max_epochs` and the best epoch of a run is usually among its last; stopping early cuts the decay short. The best checkpoint is kept either way. |
| `profiler` | `false` | not read by any code |
| `smoke` | `false` | `smoke=true`: 1 epoch of 3 batches per split, no W&B, run name gets `_smoke`. For checking that a setup works. |
| `tag` | `null` | free suffix of the run name. Put into it whatever distinguishes the run and is not in the name already (selection, seed, lookback). |
| `seed` | `42` | random seed of the initialisation and the data order |
| `hpo` | `false` | `hpo=true` replaces `optim.learning_rate`, `optim.weight_decay`, `model.dropout`, `model.hidden_sizes` and `training.batch_size` by the result of a hyper-parameter search (`deep_lst/nas/hpo.py`) |
| `hpo_path` | `nas/hpo_best.json` | file that `hpo=true` reads |
| `resume_ckpt` | `null` | path to a `last.ckpt`; continues a run that hit the walltime, with its epoch, optimiser and schedule. The continued run logs to the next `version_N` directory. |

### 2.6 `overrides`

Inputs changed relative to the forecast start of every sample, as the dataset serves them
(`deep_lst/dataset/overrides.py`). A list, empty by default: the stored inputs. The same key
exists in `conf/infer.yaml` (section 5), where the variants of a campaign set it (section 8.2);
in a training or a fine-tuning it acts on every split.

```yaml
overrides:
  - {modality: era5_land, variables: [stl1, stl2, swvl1, swvl2], mode: persist_init}
```

| Key of an entry | Meaning |
|---|---|
| `modality` | a modality of the run |
| `variables` | variables of that modality. With `persist_init` and `source`: inputs of the run that are read from a store on a time axis; static variables, computed features and LST as the state of the model are refused. With `climatology` and `mask`: a state of the model on the hourly leaf (LST); every other variable is refused. |
| `mode` | `persist_init`: after the forecast start the variable keeps its last valid value at or before the start, searched within the lookback. `source`: after the forecast start the variable comes from a forcing source. `climatology`: every hour of the state up to and including the forecast start (the lookback and the start state) is its smoothed hourly climatology. `mask`: the lookback of the state is missing, the start state is its smoothed hourly climatology. |
| `source` | with `mode: source`: the name of the forcing source. Registered: `era5_degraded`, the ERA5 and ERA5-Land inputs as a 3-hourly forecast would provide them, filled back to hourly (`deep_lst/dataset/forcing_sources.py`; inits at 00, 03, ... UTC only); `climatology`, the smoothed hourly climatology of an hourly input. The interface is described in `deep_lst/dataset/overrides.py`. |

The history the model sees and the input of every forecast step are packed from the same
variable, so an override changes both.

The climatology (`source: climatology` and the modes `climatology` and `mask`) is that of the
LST baseline (`deep_lst/baselines/climatology.py`): per cell, day of year and UTC hour, the
mean over the hours within ±7 days of the day of year, from the years of the preload before the
year of the first forecast start of the split (2016-2023 for the evaluation sets of 2024). It is
built in memory when the dataset is built (about 3 s per variable on 500 sites); a missing
value stays missing. Under `climatology` and `mask` the store keeps the true observation at
lead 0 and records every forecast as filled at the start (`LST_init_filled`), like a run with
`init_fill: always`. For now these two modes need `init_fill: none`.

---

## 3. Groups of `conf/train.yaml`

### 3.1 `sources`

The data stores, one block per modality. `conf/sources/product.yaml` is the single definition
that training, inference, the baselines and the statistics script share. A modality reads from
one or several product stores; all stores of a modality are on the same grid.

| Key under `sources.<modality>` | Meaning |
|---|---|
| `stores` | the stores of the modality and, for each, the variables read from it: `<store name>: [variables]`. A store name is the file name without `.zarr`; it selects the reader (`deep_lst/stores/`). |
| `load` | the role of every variable in memory, by leaf (below). Every variable listed here has to be listed under exactly one store. This is what reaches memory, not what the model sees; the model's variables are chosen in the `data` group and have to be listed here. |
| `transform` | optional; a value transform applied to the leaf `data` before the normalisation. `signed_log1p` is sign(x) * log(1 + \|x\|), for variables that span orders of magnitude. The statistics have to be computed under the same transform; training checks this before it reads data. |
| `increment_vars` | variables of the leaf `data` for which the statistics script also computes the statistics of the 1-hour increment. Read by `scripts/assets/compute_statistics.py` only. Listing a variable here does not make it a prognostic of the model. |
| `quality_mask` | optional and not set: `{field, se_max, target}` sets `target` to missing where the metadata variable `field` exceeds `se_max` |

The folder of the stores comes from `conf/paths.yaml` (section 2).

Leaves under `load`:

| Leaf | Holds |
|---|---|
| `data` | variables on the hourly axis; the values of a daily store (`glofas_v4`) are repeated over the 24 hours of a day |
| `data_daily` | daily variables of an hourly modality, repeated over their day |
| `data_static` | continuous fields without time axis |
| `data_static_categorical` | class codes without time axis; a cell without a value has the code -1 |
| `metadata` | quality fields of the observations, kept as stored |

The leaves `data`, `data_daily` and `data_static` are normalised with the statistics of the
modality; class codes and metadata are not.

What `product` defines:

| Modality | Stores | Loaded | `increment_vars` |
|---|---|---|---|
| `era5` | `era5_product`, `era5_static_product` | `data`: sp, u10, v10, ssrd, strd, tp, tcwv, tcc; `data_static_categorical`: tvh, tvl, lsm, slt | none |
| `era5_land` | `era5_land_product` | `data`: stl1, stl2, swvl1, swvl2, t2m, d2m, skt | swvl1, swvl2, stl1, stl2 |
| `glofas_v4` | `glofas_v4_product` | `data`: rowe, sd, swir, dis24; `transform: signed_log1p` | none |
| `seviri` | `seviri_product_hourly_lst`, `seviri_product_daily_mdfvc`, `seviri_product_static_dem`, `seviri_product_static_lwmask`, `seviri_product_static_landcov` | `data`: LST; `data_daily`: FVC; `data_static`: DEM; `data_static_categorical`: LWMASK, LANDCOV; `metadata`: quality_flag, standard_error | LST |

ERA5-Land `skt` is loaded for the ERA5-Land reference forecast of the verification and is a
model input only in the data options that name it. `lsm` of `era5_static_product` is 1 only
where a cell is entirely land.

Changing `stores`, `load` or `transform` changes the preload cache key, so the cache is rebuilt
(`docs/RUNBOOK.md`, section 4.6). Changing the `data` option does not.
A store-specific root from `paths.store_roots` is included in that key using its resolved path.

### 3.2 `data`

The role of every variable in the model, per modality, written to `features.<modality>`:

| Key | Meaning |
|---|---|
| `inputs` | variables the model receives for the hour it predicts: the forcings at that hour, the static fields and the computed features |
| `context_vars` | variables the model receives over the whole lookback window. A prognostic listed here is not passed twice; its history is in the state window already. |
| `prognostics` | state variables. The model predicts their 1-hour increment, and the forecast is carried forward as state + increment, so a forecast needs an observation (or an estimate) at its start. |
| `diagnostics` | variables predicted directly at every lead, without a previous state |

A variable has to be in the `load` list of its source, or be one of the computed features
`solar_zenith`, `doy_cos`, `doy_sin`, `hod_cos`, `hod_sin`, which are derived from position and
time when a sample is served (`docs/ARCHITECTURE.md`, section 2). The order of the modalities in
`sources` and of the variables in each list fixes the channel order of the model's tensors.

Options. "As `full`" means the lists of `full` with the stated difference.

| Option | Content |
|---|---|
| `full` | `era5`: sp, u10, v10, ssrd, strd, tp, tcwv, tcc, solar_zenith as inputs and context. `era5_land`: stl1, stl2, swvl1, swvl2, t2m, d2m, solar_zenith as inputs and context. `seviri`: FVC, DEM, LWMASK, LANDCOV, solar_zenith, doy_cos, doy_sin, hod_cos, hod_sin as inputs; LST as prognostic and context; no diagnostic. |
| `full_era5static` | as `full`, plus the ERA5 static fields tvh, tvl, lsm, slt as `era5` inputs |
| `full_skt` | as `full_era5static`, plus ERA5-Land skt as input and context |
| `full_glofas` | as `full_era5static`, plus the modality `glofas_v4` with swir, rowe, dis24 as inputs and context. Sets `modality_ids` to include `glofas_v4`. |
| `full_joint` | as `full`, with LST as prognostic and as diagnostic (the joint head). The diagnostic copy is the model's estimate of the start state, needed by `init_fill`. |
| `full_lstdiag` | as `full`, with LST as diagnostic only: no prognostic, and no `seviri` context variable |
| `noera5` | as `full`, without any `era5` input or context |
| `noera5land` | as `full_era5static`, without any `era5_land` input or context |
| `nosevaux` | as `full_era5static`, without the `seviri` inputs FVC, DEM, LWMASK, LANDCOV |
| `noera5static_nostl` | as `full`, without ERA5-Land stl1, stl2 |
| `noera5static_skt` | as `noera5static_nostl`, plus ERA5-Land skt as input and context |

All options except `full_glofas` read the same stores and variables, so they share one preload
cache per selection.

### 3.3 `model`

The architecture only. Nothing about the loss or the optimiser lives here.

Keys of every backbone:

| Key | `mlp` | `transformer`, `patchtst` | Meaning |
|---|---|---|---|
| `model.name` | `mlp` | `transformer`, `patchtst` | the backbone |
| `model.dropout` | `0.005` | `0.005` | dropout probability |
| `model.activation` | `gelu` | `gelu` | activation function: `gelu` or `relu` |
| `model.static_encoding` | `integer` | `integer` | how class codes (LANDCOV, LWMASK, the ERA5 statics) enter the model: `integer` = as numbers, `embedding` = through a learnable embedding per variable |
| `model.diagnostic_history` | `true` | `true` | `true`: the observed past of a diagnostic enters the state window like that of a prognostic, and is hidden from the forecast start on because a diagnostic is never carried forward. `false`: the window holds the prognostics only, and a diagnostic is predicted from the forcings alone. Has no effect on a diagnostic that is a prognostic as well. |

Keys of `mlp`:

| Key | Default | Meaning |
|---|---|---|
| `model.hidden_sizes` | `[1024, 512, 256, 256, 128]` | width of every hidden layer |
| `model.use_residual` | `true` | adds a skip connection around the first hidden layer that has the same width as the one before it (here the second 256) |
| `model.use_layer_norm` | `true` | layer normalisation in every hidden layer |

Keys of `transformer`:

| Key | Default | Meaning |
|---|---|---|
| `model.d_model` | `256` | width of a token |
| `model.n_heads` | `4` | attention heads |
| `model.n_layers` | `4` | encoder layers |
| `model.dim_feedforward` | `512` | width of the feed-forward block of a layer |
| `model.attention` | `causal` | `causal`: a history token attends to its past only. `full`: every token attends to the whole window. The token that makes the prediction sees the whole window either way. |
| `model.norm_first` | `false` | `true` normalises before attention and feed-forward instead of after |
| `model.encoder_weights` | `None` | not read by any code |

Keys of `patchtst`, the transformer with a patched lookback: every key of `transformer` with
the same default except `norm_first`, and

| Key | Default | Meaning |
|---|---|---|
| `model.patch_size` | `6` | hours of the lookback that form one history token. `1` is one token per hour, as in `transformer`. |
| `model.norm_first` | `true` | pre-norm layers, followed by one LayerNorm before the head. With `false` (post-norm, as in `transformer`) the run with a lookback of 24 h diverged at epoch 33 (2026-12-01). |

`window.lookback` has to be a multiple of `model.patch_size`; training refuses any other
combination before it reads data. A lookback of 168 hours gives 28 history tokens instead of
168. `model.attention` then acts on the patch tokens. The run name carries neither the lookback
nor the patch size, so put both into `tag`:

```
python deep_lst/train.py model=patchtst objective=rollout loss=smoothl1 horizon=h24 data=full \
    window.lookback=336 model.patch_size=6 tag=p6_lb336
```

### 3.4 `objective`

What training minimises. The section is turned into the objective object as it stands
(`deep_lst.lit_module.build_objective`); `deep_lst/losses/rollout.py` has no default for any of
these keys.

For every sample the objective scores the leads 1 to `window.horizon`, in two branches:

- **teacher-forced**: every lead is predicted on its own from the observed window that ends
  one hour before it.
- **rollout**: the leads are predicted in sequence, and each prediction of a prognostic is
  written into the window of the next lead, as at inference. This branch needs a prognostic;
  without one it is empty.

| Key | Default | Meaning |
|---|---|---|
| `objective._target_` | `deep_lst.losses.RolloutLoss` | class of the objective |
| `objective.kind` | `rollout` | `rollout` or `diagnostic`. Read by the check of objective against data option (section 6) and by inference. |
| `objective.terms.teacher_forcing` | `1.0` | weight of the state and diagnostic errors in the teacher-forced branch |
| `objective.terms.rollout` | `1.0` | weight of the state and diagnostic errors in the rollout branch. `0` skips the branch altogether. |
| `objective.terms.increment` | `0.0` | weight of the error of the predicted 1-hour increment, divided by the increment's standard deviation from the statistics; counted in both branches |
| `objective.pointwise` | group `loss` | function every term is scored with (section 3.5) |
| `objective.detach_rollout` | `false` | `false`: gradients flow back through all earlier steps of the rollout. `true`: a prediction is cut from the graph before it enters the next window, so every step is trained for its own error only. |
| `objective.min_valid_fraction` | `0.05` | a term counts as zero for a batch in which less than this share of its prediction-target pairs is valid (target observed, prediction not missing) |
| `objective.init_fill` | `none` | where the training rollout takes its first state from. `none`: the observation at the forecast start; samples without one drop out of the rollout branch. `gated`: the observation where there is one, else the model's own estimate. `always`: the model's estimate for every sample. |
| `objective.init_hide_fraction` | `0.5` | used with `init_fill` `gated` or `always`: share of samples in which the observation at the forecast start is hidden from the window when the model estimates the start state, so that it learns to fill a missing one |
| `objective.checkpoint_monitor` | `val_loss_step_epoch_log` | validation metric that selects `best.ckpt` (lower is better) and that early stopping follows |

A weight multiplies its term, and a weight of 0 skips the term. At least one weight has to be
non-zero.

With `init_fill` `gated` or `always` the objective has one more part, the **analysis**: the
diagnostic copy of the prognostic is predicted for the forecast start itself, from the window
that ends there. That estimate is what fills a missing start state, in training and at
inference.

Logged metrics, per stage (`train`, `val`, `test`): `<stage>_loss_step` is the total,
`<stage>_loss_logits` the teacher-forced branch, `<stage>_loss_rollout` the rollout branch and
`<stage>_loss_analysis` the analysis. `val_loss_step_epoch` is the epoch mean of the validation
total and `val_loss_step_epoch_log` its logarithm.

Options:

| Option | Differs from `rollout` in | Needs |
|---|---|---|
| `rollout` | | a data option with a prognostic |
| `rollout_gated` | `init_fill: gated` | `data=full_joint` |
| `rollout_always` | `init_fill: always` | `data=full_joint` |
| `diagnostic` | `kind: diagnostic`, `terms.rollout: 0.0`, `checkpoint_monitor: val_loss_step_epoch` | `data=full_lstdiag` |

`diagnostic` is the regression of a variable that is never carried forward: only the
teacher-forced diagnostic term remains.

### 3.5 `loss`

The function that turns predictions and targets into one number. It is applied to the entries
where prediction and target are both present and returns their mean.

| Option | Function | Keys |
|---|---|---|
| `smoothl1` | smooth L1 (Huber): quadratic for errors below `beta`, linear above | `beta: 1.0`. Values are normalised, so 1.0 is one standard deviation. |
| `mse` | mean squared error | |
| `mae` | mean absolute error | |

`_target_` names the function and `_partial_: true` tells Hydra to hand it over uncalled; any
other key of the option is passed to the function as an argument.

### 3.6 `optim`

`adamw_cosine` is AdamW with a linear warm-up followed by a cosine decay.

| Key | Default | Meaning |
|---|---|---|
| `optim.learning_rate` | `3.7e-4` | learning rate at the end of the warm-up |
| `optim.weight_decay` | `0.0001` | weight decay of AdamW |
| `optim.warmup_steps` | `20000` | batches over which the learning rate rises linearly from a tenth of `learning_rate` to `learning_rate`. `0` = no warm-up. |
| `optim.eps` | `1.0e-8` | epsilon of AdamW |

After the warm-up the learning rate follows a cosine down to 1e-6, which it reaches at batch
`training.max_epochs` x `training.limit_train_batches`. Changing either of the two therefore
changes the schedule.

### 3.7 `horizon`

`h<N>` sets `window.horizon` to N hours (section 2.2).

---

## 4. `conf/finetune.yaml`

Continues training from the weights of an existing run. It contains all of `conf/train.yaml`,
so every key and group above applies, with these additions and changed defaults:

| Key | Default | Meaning |
|---|---|---|
| `from_run` | required | `<run>/<version>` of the run to start from, e.g. `from_run=<run>/version_0` |
| `checkpoint` | `best` | `best` or `last`: which checkpoint of that run |
| `optim.learning_rate` | `5e-5` | lower than in training |
| `optim.warmup_steps` | `0` | no warm-up |
| `training.max_epochs` | `25` | |

`model.hidden_sizes` and `model.use_residual` are taken from the source run, whatever the
command line says, so that its weights fit. The weights are loaded strictly, the seed is set
as in training, and there is no test step: the fine-tuned run is scored by inference and
evaluation. Its name (choices and `tag`) must differ from that of its source.

An experiment file that names `from_run` is a fine-tuning: `deep_lst/launch.py` composes it
against `conf/finetune.yaml` and runs it with the stage `finetune` in place of `train`
(example: `conf/experiments/v19_mlp_rollout_smoothl1_h24_full_notcc_ft_ifs_control.yaml`).

---

## 5. `conf/infer.yaml`

Rolls a trained run out over an evaluation set. The run's own `config.yml` supplies the model,
the objective, the sources and the features; `conf/infer.yaml` adds what is specific to the
inference and replaces the test split.

| Key | Default | Meaning |
|---|---|---|
| `experiment` | required | name of the run |
| `version` | `version_0` | version directory of the run |
| `eval_name` | set by the `eval` option | name of the evaluation set; the forecasts are stored under it |
| `verification` | set by the `eval` option, else `null` | windows and memory of the verification of the set (section 5.1). The inference does not read it. |
| `best` | `true` | `true` loads `best.ckpt`, `false` loads `last.ckpt` |
| `land_water_mask` | `true` | keep land pixels only (LANDCOV classes 1 to 16); drops ocean and inland water |
| `inference_horizon` | `240` | length of the rollout in hours. Has to be at least the horizon the run was trained with. |
| `variant` | `null` | name of a variant of the inference: required when `overrides` is set or `init_fill` differs from the trained one. The forecasts then go to the folder of the variant (below). |
| `overrides` | `[]` | inputs changed relative to the forecast start (section 2.6) |
| `init_fill` | `null` | what a forecast starts from when the observation at its start is missing. `null`: as the run was trained (`objective.init_fill`). `none`: no forecast for such a start. `gated`: the model's own estimate where the observation is missing. `always`: the model's estimate for every start. |
| `splits.test.init_hours` | `[0, 6, 12, 18]` | forecasts start at these UTC hours only. `null` = every hour. |
| `analysis.batch_size` | `24768` | samples per batch |
| `analysis.num_workers` | `16` | data-loading worker processes |
| `analysis.prefetch_factor` | `4` | batches each worker prepares ahead |

`init_fill` `gated` and `always` need a run with LST as prognostic and diagnostic
(`data=full_joint`). The estimate is the analysis if the run was trained with
`objective.init_fill` `gated` or `always`. For a joint run trained with `none` it is the
diagnostic prediction for the first lead, used one hour early; `always` is not available for
such a run.

An inference with `overrides`, or with an `init_fill` that differs from the trained one, is a
variant of the run's forecast and has to be named (`variant=<name>`). It writes to a folder of
its own, laid out like the folder of an evaluation set, and saves its resolved config there:

```
experiments/<run>/<version>/results/analyses/<variant>/<eval>/
    config.yml  forecast.zarr  verif/  scores/  tables/  plots/
```

The verify passes and `deep_lst/evaluate.py` read and write that folder with
`--variant <name>`. On the cluster the variants are the `variants` of a launch block or a
campaign (section 8.2).

In every forecast store, lead 0 holds the state the forecast started from, the observation at
the start and, per start and pixel, whether the start state was filled.

### 5.1 `eval`

An option names the evaluation set and overrides `splits.test`. The `spatial` name needs its
index file under `assets/spatial/`, the `temporal` name its file under `assets/temporal/`. An
option may also set the inits (`splits.test.init_hours`) and the length of the rollout
(`inference_horizon`) of its set; the keys of section 5 then hold for every run inferred on it.

| Option | `spatial` | `anchor` | `temporal` |
|---|---|---|---|
| `eval_mtg_new_val` | `eval_mtg_new_val` | `mtg` | `test` |
| `eval_mtg_new_val_jul_aug` | `eval_mtg_new_val` | `mtg` | `test_jul_aug`, inits at 00 and 12 UTC, `inference_horizon: 144` |
| `eval_mtg` | `eval_mtg` | `mtg` | `test` |
| `eval_mtg_val` | `eval_mtg` | `mtg` | `val_2023b10` |
| `eval_mtg_new` | `mtg_new` | `mtg` | `val_2023b10` |
| `train_mtg_new` | `mtg_new` | `mtg` | `test` |
| `train_mtg` | `mtg` | `mtg` | `test` |
| `antananarivo`, `bouamir`, `dahra`, `gobabeb`, `johannesburg`, `passage`, `sahel_niger`, `west_africa`, `yangambi` | `eval_<option>` | `seviri` | `test` |
| `zambia` | `eval_zambia_drought` | `seviri` | `test` |

`test` is the test year 2024 (8760 hours from 1 January), `test_jul_aug` its hours of July
and August (1488 hours). `eval_mtg_new_val_jul_aug` is the sample set of the forecast-forcing
arms: the IFS forecast reaches 144 h. The options with `anchor: mtg` are site selections
(holdouts, or the training sites over the test year); those with `anchor: seviri` are dense
regions.

The verification finds the baselines, the classes and the init states of an evaluation set
through its `spatial` selection, so sets on one selection share them (`docs/RUNBOOK.md`,
section 4.7).

An option can carry a `verification` block. `deep_lst/launch.py` reads it when it
evaluates a run on the set; an option without the block cannot be evaluated through it.

| Key | Meaning |
|---|---|
| `verification.windows` | what the verify passes get as `--windows`: window sets (`plain`, `kg`, `fvc`, `green`; `WINDOW_SETS` in `deep_lst/evaluation/masks.py`) or single windows |
| `verification.memory` | memory request of one verify pass, e.g. `500G` |
| `verification.monthly_maps` | `true` adds a `verif_pixel` pass with the twelve month windows, for the month gifs. Default `false`. |
| `verification.diurnal_months` | whether `verif_diurnal` keeps the month of the init in its sums per pixel. Default: yes on site selections (`anchor: mtg`), no on the dense regions (`anchor: seviri`: `antananarivo`, `bouamir`, `dahra`, `gobabeb`, `johannesburg`, `passage`, `sahel_niger`, `west_africa`, `yangambi`, `zambia`), where the month would make the file twelve times larger (about 10 GB on `zambia`). |
| `verification.baselines` | the reference forecasts the verify passes score and the tables and figures show: any of `clim_smooth`, `persistence`, `era5land` (ERA5-Land skin temperature), always with the first two, which the anomalies, the maps and the site figures need. Default: all three. Read by the verify passes themselves (`deep_lst.evaluation.common.reference_baselines`), so a pass run by hand scores the same. `eval_mtg_new_val_jul_aug` leaves out `era5land` (reviewer item A4). |

---

## 6. `conf/analyse.yaml` and the group `analyses`

An analysis acts on a run that exists: it uses the run's checkpoint, with its own inference
settings where it needs them, and writes its forecast stores, products and figures to
`experiments/<run>/<version>/results/analyses/<analysis>/<eval>/`. `conf/analyse.yaml` contains
all of `conf/infer.yaml`, plus:

| Key | Default | Meaning |
|---|---|---|
| `analyses` (group) | required | the analysis: an option of `conf/analyses/`, with the package of the same name under `deep_lst/analyses/` |
| `step` | required | the step of the analysis to run. The steps of an analysis are listed in its package; the launcher submits one job per step (section 8). |

```
python deep_lst/analyse.py analyses=drought experiment=<run> step=index
```

An option holds the study: it chooses the evaluation set (the option of `eval` the analysis
runs on, to be replaced with `eval=<eval>` on the command line), may change keys of
`conf/infer.yaml`, and writes the section named like itself. The resolved config of the last
step that ran is saved in the folder of the analysis as `config.yml`.

### 6.1 `sensitivity`

Measures how much a trained run depends on each of its inputs: one input at a time is
perturbed, the forecast is repeated and compared with the unperturbed one. Steps: `forecast`
(the perturbed forecasts and their scores), `figures`. The option runs on `eval_mtg_new_val`
with forecasts started at 00 UTC only (`splits.test.init_hours: [0]`) and 12 loader workers.

| Key | Default | Meaning |
|---|---|---|
| `sensitivity.method` | `permute_days` | the perturbation: whole days of the input are shuffled, per pixel |
| `sensitivity.blocks` | `[month, all]` | one set of perturbed forecasts per block. `month`: days are shuffled within their calendar month, which keeps the seasonal cycle and destroys the day-to-day anomalies. `all`: days are shuffled over the whole record, which destroys the seasonal cycle as well. |
| `sensitivity.variables` | `null` | inputs to perturb, as `["<modality>.<variable>", ...]`. `null` = every input that is read from a store and varies in time. |
| `sensitivity.seed` | `0` | random seed of the shuffle |
| `sensitivity.score` | `true` | score the perturbed forecasts against the run's own forecast after writing them |
| `sensitivity.score_only` | `false` | rescore all saved forecasts in the selected blocks without running inference. If variables are listed, each must be present in every block. |

### 6.2 `drought`

The standardized daytime LST anomaly of the observations and of the forecasts over the months
of a study, on a dense region (`deep_lst/analyses/drought/sti.py` defines the index). Steps:
`forecast` (one long rollout per seasonal init), `index` (the product `index.nc`), `figures`.
The option runs on `zambia`. The region needs its baselines written by
`scripts/assets/run_baselines.py` with `--force_sparse`: the smoothed climatology file holds
the climatology and the reference spreads the index is standardized with. Index and spreads
form their daily values under the same rule (`docs/RUNBOOK.md`, section 5.6).

| Key | Default | Meaning |
|---|---|---|
| `drought.months` | `[1, 2, 3, 4]` | months of the study, in the test year of the climatology file of the region |
| `drought.lead_hours` | `[26, 72, 228]` | leads at which the forecasts of the standard inference are compared with the observations |
| `drought.lead_half_width` | `6` | a forecast at a lead is the mean over the daytime hours within this many hours of it |
| `drought.map_dekad` | `2` | dekad of every month the maps show: `1` (days 1 to 10), `2` (11 to 20) or `3` (21 to the end) |
| `drought.events` | two dates | dates marked in the figure of the area means per init and lead; `[]` for none |
| `drought.seasonal.temporal` | `test_zambia_seasonal` | forecast starts of the seasonal rollouts (name of a temporal index file) |
| `drought.seasonal.init_hours` | `[0]` | UTC hours of those starts |
| `drought.seasonal.horizon` | `2880` | length of a seasonal rollout in hours |
| `drought.seasonal.batch_size` | `2048` | samples per batch of the seasonal rollout |

---

## 7. `conf/statistics.yaml`

Computes the normalisation statistics of one modality over one selection. The stores, the
variables (`load`), the transform and the `increment_vars` come from the `sources` group
(section 3.1). Statistics are written for the variables of the leaves `data`, `data_daily` and
`data_static`; a variable added to `load` later needs the statistics to be computed again.

| Key | Default | Meaning |
|---|---|---|
| `modality` | required | `seviri`, `era5`, `era5_land` or `glofas_v4`; one modality per run |
| `spatial` | `mtg_new` | selection the statistics are computed on. Training looks the statistics up by `splits.<split>.stats_spatial`, so this has to be the training selection of the runs that use them. |
| `temporal` | `statistics` | hours the statistics are computed on (name of a temporal index file) |
| `anchor` | `mtg` | grid of the selection |
| `num_workers` | `8` | data-loading workers |

---

## 8. Experiments, campaigns and SLURM profiles

Read by `deep_lst/launch.py`, which submits the stages of the pipeline as SLURM jobs
(`docs/RUNBOOK.md`, section 5).

### 8.1 `conf/experiments/`

One file per experiment: a training run and what is done with it. It is a Hydra group, added
to `conf/train.yaml` with `+experiments=<run>`:

- Its `defaults` name one option of `model`, `objective`, `loss`, `horizon` and `data` (as
  `override /<group>: <option>`).
- Below them it sets `_version` and any other key of `conf/train.yaml` (section 2). A section
  that a group writes can be changed in part: `features.<modality>.inputs` replaces the inputs
  of one modality of the data option and leaves the others.
- The file name is the run name these choices compose, `tag` included
  (`docs/ARCHITECTURE.md`, section 1); the launcher checks it.
- The `launch` block is read by the launcher only and is not part of the run's `config.yml`.

The group is called `experiments` because `experiment` is a key of `conf/infer.yaml`.

| Key of `launch` | Default | Meaning |
|---|---|---|
| `stages` | required | any of `train`, `infer`, `evaluate`, `analyse`, `compare` |
| `evals` | required with `infer`, `evaluate` or `compare` | options of the group `eval` (section 5.1) |
| `seeds` | the seed of the run | the run once per seed. A seed other than the run's own gives the replicate `<run>_s<seed>`. |
| `slurm.train` | `gpu_<model>` | profile of the training jobs |
| `slurm.infer` | `gpu_infer` | profile of the inference jobs |
| `evaluate.months` | none | months (1 to 12) passed to the verify passes and to `deep_lst/evaluate.py` as `--months` |
| `analyses` | required with `analyse` | options of the group `analyses` (section 6). An analysis runs on the evaluation set its option names; that set needs the run's forecast, so list it under `evals` unless the forecast exists. |
| `variants` | none | variants of the inference (section 8.2): `infer` and `evaluate` run for each of them on every evaluation set, next to the plain forecast |
| `compare` | see section 8.2 | the settings of the stage `compare` (section 8.2) |

### 8.2 Campaigns

A campaign, `conf/campaign/<campaign>.yaml`, runs stages on runs that exist already or on
several runs at once. Plain yaml, not a Hydra group. It has the keys of a launch block and

| Key | Default | Meaning |
|---|---|---|
| `runs` | required | run names. The stage `train` needs the experiment file of each; `infer`, `evaluate`, `analyse` and `compare` need the trained run only. With `seeds`, every run needs its experiment file. |

### Variants

A variant is the inference of the same checkpoint with something changed. It is written
inline in the launch block or the campaign, under a name of lower-case letters, digits and
underscores that is not the name of an analysis:

```yaml
variants:
  soil_persist:
    overrides:
      - {modality: era5_land, variables: [stl1, stl2, swvl1, swvl2], mode: persist_init}
  gated:
    init_fill: gated
```

| Key of a variant | Meaning |
|---|---|
| `overrides` | inputs changed relative to the forecast start (section 2.6) |
| `init_fill` | another start state than the trained one (section 5) |

A variant names one or both. The launcher checks every variant against every run of the
campaign: the overrides against the inputs of the run, the init fill against its objective.
A variant that only names the init fill a run was trained with is skipped for that run: it is
the plain forecast. The outputs of a variant are in its folder (section 5);
`conf/campaign/review_future_inputs.yaml` is an example.

### The stage `compare`

The stage `compare` puts the arms of a campaign into one table and one figure per evaluation
set. An arm is the plain forecast of a run, `<run>`, or a variant of it, `<run>/<variant>`;
a campaign has one arm per run and per variant that changes the run's forecast. One arm is
the reference. Every other arm is scored on the samples where the reference has a forecast:
its verify passes run once more with the reference's forecast store as a sample mask, into
the campaign's folder, and leave the arm's own verification as it is. Where an arm has no
forecast at a sample of the reference, it is scored on the overlap and its coverage (its
count over the reference's) is in the table. The reference itself is not verified again.

```yaml
stages: [infer, evaluate, compare]
runs: [v18_mlp_smoothl1_h24_full]
evals: [eval_mtg_new_val_jul_aug]
variants:
  soil_persist:
    overrides:
      - {modality: era5_land, variables: [stl1, stl2, swvl1, swvl2], mode: persist_init}
compare:
  group_by: [init_hour]
```

Every key of the block `compare` is optional:

| Key of `compare` | Default | Meaning |
|---|---|---|
| `reference` | the plain forecast of the first run | the arm the others are scored against, `<run>` or `<run>/<variant>` |
| `metrics` | `[rmse, bias, skill, acc, r2]` | the scores: RMSE, bias, skill against every baseline of the evaluation set, centered anomaly correlation, anomaly R2 |
| `windows` | `all`, `day`, `night` and the Koeppen-Geiger groups, as far as verified | windows of the verification (`verification.windows` of the evaluation set) |
| `days` | every forecast day | the forecast days of the table |
| `group_by` | none | scores also per `init_hour`, `init_month` (of the init) or `solar_hour` (local solar hour of the valid time, by forecast day, windows `all` and the Koeppen-Geiger groups only), besides all inits |
| `labels` | every arm, named by the variant, or the run where the arms are of several runs | the arms to compare, in this order, and their names in the tables and figures, `{<arm>: <label>}`; the reference must be one of them, an arm without a label is left out |

The scores pool the sums of the verification over the inits of a group and over the leads of a
forecast day before they are formed; a correlation comes from the pooled moments. The outputs,
in `results/campaigns/<campaign>/<eval>/`: `compare.csv` (every arm, group, window and forecast
day, each score with its difference to the reference, the count and the coverage),
`compare_<score>.tex` (the arms by window and forecast day), `compare.pdf` (the scores by lead
hour, a column per window), `compare_<grouping>.pdf` (the same per group), `compare.nc` (the
scores by lead hour), and `arms/<arm>/verif/` (the verification of every arm but the
reference). `conf/campaign/v18_soil_jul_aug.yaml` is an example.

When the reference is verified on the windows `kg_<group>_<day|night>` (day: local solar hour
10-15, night: 22-03), compare also draws the score card `compare_scorecard.pdf`
(`deep_lst/evaluation/scorecard.py`) and writes its numbers to `compare_scorecard_<score>.tex`.
Its columns are the Koeppen-Geiger groups, each by day and by night, and the forecast days. The
first block of rows holds every other arm against the reference (RMSE reduction in %, |bias|
reduction in K, ACC gain), the second every arm against each baseline (skill in %). Every value
is signed so that positive is better: blue = better, red = worse, on bins that are fixed for
every campaign. A dashed box marks the days from which the arm is no longer skilful: in the ACC
rows from the day its ACC is below 0.5, in a skill row from the day that skill is below 0.

Compare always draws a second card, `compare_scorecard_solar.pdf`, with the same rows. Its
columns are the Koeppen-Geiger groups, each on the first and the last forecast day of `days`, and
the local solar hours 0-23, from the arms' `diurnal.nc`. Here every hour below the limit has its
own box. Its numbers are in `compare.csv` when `group_by` has `solar_hour`.

### 8.3 `conf/slurm/`

One file per kind of job. `sbatch` holds `sbatch` options by their long names (`partition`,
`gres`, `cpus-per-task`, `mem`, `time`, ...), `env` the environment variables set for the job
(thread counts). `gpu_mlp`, `gpu_transformer` and `gpu_patchtst` are the training profiles, `gpu_infer` and
`cpu_infer` the inference profiles; `verif`, `verif_diurnal` and `evaluate` belong to the
verify passes and `deep_lst/evaluate.py`; `analyse` is for the steps of an analysis that run
no model (the profile of every step is named in the package of the analysis). `verif` has no memory of its own: it comes from
`verification.memory` of the evaluation set.

---

## 9. What has to fit together

`deep_lst/train.py` and `deep_lst/finetune.py` stop before reading any data when:

- `objective=diagnostic` is combined with a data option that has a prognostic or no diagnostic;
- `objective.init_fill` is `gated` or `always` and a prognostic has no diagnostic copy
  (anything but `data=full_joint`);
- the statistics of a modality were computed under another `transform` than its source names;
- an entry of `overrides` names a variable that cannot be overridden (section 2.6).

Not checked, and to be kept in mind:

- The statistics for `_spatial` have to exist for every modality in `modality_ids`.
- `_spatial`, `seed`, `window.lookback` and any other override are not part of the run name;
  put them into `tag` (`docs/ARCHITECTURE.md`, section 1).
- `inference_horizon` at inference is independent of `window.horizon` at training, but not
  smaller.
