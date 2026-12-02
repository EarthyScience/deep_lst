# Roadmap: review, forecast forcing and model experiments

Agreed on 2026-11-27. It covers three sets of experiments: the reviewer requests, real forecast
forcing from the ECMWF IFS ensemble, and a patched transformer with a lookback series. It says
what the experiments share and cuts the work into sessions that each end in a tested state.

Names in backticks exist in the repository. Names in *italics* are planned.

The rule for all of it: an experiment is a file that composes in
`python -m deep_lst.launch <name> --dry-run` before anything is launched.

---

## 1. Decisions

- **Two reference runs, both new (v19):** one MLP and one transformer, trained on the current
  product stores with the v18 settings. The MLP trains on one GPU. The transformer trains on
  four GPUs with a batch of 128 each: on one A40 it runs out of memory at a batch of 512 and
  of 256 (measured 2026-11-30). The model of the submitted manuscript is replaced. No switch
  for the hour-of-day encoding of older checkpoints is built.
- **The MLP is the base of every experiment** that is not about the transformer itself
  (it trains in about 7 hours). The only transformer experiments are the patch series. The
  diagnostic model is an MLP first.
- **Scores are reported on the validation sites in 2024:** `eval_mtg_new_val`, the full year,
  leads to 240 h. Only the arms with IFS forcing use July and August 2024, inits at 00 and
  12 UTC, leads to 144 h.
- **The IFS comparison runs on a model trained without total cloud cover** (`tcc`), because the
  IFS store has no `tcc` in 2024. This run is the ERA5 control of that comparison.
- **In the IFS arm the land state comes from IFS** (soil temperature and moisture, 2 m
  temperature and dewpoint, at 0.25 degree), not from ERA5-Land held at init.
- **Generalisation:** one dedicated run leaves out all three regions: Zambia, Yangambi, Sahel.
- **No bootstrap for now.** Arm differences are reported without an interval (section 6).
- **A forecast variant is written inline in the campaign file,** not in a config group.
- **An inference with another init fill becomes a variant** and loses its file suffix.

## 2. Three kinds of experiment

| Kind | Written as | Output |
|---|---|---|
| New weights (train, finetune) | one file in `conf/experiments/` | `experiments/<run>/version_0/` |
| Same weights, modified inputs (variant) | *variants* block in a file in `conf/campaign/` | `experiments/<run>/version_0/results/analyses/<variant>/<eval>/` |
| Comparison of arms | stage `compare` of a campaign | *results/campaigns/\<campaign\>/\<eval\>/* |

A variant folder has the layout of an eval folder: forecast store, `verif`, `scores`, `tables`,
`plots`. The standard verification runs on it unchanged.

Example, soil state held at its init value (reviewer item B2). One file:

```yaml
# conf/campaign/review_future_inputs.yaml
stages: [infer, evaluate, compare]
runs: [v19_mlp_rollout_smoothl1_h24_full]
evals: [eval_mtg_new_val]
variants:
  soil_persist:
    - {modality: era5_land, variables: [stl1, stl2, swvl1, swvl2], mode: persist_init}
  fvc_persist:
    - {modality: seviri, variables: [FVC], mode: persist_init}
```

Adding the transformer reference to `runs` scores the same variants on it.

## 3. Shared building blocks

**Block 1: input overrides in the dataset.** A new module *deep_lst/dataset/overrides.py*,
called per sample in `deep_lst/dataset/dataset.py` after the quality mask. Config key
*overrides*, empty by default. Each mode acts relative to the init time of the sample:

| Mode | Effect |
|---|---|
| *persist_init* | after init, the variable keeps its last finite value at or before init |
| *climatology* | the lookback of the state is replaced by the smoothed climatology |
| *mask* | the lookback of the state is missing, the start state is the climatology |
| *source* | after init, the variable comes from another forcing source |

The dataset hands the model one window per modality, and the forcing history slides into the
forecast period during the rollout. An override on the named channels, before they are packed,
changes the step input and the history together. Training reads the same dataset, so
fine-tuning on forecast forcing needs no second code path.

**Block 2: forcing sources.** What mode *source* reads: ERA5 aggregated to 3-hourly and
disaggregated back (*era5_degraded*, built with the preload, its own cache key), and the IFS
control forecast by init and lead (*ifs_control*). One disaggregation module serves both. A
missing IFS init raises; ERA5 is never substituted.

**Block 3: variants in the launcher.** `deep_lst/launch.py` reads the *variants* block and fans
the stages `infer` and `evaluate` out per run, eval set and variant.

**Block 4: stage `compare`.** `deep_lst/evaluation/compare.py`, which replaces the former
ablation table: the arms of a campaign in one table and one figure, by lead day, day and night,
climate regime and init hour. Every arm is scored on the samples of the reference arm: its
verify passes run once more with the reference's forecast as a sample mask, into the
campaign's folder.

## 4. Experiment register

| Experiment | Kind | Run or campaign | Session |
|---|---|---|---|
| Reference MLP | train | *v19_mlp_rollout_smoothl1_h24_full* | S1 |
| Reference transformer, patch arm A0 | train | *v19_transformer_rollout_smoothl1_h24_full* | S1 |
| ERA5 control without `tcc` | train | *v19_mlp_rollout_smoothl1_h24_full_notcc* | S1 |
| No ERA5-Land inputs (B1) | train | MLP with `conf/data/noera5land.yaml` | S1 |
| Diagnostic model (C2): forcing history and LST history | train | MLP with `conf/data/full_lstdiag.yaml`, `conf/objective/diagnostic.yaml` | S1 |
| Diagnostic model without LST history | train | the same with the tag *nohist* | S1 |
| Input importance (X1) | analysis | `deep_lst/analyses/sensitivity` on the reference MLP | S1 |
| Patch arms A1, B024, B168, B336, B720 (C3) | train | five files, campaign *patch_lookback* | S2 |
| Soil (B2) and FVC (D1) held at init | variant | campaign `review_future_inputs` | S3 |
| Climatological or masked init state (C1) | variant | campaign `review_future_inputs` | S5 |
| Forcing replaced by its climatology (reviewer 2, point 2b) | variant | campaign `review_future_inputs` | S5 |
| 3-hourly forcing, arms A and A' (A1) | variant | campaign *forecast_forcing*, on the run without `tcc` | S6 |
| IFS forcing, arm B (A3), and its baselines without the ERA5-Land skin temperature (A4) | variant | campaign *forecast_forcing* | S8 |
| Fine-tuning on IFS forcing, arms C, D and the controls E, E-long | finetune | four files, scored in campaign *forecast_forcing* | S9 |
| Distance to training sites, validity map, counts by lead (E1, F1, F2) | evaluation | none | S10 |
| Three regions left out (E2) | train | MLP on a new spatial selection | S11 |
| Rain over Africa, ASCAT, smallest input set (X2, X3, X4) | train | after resubmission | S12 |

Reviewer item G2 (loss terms and epochs in the text) is read from the saved config of the
reference runs. Item X4 names a prerequisite "P4" that nobody could identify; it stays parked.

## 5. Sessions

Each session works on its own branch off `develop` and ends with `uv run pytest`,
`ruff check .` and `ruff format --check .` clean. Each starts with a short design step for its
own scope; this document fixes only what the sessions share. A gate is a test. If a gate
fails, the session stops and reports.

**S0. Base.** `clean_develop` is merged into `develop`, with the open branches of the
colleague.

**S1. Reference runs.** Experiment files for the first five rows of the register. The
reference MLP is also rolled out on the three regions, for S11. The transformer profile
`conf/slurm/gpu_transformer.yaml` asks for four GPUs and one SLURM task per GPU. The tasks
matter: under `srun` Lightning starts one rank per task, so the earlier transformer runs, which
asked for four GPUs and one task, trained on one GPU with a batch of 128. Four ranks were
checked on 2026-11-30: 0.47 s per step on A100s, about 24 hours for 70 epochs. No restart is
built into the launcher: the GPU partition allows seven days, so the time limit of the profile
is enough. A node failure means starting a run again.
State 2026-11-30: merged into `clean_develop`; the runs are submitted.

**S2. Patched transformer.** The model package, its tests and its config as the patch prompt
specifies, a SLURM profile, five experiment files and the campaign. Measured before any
launch, on one GPU at a batch of 512: the lookback of 336 hours needs 44 GB, the lookback of
720 hours fits on no single GPU. All patched arms therefore train like the transformer, on
four GPUs with a batch of 128 each, so the six arms of the series share one layout. Validation
and test samples are the same for every lookback; only the first training start shifts.
State 2026-11-30: merged into `clean_develop`.
State 2026-12-01: the first B024 run (post-norm layers, as in the transformer) diverged at
epoch 33: training loss from 0.021 to 3.6 within about 150 steps, at a learning rate of about
2.5e-4, with gradient clipping at 1.0 and bf16. All patch trainings were cancelled. The patched
arms now use pre-norm layers with a final LayerNorm (`model.norm_first: true`, the default of
`conf/model/patchtst.yaml`); A0 and A1 stay post-norm, so the patch arms differ from A0 in the
tokenisation and in the place of the normalisation.

**S3. Overrides and variants.** Blocks 1 and 3: `deep_lst/dataset/overrides.py` with the modes
`persist_init` and `source` (the interface of a forcing source, no source yet), the `variants`
block of a campaign in `deep_lst/launch.py`, and `conf/campaign/review_future_inputs.yaml`. An
inference with another init fill is a variant; its file suffix is gone, and
`deep_lst/evaluate.py` reads a variant like a plain forecast.
Gate, passed: with no override the forecast of an existing run is bitwise the same as before.
State 2026-11-30: merged into `clean_develop`.

**S4. Sample set of the IFS arms, and compare.** A new eval set for July and August 2024
(inits 00 and 12 UTC, 144 h) with its temporal index file. Baselines are found through the
spatial selection instead of the eval name, so the new set shares those of
`eval_mtg_new_val`. The list of reference baselines becomes a setting of the eval set (reviewer
item A4 drops the ERA5-Land skin temperature). Block 4.
Gate: the reference on the new eval set equals the same inits and leads of its full-year store.
Two additions, so that scores can be grouped by the month and the hour of the init: the diurnal
pass (`deep_lst/evaluation/verif_diurnal.py`) keeps the month of the init, its sums are per
(month, solar hour, forecast day, pixel); the anomaly pass (`deep_lst/evaluation/verif_anom.py`)
keeps the init in its moment sums, as `verif_init.py` does. The new dimensions only postpone a
sum: every reader pools them first, and an ACC is formed from summed moments, never averaged
over months. Gate: summed over the new dimension, the files reproduce those of the code before.
The stage *compare* reads these files; a campaign names, for its arms, the metrics (RMSE,
bias, skill against a baseline, ACC), the windows, the lead days and a grouping by init month,
init hour or solar hour.
State 2026-12-01: built on `mw/ifs-eval-compare`, phases A and B committed (80ffcf2), Block 4
not yet; not merged. Eval set
`eval_mtg_new_val_jul_aug` (temporal index `test_jul_aug`, written by
`scripts/assets/temporal_period.py`, 124 inits x 500 sites), the lookup by selection
(`ExperimentPaths.baseline_spatial`, by name for eval names without an eval file), a stop for a
baseline of another year, `verification.baselines`. Gate passed for the v18 MLP
`v18_mlp_smoothl1_h24_full`: against its store of 2026-10-23 (old readers) same inits, leads,
pixels and missing values, LST_pred within 6.1e-5 K, LST_obs within 3.1e-5 K (tolerance
1e-4 K; bitwise is not possible against that store). Gate of the additions passed on the same
run's full year: all anomaly sums and 34 of 38 diurnal sums bitwise, the four obs-square sums
within 4.4e-15, derived scores within 5.7e-9 (an NSE). Evaluate on the full year in the new
layout gives the tables of the old one (`anomaly.csv` differs in the last float64 digit, at most
6.4e-16; its `.tex` is identical); evaluate of the v18 run on `zambia` after the lookup change
gives the present tables and bitwise the present scores.
Decided 2026-12-01: an arm is verified on the reference's samples by a mask in its verify passes
(the reference is not verified again); the dense regions keep no init month in the diurnal sums
(`verification.diurnal_months`, default by the anchor of the eval set); `anom.nc` of about 1 GB
per run on `eval_mtg_new_val` is accepted. Block 4 built: stage `compare` in
`deep_lst/launch.py`, `deep_lst/evaluation/compare.py`, the block `compare` of a campaign
(reference, metrics, windows, days, grouping by init hour, init month or solar hour), example
`conf/campaign/v18_soil_jul_aug.yaml` (the v18 MLP and its soil held at init; a gated variant is
refused, the run has no diagnostic LST). Gates on it: the reference verified as an arm with
itself as mask gives every score with difference 0 (bitwise); the reference's RMSE in compare
equals that of evaluate in all 36 (window, day) cells (bitwise). Soil held at init: RMSE +0.18 K
on day 1 to +0.45 K on day 6, coverage 1. The same set inferred on a GPU (fp16): LST_pred within
0.025 K of the CPU store (mean 0.002 K), RMSE within 7e-5 K.
Merged into `clean_develop` (313b9ab).

**S5. Climatology variants.** For the state: modes *climatology* and *mask*, from the smoothed
climatology of `deep_lst/baselines/climatology.py`, normalised with the statistics of the run.
The state also supplies the stored observations: the true init observation must still reach
the store. For the forcing: after init, every ERA5 and ERA5-Land input is replaced by its
hourly climatology. These climatologies do not exist yet and are built here, per cell, from the
years before the test year.

State 2026-12-01: built on `mw/climatology-variants`, not committed.

What was built:
- **Climatology function.** The smoothed climatology of the baseline is one function,
  `smoothed_hourly_climatology` in `deep_lst/baselines/climatology.py`. It works per cell, by
  day of year and UTC hour, as a mean over ±7 days, circular over the year end.
- **Source `climatology`** in `deep_lst/dataset/forcing_sources.py`. It is built in memory per
  dataset from the preload, from the years before the year of the first init (2016-2023 for
  2024). It denormalises as the baseline does and normalises again with the statistics of the
  run. On `eval_mtg_new_val` it takes 6 s for LST, and 44 s for the 14 ERA5 and ERA5-Land
  inputs at 17.6 MB per variable.
- **Modes `climatology` and `mask`** in `deep_lst/dataset/overrides.py`, for a state of the
  model. `climatology` sets every hour up to and including the init. `mask` leaves the
  lookback missing and sets the init from the climatology. The hours after the init stay as
  stored.
- **The true observation reaches the store.** A state mode keeps the unchanged channel as
  `<var>_observed`, which the collator packs into `y_obs` (`observed_keys` of
  `get_packing_keys`). `deep_lst/inference/forecast.py` writes `LST_obs` from it.
  `LST_init_filled` is True for every init with a forecast, as in an `init_fill: always` run.
  `init_observed` and `hours_since_obs` keep coming from the true observation.
- **Campaign** `conf/campaign/review_future_inputs.yaml` (renamed from *review_inputs*). It
  has the variants `lst_climatology`, `lst_mask` and `forcing_climatology` (2b: every ERA5 and
  ERA5-Land input after the init, `source: climatology`; FVC stays out). It also has stage
  `compare`, with the plain forecast as reference.

Gates passed on `v19_mlp_rollout_smoothl1_h24_full`, `eval_mtg_new_val`:
- **Baseline.** Recomputed with the moved function, the baseline file
  `climatology_smoothed_hourly/eval_mtg_new_val.nc` is bit for bit the stored one (all 19
  variables). The source's LST table at every 2024 hour and site equals the normalised file,
  bit for bit.
- **State modes,** in 300 samples: every slot is as specified, the targets and every other
  channel are bit for bit the stored ones, and `LST_observed` is the stored channel.
- **Forcing climatology,** in 300 samples: every hour up to the init is bit for bit the stored
  one, and every hour after it is the climatology and finite (14 variables, 1 008 000 hours).
- **Short CPU inferences** (28 inits at 00 and 12 UTC of 2024-01-01..14, 500 sites, 240 h):
  - with no override the store is bit for bit that of the code before (1d9d32b);
  - under `lst_climatology` and `lst_mask`, `LST_obs` is bit for bit the plain one at every
    lead, lead 0 included;
  - lead 0 of `LST_pred` equals the climatology baseline at the init, bit for bit;
  - `LST_init_filled` is True exactly where a forecast exists, 99.1 % of the inits against
    53.6 % observed inits;
  - under `forcing_climatology`, `LST_obs` and lead 0 are bit for bit the plain ones, and
    `LST_init_filled` is all False.
- `python -m deep_lst.launch review_future_inputs --dry-run` gives 46 jobs: 5 infer,
  25 evaluate, 16 compare.

Open (Q7): a state mode together with `init_fill` gated or always is refused, provisionally, in
`check_variant` (`deep_lst/launch.py`) and in `deep_lst/inference/run.py`. A state mode in
training is not guarded (docstring of `overrides.py`). The campaign has not been launched.

**S6. 3-hourly forcing.** The aggregation and disaggregation functions with their tests, and
mode *source* for a series on valid time. Arm A' degrades every variable that arm B takes from
IFS, the six ERA5-Land inputs included. Report: disaggregated against hourly ERA5 by hour of
day, arm A against A'. **Stop: Marieke decides whether A' is close enough to continue.**
State 2026-12-01: merged into `clean_develop` (4d9191a). Functions in
`deep_lst/preprocessing/forcing_disaggregation.py` (instantaneous variables linear between the
stamps, `strd` and `tp` in equal thirds, `ssrd` by the sun's height); source `era5_degraded` in
`deep_lst/dataset/forcing_sources.py`, built in memory per dataset (on `eval_mtg_new_val`: 22 s,
2.3 GB for the 13 variables), inits on the 3-hour grid only. Gate passed on the run without
`tcc`: in 300 samples every hour up to the init is bitwise the stored one, every other channel
unchanged. First look, full-year stores on `eval_mtg_new_val` scored by a script outside the
pipeline (July and August, inits 00 and 12 UTC, 144 h): A' minus A in RMSE +0.02 to +0.04 K by
day, below +0.01 K by night, at most +0.08 K (3.5 %) at the afternoon peak of day 6.
**Decided 2026-12-01: A' is close enough, S7 and S8 go ahead.**
The citable report is the campaign `conf/campaign/forecast_forcing.yaml` on
`eval_mtg_new_val_jul_aug`: stage *compare* (part 2, the arms) in
*results/campaigns/forecast_forcing/eval_mtg_new_val_jul_aug/*, and
`deep_lst/preprocessing/forcing_degradation_report.py` (part 1, degraded against hourly inputs
by UTC hour) in its *inputs/*. Part 1 degrades with a day of margin around the period and equals
the source's series within 4.3e-8 training standard deviations at every hour.

**S7. IFS extraction.** First the open audit points: units and accumulation per variable, the
cost of reading one init, whether the catalog client installs in the environment. Then the
reader and the extraction: one init per task, resumable, with retries. The raw store is kept as
the catalog returns it, under `product_root`. The bulk download starts after the stop of S6.
State 2026-12-02: done. The store `ifs_ens_control_2024.zarr` in `product_root` holds the
control member (member 0) of all 550 inits from 2024-04-01T00 to 2024-12-31T12, leads 0 to
144 h every 3 h, 14 variables: the 13 forcing inputs without `tcc` and `skt`. It has the
layout of the forecast stores of the WeatherGenerator group: `data[time_idx, step, lat, lon]`
with `time_idx` the init and `step` the lead in hours, on the grid of `era5_product.zarr`
(484 GB, one shard file per init). Values as the catalog returns them: °C, and radiation and
precipitation accumulated from the init. Code: `deep_lst/stores/forecast_cube.py`
(`ForecastCubeReader`), `deep_lst/stores/ifs_ens.py` (`IfsEnsControlReader`), the writer split
into `create_product_store` and `write_indices` (old stores byte-identical),
`deep_lst/preprocessing/ifs_ens/extraction.py` and `scripts/preprocessing/preprocess_ifs_ens.py`
(steps `setup`, `inits`, `indices`, `check`). Gates passed: the layout equals
`era5_product.zarr` with the step dimension added; 550 of 550 inits written, none with an empty
field; in 4 inits 33,600 random values (200 cells, 14 variables, 3 leads each), read with
the reader, equal a direct read of the catalog in float32. Extraction: 6 h 20 min with up to 12 Slurm tasks, about 16 fields per
second together, no failed read; the speed of every init is logged in
`scripts/out/ifs_ens_speed_<job>_<task>.csv`. Details, units and the speed table in
`README_ifs_ens_control_2024.md` next to the store.

**S8. IFS forcing, arm B.** De-accumulation, units, the forecast source by init and lead; the
tables of covariate shift and of the jump at init; the run and its report by lead day and by
init hour. The land state comes from IFS: its 0.25 degree cells replace the 0.1 degree cells of
ERA5-Land, so the product shift of these six inputs includes a change of resolution.
State 2026-12-02, arm B built (branch `mw/ifs-forcing`, not merged). Decided: an ERA5-Land
cell takes the nearest IFS cell; the hours +1 and +2 are interpolated from IFS lead 0, the
forecast's own initial state; negative 3-hour differences of the run totals (GRIB rounding:
1 % of the `ssrd` steps, at most 4096 J m-2; 0.4 % of `tp`, at most 0.008 mm) are set to 0.
Conversion in `deep_lst/preprocessing/ifs_ens/forcing.py` (°C to K, mm to m, run totals to
3-hour totals, then the S6 disaggregation); source `ifs_control` in
`deep_lst/dataset/forcing_sources.py`, built per dataset for the inits of the split only, every
one of which must be in the store; variant `ifs_control` in `conf/campaign/forecast_forcing.yaml`.
Gate passed on `eval_mtg_new_val_jul_aug` and the run without `tcc`: 124 inits at 590 IFS cells
built in 22 s (0.46 GB); every ERA5 cell is its IFS cell, every ERA5-Land cell lies within
0.1° of its cell's centre; in 300 random (cell, init) per modality the source equals an
independent read of the store at the leads (instantaneous bitwise, 3-hour sums of accumulated
variables to 1e-4); in 300 samples the lookback and the init are bitwise as stored and every
other channel is unchanged. The tables of covariate shift and of the jump at the init:
`deep_lst/preprocessing/forcing_degradation_report.py --variant ifs_control` (the same command
as for arm A'; it finds the source in the variant) writes `inputs/ifs_control.csv` (forecast
minus stored by variable, lead day and UTC hour) and `inputs/ifs_control_init_jump.csv` (IFS
lead 0 minus the stored init; the step to hour +1 in arm A and in arm B), from the forecast as
the source builds it. Reviewer item A3 is arm B itself, the IFS forecast without fine-tuning;
A4 its baselines without the ERA5-Land skin temperature (the eval set's baseline list). No IFS
skin temperature baseline is built.

**S9. Fine-tuning.** A launcher stage for `deep_lst/finetune.py`: an experiment file that names
its source run, a mandatory tag, a seed. Temporal index files for the fine-tuning and the
early-stopping period. Before any code: a proposal how "short leads" and "all leads" map onto
the sampler, since the training horizon is 24 h.
State 2026-12-02, built (branch `mw/finetune-ifs`, not merged). The arms, from Marieke's plan of
the forecast integration (experiment 3), all fine-tuned from the run without `tcc` and scored
like arm B, with IFS forcing, on the samples of arm A:

| Arm | Run | Fine-tuned on | Tests |
|---|---|---|---|
| C | `v19_mlp_rollout_smoothl1_h24_full_notcc_ft_ifs_control` | IFS, leads 1 to 24 h | the product shift |
| D | `v19_mlp_rollout_smoothl1_h144_full_notcc_ft_ifs_control` | IFS, every lead to 144 h | the forecast error as well |
| E | `v19_mlp_rollout_smoothl1_h24_full_notcc_ft_era5_degraded` | degraded ERA5, 24 h | recency control of C |
| E-long | `v19_mlp_rollout_smoothl1_h144_full_notcc_ft_era5_degraded` | degraded ERA5, 144 h | recency control of D |

Decided: "short leads" is the training horizon of 24 h; "all leads" is a horizon of 144 h, one
rollout over the whole forecast as in inference (`conf/horizon/h144.yaml`), so D changes the
training horizon as well; E-long, degraded ERA5 at 144 h, separates that from the forcing. The
run name carries the horizon and, in the tag, the source (`notcc_ft_<source>`). Fine-tuning on
`mtg_new_ft`: the 3000 training sites without the 36 whose ERA5 (4) or ERA5-Land (35) inputs
are missing at every hour, water and coast cells that a forcing source cannot serve; the same
sites for every arm, statistics kept from `mtg_new`
(`scripts/assets/selection_without_missing_inputs.py`, the sites left out in
`indices_mtg_new_ft_meta.json`). Inits 00 and 12 UTC, 2024-05-01 to 2024-06-12
(`time_indices_finetune_may_jun`); validation, which chooses the best checkpoint, on the same
sites, 2024-06-19 to 2024-06-24 (`time_indices_finetune_val_jun`; the gap keeps the 144-hour
rollouts of the two sets apart). The same for every arm: seed 42, batch 512, learning rate 5e-5
without warmup, at most 20 x 250 steps, best checkpoint by the validation loss. Launcher:
stage `finetune` for an experiment file with `from_run`, composed against
`conf/finetune.yaml`; it refuses a run named as its source, and a training stage that does not
fit the run. `deep_lst/finetune.py`: seeds, loads the weights strictly, drops the launch block,
has no test step (scoring is the campaign's). The four runs are in the campaign
*forecast_forcing*; each experiment file launches only its fine-tuning.

**S10. Reviewer evaluation items.** The count of samples by lead (a fixed pixel set only if the
counts change with lead), observation validity beside the forecast-limit map in
`deep_lst/evaluation/plots.py`, skill against the distance to the nearest training site. All
three read existing results and can be built on a v18 run.

**S11. Generalisation.** A training selection without Zambia, Yangambi and Sahel, statistics
kept from the full selection, one MLP run, scored on the three regions against the reference.
The wish is a buffer of 250 km. It does not fit inside two of the regions: Yangambi and Sahel
are 478 km from north to south, Zambia 622 km (measured 2026-11-30 on the 3000 training sites).

| Buffer | Training sites removed | Scored |
|---|---|---|
| 250 km outside each region | 341 of 3000 | the whole region; every pixel is at least 250 km from a training site |
| none outside, 100 km inside | 96 of 3000 | a core of each region (278 km north to south in the two small ones) |

**S12. After resubmission.** Rain over Africa and ASCAT as inputs (the readers exist in
`deep_lst/stores/`), the smallest input set, and the comparison of the patch arms.

Order: S0 and S1 first, so the reference runs train while the rest is built. Then S3, S4, S6,
the longest chain of required items. S10 and S5 are small and independent. S7 and S8 follow the
stop of S6. S2 fits wherever a session is free. Then S11, S9, S12.

## 6. Not done, on purpose

- **Uncertainty of arm differences.** No bootstrap is run. The per-init sums of a comparison
  keep what a block bootstrap over inits needs, on the samples the arms share: `verif/by_init.nc`
  and `verif/anom.nc` of the reference in its results folder, and those of every other arm in
  *results/campaigns/\<campaign\>/\<eval\>/arms/\<arm\>/verif/*. It can be added without a new
  inference or verification.
- **The report-config refactor of `deep_lst/evaluate.py`** and the merge of the hydrostates
  branch are separate work.

## 7. Open decisions

1. Buffer of the generalisation run: 250 km outside the regions, or a smaller one inside (S11).
2. Whether the diagnostic model without LST history is trained as well. The decided diagnostic
   model keeps the LST history; reviewer 2 describes a model without past LST.
