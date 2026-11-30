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
  product stores with the v18 settings, one GPU each. The transformer keeps a batch of 512 on
  its one GPU. The model of the submitted manuscript is replaced. No switch for the
  hour-of-day encoding of older checkpoints is built.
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
| Comparison of arms | stage *compare* of a campaign | *results/campaigns/\<campaign\>/\<eval\>/* |

A variant folder has the layout of an eval folder: forecast store, `verif`, `scores`, `tables`,
`plots`. The standard verification runs on it unchanged.

Example, soil state held at its init value (reviewer item B2). One file:

```yaml
# conf/campaign/review_inputs.yaml (planned)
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

**Block 4: stage *compare*.** `deep_lst/evaluation/tables_ablation.py` is reworked into it:
the arms of a campaign in one table and one figure, by lead day, day and night, climate regime
and init hour. Every arm is scored on the samples of the reference arm.

## 4. Experiment register

| Experiment | Kind | Run or campaign | Session |
|---|---|---|---|
| Reference MLP | train | *v19_mlp_rollout_smoothl1_h24_full* | S1 |
| Reference transformer, patch arm A0 | train | *v19_transformer_rollout_smoothl1_h24_full* | S1 |
| ERA5 control without `tcc` | train | *v19_mlp_rollout_smoothl1_h24_full_notcc* | S1 |
| No ERA5-Land inputs (B1) | train | MLP with `conf/data/noera5land.yaml` | S1 |
| Diagnostic model (C2) | train | MLP with `conf/data/full_lstdiag.yaml`, `conf/objective/diagnostic.yaml` | S1 |
| Input importance (X1) | analysis | `deep_lst/analyses/sensitivity` on the reference MLP | S1 |
| Patch arms A1, B024, B168, B336, B720 (C3) | train | five files, campaign *patch_lookback* | S2 |
| Soil (B2) and FVC (D1) held at init | variant | campaign *review_inputs* | S3 |
| Climatological or masked init state (C1) | variant | campaign *review_inputs* | S5 |
| 3-hourly forcing, arms A and A' (A1) | variant | campaign *forecast_forcing*, on the run without `tcc` | S6 |
| IFS forcing, arm B, and its baselines (A3, A4) | variant | campaign *forecast_forcing* | S8 |
| Fine-tuning on IFS, arms C, D, E | finetune | three files | S9 |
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
reference MLP is also rolled out on the three regions, for S11. The transformer trains on one
GPU with a batch of 512. Earlier transformer runs used four GPUs with a batch of 128 each and
took 26 to 50 hours; `conf/slurm/gpu_transformer.yaml` allows 28 hours. The run on one GPU is
expected to exceed that several times, so the launcher gets a restart that continues in
`version_0` (today it skips a run whose folder exists). A smoke run measures the step time
first and gives the number of restarts.

**S2. Patched transformer.** The model package, its tests and its config as the patch prompt
specifies, a SLURM profile, five experiment files and the campaign. The smoke table per arm
(step time, memory, sample counts) comes before any launch. Needs S1 only.

**S3. Overrides and variants.** Blocks 1 and 3 with mode *persist_init*. The suffix of an
inference with another init fill is replaced by a variant; this also lets `deep_lst/evaluate.py`
read such an inference, which it cannot today.
Gate: with no override, the forecast store of an existing run is reproduced exactly.

**S4. Sample set of the IFS arms, and compare.** A new eval set for July and August 2024
(inits 00 and 12 UTC, 144 h) with its temporal index file. Baselines are found through the
spatial selection instead of the eval name, so the new set shares those of
`eval_mtg_new_val`. The list of reference baselines becomes a setting of the eval set (reviewer
item A4 drops the ERA5-Land skin temperature). Block 4.
Gate: the reference on the new eval set equals the same inits and leads of its full-year store.

**S5. Init-state variants.** Modes *climatology* and *mask*, from the smoothed climatology of
`deep_lst/baselines/climatology.py`, normalised with the statistics of the run. The state also
supplies the stored observations: the true init observation must still reach the store.

**S6. 3-hourly forcing.** The aggregation and disaggregation functions with their tests, and
mode *source* for a series on valid time. Arm A' degrades every variable that arm B takes from
IFS, the six ERA5-Land inputs included. Report: disaggregated against hourly ERA5 by hour of
day, arm A against A'. **Stop: Marieke decides whether A' is close enough to continue.**

**S7. IFS extraction.** First the open audit points: units and accumulation per variable, the
cost of reading one init, whether the catalog client installs in the environment. Then the
reader and the extraction: one init per task, resumable, with retries. The raw store is kept as
the catalog returns it, under `product_root`. The bulk download starts after the stop of S6.

**S8. IFS forcing, arm B.** De-accumulation, units, the forecast source by init and lead; the
tables of covariate shift and of the jump at init; the run and its report by lead day and by
init hour. The land state comes from IFS: its 0.25 degree cells replace the 0.1 degree cells of
ERA5-Land, so the product shift of these six inputs includes a change of resolution.

**S9. Fine-tuning.** A launcher stage for `deep_lst/finetune.py`: an experiment file that names
its source run, a mandatory tag, a seed. Temporal index files for the fine-tuning and the
early-stopping period. Before any code: a proposal how "short leads" and "all leads" map onto
the sampler, since the training horizon is 24 h.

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

- **Uncertainty of arm differences.** No bootstrap is run. The per-init scores of every arm
  (`verif/by_init.nc` in its results folder) keep what a block bootstrap over inits needs, so it
  can be added later without a new inference or verification.
- **The report-config refactor of `deep_lst/evaluate.py`** and the merge of the hydrostates
  branch are separate work.

## 7. Open decisions

1. Buffer of the generalisation run: 250 km outside the regions, or a smaller one inside (S11).
