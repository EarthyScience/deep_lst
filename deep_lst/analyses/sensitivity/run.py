"""The steps of the sensitivity analysis (deep_lst/analyse.py analyses=sensitivity step=<step>).

forecast  Data: the run's saved config.yml and best checkpoint; the eval dataset built from the
          same preload cache the inference uses (every stored input of the eval sites,
          normalised), with the windows, collator and rollout of the inference
          (forecast.PerturbedInference). Per block of `sensitivity.blocks`, the days of one
          input at a time are shuffled per cell in the preloaded columns (perturb.permute_days),
          within calendar months (month: day-to-day anomalies only) or across the whole record
          (all: seasonal cycle too); every other input stays as it is. One forecast store per
          input, <method>_<block>/<modality>.<variable>.zarr. Completed stores are kept.
          Check interrupted writes before retrying. Then scores.collect compares every store with the
          run's own forecast.zarr: scores.nc (per pixel) and summary.csv (pooled per solar
          window and forecast day). About 2 h per block on 64 cores for 15 inputs at 00 UTC
          inits (measured 2026-10-22).
figures   The relevance figures of every block from its summary.csv (figures.draw_figures).

The eval dataset follows conf/infer.yaml: splits.test.temporal=test_stride7 keeps every 7th
day of the test year, sensitivity.variables='[era5_land.swvl1]' perturbs a subset.
"""

from deep_lst.inference.run_config import load_run_config
from deep_lst.utils import ExperimentPaths

from .figures import draw_figures
from .forecast import PerturbedInference, sensitivity_dir, stored_inputs
from .scores import collect, perturbed_stores


def forecast(cfg):
    paths = ExperimentPaths.from_config(cfg.get("paths"))
    settings = cfg.sensitivity
    if settings.get("score_only", False):
        blocks = []
        for block in settings.blocks:  # Check all blocks before replacing any scores.
            out_dir = sensitivity_dir(paths, cfg.experiment, cfg.version, cfg.eval_name, settings.method, block)
            blocks.append((out_dir, perturbed_stores(out_dir, settings.variables)))
        for out_dir, stores in blocks:
            collect(paths, cfg.experiment, cfg.version, cfg.eval_name, out_dir, stores=stores)
        return

    config = load_run_config(cfg, paths)
    inference = PerturbedInference(cfg, config, paths=paths)
    if settings.variables is None:
        variables = stored_inputs(config, inference.shared["var_names"])
    else:
        variables = [tuple(name.split(".", 1)) for name in settings.variables]
    print(f"Variables  : {', '.join(f'{m}.{v}' for m, v in variables)}")
    for block in settings.blocks:
        out_dir = sensitivity_dir(paths, cfg.experiment, cfg.version, cfg.eval_name, settings.method, block)
        inference.run(out_dir, variables, settings.method, block, settings.seed)
        if settings.score:
            collect(paths, cfg.experiment, cfg.version, cfg.eval_name, out_dir)


def figures(cfg):
    paths = ExperimentPaths.from_config(cfg.get("paths"))
    draw_figures(paths, [cfg.experiment], cfg.eval_name, cfg.version, list(cfg.sensitivity.blocks))
