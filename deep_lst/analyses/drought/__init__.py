"""Drought study of a trained run on one dense region: the standardized daytime LST anomaly of
the observations and of the forecasts over the months of the study (sti, series), from the
run's standard forecast store on the region and from one long rollout per seasonal init.

    python deep_lst/analyse.py analyses=drought experiment=<run> step=forecast
    python deep_lst/analyse.py analyses=drought experiment=<run> step=index
    python deep_lst/analyse.py analyses=drought experiment=<run> step=figures

Settings: the section `drought` of conf/analyses/drought.yaml. The steps are described in run.py.
"""

SEASONAL_STORE = "forecast_seasonal.zarr"
INDEX_FILE = "index.nc"
# The figure the step `figures` writes last.
LAST_FIGURE = "fc_daily_lst_anomalies_seasonal.pdf"

# The jobs of the analysis in the order they run: step -> SLURM profile (conf/slurm/).
STEPS = {"forecast": "gpu_infer", "index": "analyse", "figures": "analyse"}


def step_outputs(folder, settings, eval_name):
    """What every step leaves in the folder of the analysis: {step: [paths]}."""
    return {
        "forecast": [folder / SEASONAL_STORE],
        "index": [folder / INDEX_FILE],
        "figures": [folder / "plots" / LAST_FIGURE],
    }
