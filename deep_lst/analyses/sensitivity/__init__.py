"""Input sensitivity of a trained model: inference with one stored input perturbed at a time
(perturb, forecast) and the resulting RMSE change per pixel and forecast day (scores).

    python deep_lst/analyse.py analyses=sensitivity experiment=<run> step=forecast
    python deep_lst/analyse.py analyses=sensitivity experiment=<run> step=figures

Settings: the section `sensitivity` of conf/analyses/sensitivity.yaml. Figures and tables over
several runs (seeds): figures.py and summarise_runs.py, run by hand.
"""

# The jobs of the analysis in the order they run: step -> SLURM profile (conf/slurm/).
STEPS = {"forecast": "cpu_infer", "figures": "analyse"}


def step_outputs(folder, settings, eval_name):
    """What every step leaves in the folder of the analysis: {step: [paths]}."""
    summaries = []
    relevance = []
    for block in settings["blocks"]:
        summaries.append(folder / f"{settings['method']}_{block}" / "summary.csv")
        relevance.append(folder / f"relevance_{block}_{eval_name}.pdf")
    return {"forecast": summaries, "figures": relevance}
