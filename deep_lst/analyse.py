"""Run one step of an analysis of a trained run.

An analysis (deep_lst/analyses/<name>) acts on a run that exists: it rolls the run out with
its own inference settings where it needs to, and writes its stores, products and figures to

    experiments/<experiment>/<version>/results/analyses/<name>/<eval_name>/

Its settings are the option conf/analyses/<name>.yaml on top of conf/infer.yaml; the steps of
every analysis are listed in its package (STEPS). The resolved config of the last step that ran
is saved there as config.yml.

    python deep_lst/analyse.py analyses=drought experiment=<run> step=index

On SLURM the steps are the stage `analyse` of deep_lst/launch.py.
"""

import importlib

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from deep_lst.utils import ExperimentPaths


@hydra.main(config_path="../conf", config_name="analyse", version_base="1.3")
def main(cfg: DictConfig) -> None:
    analysis = HydraConfig.get().runtime.choices["analyses"]
    package = importlib.import_module(f"deep_lst.analyses.{analysis}")
    if cfg.step not in package.STEPS:
        raise ValueError(f"the analysis {analysis} has no step {cfg.step!r}; its steps are {list(package.STEPS)}")

    paths = ExperimentPaths.from_config(cfg.get("paths"))
    folder = paths.analysis_dir(cfg.experiment, cfg.version, analysis, cfg.eval_name)
    folder.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, folder / "config.yml", resolve=True)
    print(f"Analysis   : {analysis} / {cfg.step}")
    print(f"Experiment : {cfg.experiment} / {cfg.version} on {cfg.eval_name}")
    print(f"Folder     : {folder}")

    run_module = importlib.import_module(f"deep_lst.analyses.{analysis}.run")
    step_function = getattr(run_module, cfg.step)
    step_function(cfg)


if __name__ == "__main__":
    main()
