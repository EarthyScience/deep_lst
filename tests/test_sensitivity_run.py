from pathlib import Path
from unittest.mock import Mock, call

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from deep_lst.analyses.sensitivity import run
from deep_lst.analyses.sensitivity.scores import collect, perturbed_stores
from deep_lst.utils.io import CONF_DIR, ExperimentPaths


@pytest.mark.parametrize(
    "overrides, infer, score",
    [
        (["sensitivity.score_only=true", "sensitivity.score=false"], False, True),
        ([], True, True),
        (["sensitivity.score=false"], True, False),
    ],
)
def test_sensitivity_forecast_dispatch(monkeypatch, overrides, infer, score):
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base="1.3"):
        cfg = compose(
            config_name="analyse",
            overrides=[
                "analyses=sensitivity",
                "experiment=demo",
                "step=forecast",
                "sensitivity.variables=[seviri.LST]",
                *overrides,
            ],
        )
    paths = ExperimentPaths.from_config(cfg.paths)
    analysis_dir = Path("experiments/demo") / cfg.version / "results" / "analyses" / "sensitivity" / cfg.eval_name
    blocks = ("month", "all")
    saved_config = object()
    load_config = Mock(return_value=saved_config)
    inference = Mock()
    collect = Mock()
    monkeypatch.setattr(run, "load_run_config", load_config)
    monkeypatch.setattr(run, "PerturbedInference", inference)
    monkeypatch.setattr(run, "collect", collect)
    stores = Mock(return_value=[Path("seviri.LST.zarr")])
    monkeypatch.setattr(run, "perturbed_stores", stores)

    run.forecast(cfg)

    if infer:
        load_config.assert_called_once_with(cfg, paths)
        inference.assert_called_once_with(cfg, saved_config, paths=paths)
        assert inference.return_value.run.call_args_list == [
            call(analysis_dir / f"permute_days_{block}", [("seviri", "LST")], "permute_days", block, 0)
            for block in blocks
        ]
    else:
        load_config.assert_not_called()
        inference.assert_not_called()
    if score:
        kwargs = {} if infer else {"stores": stores.return_value}
        assert collect.call_args_list == [
            call(paths, "demo", cfg.version, cfg.eval_name, analysis_dir / f"permute_days_{block}", **kwargs)
            for block in blocks
        ]
    else:
        collect.assert_not_called()


def test_score_only_checks_all_blocks_before_replacing_scores(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = OmegaConf.create(
        {
            "experiment": "demo",
            "version": "version_0",
            "eval_name": "demo_eval",
            "sensitivity": {
                "score_only": True,
                "blocks": ["month", "all"],
                "method": "permute_days",
                "variables": ["seviri.LST"],
            },
        }
    )
    paths = ExperimentPaths.from_config(None)
    base = paths.analysis_dir(cfg.experiment, cfg.version, "sensitivity", cfg.eval_name)
    month = base / "permute_days_month"
    for name in ("seviri.LST", "era5_land.swvl1"):
        store = month / f"{name}.zarr"
        store.mkdir(parents=True)
        (store / "zarr.json").touch()
        (store / "_SUCCESS").touch()
    assert len(perturbed_stores(month, cfg.sensitivity.variables)) == 2
    score = Mock()
    monkeypatch.setattr(run, "collect", score)
    with pytest.raises(FileNotFoundError, match="seviri.LST.*permute_days_all"):
        run.forecast(cfg)
    score.assert_not_called()

    (store / "_SUCCESS").unlink()
    with pytest.raises(RuntimeError, match="Cannot confirm completion"):
        run.forecast(cfg)
    score.assert_not_called()


def test_missing_reference_empty_block_and_interrupted_swap(tmp_path):
    paths = ExperimentPaths(experiment_root=tmp_path)
    with pytest.raises(FileNotFoundError, match="forecast.zarr"):
        collect(paths, "demo", "version_0", "test", tmp_path)
    with pytest.raises(FileNotFoundError, match="No perturbed forecasts"):
        perturbed_stores(tmp_path)
    (tmp_path / "seviri.LST.zarr.incomplete").touch()
    with pytest.raises(RuntimeError, match="interrupted"):
        perturbed_stores(tmp_path)
