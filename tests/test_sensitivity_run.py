from pathlib import Path
from unittest.mock import Mock, call

import pytest
from hydra import compose, initialize_config_dir

from deep_lst.analyses.sensitivity import run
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
        assert collect.call_args_list == [
            call(paths, "demo", cfg.version, cfg.eval_name, analysis_dir / f"permute_days_{block}") for block in blocks
        ]
    else:
        collect.assert_not_called()
