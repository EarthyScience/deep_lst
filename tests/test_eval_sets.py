"""Eval sets (conf/eval/) and what the verification takes from them.

Covered:
  - the July-August set composes with its own inits, horizon and selection
  - baselines, classes and init states are found through the selection of the eval set, by
    the name only for eval names without an eval file
  - the reference forecasts of an eval set (verification.baselines) and their checks
  - a baseline file of another year is refused, not scored as NaN
  - the figures draw the baselines a verification holds
  - scripts/assets/temporal_period.py: the hours of a period inside a split
"""

import importlib.util
from types import SimpleNamespace

import matplotlib
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from hydra import compose, initialize_config_dir

from deep_lst import launch
from deep_lst.baselines.persistence import PersistenceExtractor
from deep_lst.evaluation import common
from deep_lst.evaluation.cubes import baseline_cube, series_at_pixel
from deep_lst.evaluation.plots import _draw_error, _draw_skill, baseline_kinds
from deep_lst.evaluation.stats import per_init_counts
from deep_lst.utils.io import CONF_DIR, ExperimentPaths

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

JUL_AUG = "eval_mtg_new_val_jul_aug"


def test_jul_aug_set_composes_its_inits_horizon_and_selection():
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base="1.3"):
        cfg = compose(config_name="infer", overrides=[f"eval={JUL_AUG}", "experiment=any"])
    assert cfg.eval_name == JUL_AUG
    assert cfg.inference_horizon == 144
    assert list(cfg.splits.test.init_hours) == [0, 12]
    assert cfg.splits.test.spatial == "eval_mtg_new_val"
    assert cfg.splits.test.temporal == "test_jul_aug"
    verification = launch.read_verification(JUL_AUG)
    assert verification["windows"][:3] == ["all", "day", "night"]
    assert "kg_arid" in verification["windows"]


@pytest.mark.parametrize(
    "eval_name, spatial",
    [
        (JUL_AUG, "eval_mtg_new_val"),  # shares the baselines of its selection
        ("eval_mtg_new_val", "eval_mtg_new_val"),
        ("train_mtg_new", "mtg_new"),
        ("sahel_niger", "eval_sahel_niger"),
        ("sahel_niger_s7", "eval_sahel_niger"),  # an init-stride rerun of the same set
        ("zambia", "eval_zambia_drought"),  # by its selection, no longer by its name
        ("train_mtg_hydrostates", "mtg_hydrostates"),  # no eval file: by the name
        ("eval_mtg_hydrostates_val", "eval_mtg_hydrostates_val"),
        ("bouamir_s3", "eval_bouamir"),
    ],
)
def test_baselines_are_found_through_the_selection(eval_name, spatial):
    assert ExperimentPaths.baseline_spatial(eval_name) == spatial


@pytest.mark.parametrize(
    "eval_name, baselines",
    [
        (JUL_AUG, ["clim_smooth", "persistence"]),
        ("eval_mtg_new_val", ["clim_smooth", "persistence", "era5land"]),
        ("eval_mtg_hydrostates_val", ["clim_smooth", "persistence", "era5land"]),  # no eval file
    ],
)
def test_reference_baselines_of_an_eval_set(eval_name, baselines):
    assert common.reference_baselines(eval_name) == baselines


@pytest.mark.parametrize(
    "named, message",
    [
        (["clim_smooth", "persistence", "ifs"], "unknown baselines"),
        (["clim_smooth", "era5land"], "must include"),
    ],
)
def test_reference_baselines_are_checked(monkeypatch, named, message):
    monkeypatch.setattr(common, "eval_set_config", lambda name: {"verification": {"baselines": named}})
    with pytest.raises(ValueError, match=message):
        common.reference_baselines("any")


def test_baseline_files_follow_the_named_baselines(tmp_path):
    paths = ExperimentPaths(assets_root=tmp_path)
    files = common.baseline_files(paths, "eval_mtg_new_val", ["clim_smooth", "persistence"])
    assert list(files) == ["clim_smooth", "persistence"]
    assert files["persistence"] == tmp_path / "baselines" / "persistence" / "eval_mtg_new_val.nc"


def forecast_cube(start):
    inits = pd.date_range(start, periods=2, freq="12h")
    leads = np.arange(1, 4)
    values = np.full((2, 3, 2), 300.0, dtype=np.float32)
    coords = {"init": inits, "lead": leads, "lat": ("pixel", [1.0, 2.0])}
    return xr.Dataset({"LST": (("init", "lead", "pixel"), values)}, coords=coords)


def write_baseline(path, start, hours=72):
    times = pd.date_range(start, periods=hours, freq="h")
    values = np.arange(hours * 2, dtype=np.float32).reshape(hours, 2)
    series = xr.Dataset(
        {"LST": (("valid_time", "pixel"), values)}, coords={"valid_time": times, "lat": ("pixel", [1.0, 2.0])}
    )
    series.to_netcdf(path)
    return values


def test_baseline_of_the_forecast_year_is_gathered(tmp_path):
    values = write_baseline(tmp_path / "baseline.nc", "2024-07-01")
    cube = baseline_cube(tmp_path / "baseline.nc", forecast_cube("2024-07-01"))
    assert np.array_equal(cube[0, 0], values[1])  # init 00 UTC, lead 1
    assert np.array_equal(cube[1, 2], values[15])  # init 12 UTC, lead 3


def test_baseline_of_another_year_is_refused(tmp_path):
    write_baseline(tmp_path / "baseline.nc", "2024-07-01")
    with pytest.raises(ValueError, match="another year"):
        baseline_cube(tmp_path / "baseline.nc", forecast_cube("2023-07-01"))


def test_persistence_uses_the_previous_day_at_each_valid_hour():
    extractor = PersistenceExtractor("LST", 2024, force_sparse=True)
    extractor.spatial_idx = np.array([0])
    extractor.pixel_lonlat = np.array([[8.5, 4.5]])
    extractor._resolve_spatial_layout()
    extractor.timestamps = pd.date_range("2023-12-31", periods=96, freq="h")
    extractor.var = np.arange(96, dtype=np.float32)[None, :]
    extractor.var[0, 24] = np.nan  # Cloudy at init, so lead 24 falls back to the day before init.
    extractor._compute()

    valid = np.datetime64("2024-01-01T00") + np.array([24, 25, 48], dtype="timedelta64[h]")
    np.testing.assert_array_equal(series_at_pixel(extractor.result, valid, 0), [0, 25, 48])


def test_baseline_scores_only_use_pixels_with_forecast_observation_and_baseline(tmp_path):
    paths = ExperimentPaths(assets_root=tmp_path)
    path = paths.modality_baseline_path("era5_land", "tiny")
    path.parent.mkdir(parents=True)
    args = SimpleNamespace(paths=paths, spatial="tiny", windows=["all"], baselines=["era5land"])
    model = forecast_cube("2024-07-01")
    model["lead"].attrs["units"] = "hours"
    model.LST.values[0, 0, 1] = np.nan
    times = pd.date_range("2024-07-01", periods=16, freq="h")
    obs = xr.Dataset({"LST": (("time", "pixel"), np.zeros((16, 2)))}, coords={"time": times})
    baseline = obs.rename(time="valid_time").copy(deep=True)
    obs.LST.values[15] = np.nan  # No observations for the final lead of the last init.
    baseline.LST.values[1] = [2, 10]
    baseline.LST.values[13] = [np.nan, 3]
    baseline.to_netcdf(path)

    _, baselines = common.build_ensembles(args, model, obs)
    mse = baselines.verify(dim=["pixel"], **common.VERIFY_KWARGS).LST.squeeze()
    counts = per_init_counts(model, obs, args.windows).squeeze()
    np.testing.assert_array_equal(counts.transpose("init", "lead"), [[1, 2, 2], [2, 2, 0]])
    np.testing.assert_allclose(mse.transpose("init", "lead"), [[4, 0, 0], [9, 0, np.nan]])


def scores_with(kinds):
    lead = np.arange(1, 4)
    values = np.ones((len(kinds), lead.size))
    field = xr.DataArray(values, dims=("baseline", "lead"), coords={"baseline": kinds, "lead": lead})
    spread = field.expand_dims(quantile=[0.025, 0.5, 0.975])
    return field, spread


def test_figures_draw_the_verified_baselines_only():
    field, spread = scores_with(["clim_smooth", "persistence"])
    assert baseline_kinds(field) == ["clim_smooth", "persistence"]
    fig, (ax_error, ax_skill) = plt.subplots(1, 2)
    rmse_model = xr.DataArray(np.ones(3), dims="lead", coords={"lead": field["lead"]})
    _draw_error(ax_error, field["lead"], rmse_model, field, "Lead", spread.sel(baseline="clim_smooth"), spread)
    _draw_skill(ax_skill, field["lead"], field, "Lead", spread)
    labels = [line.get_label() for line in ax_error.get_lines()]
    plt.close(fig)
    assert "Era5Land" not in labels
    assert "Persistence" in labels


def load_script(name):
    path = CONF_DIR.parent / "scripts" / "assets" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_period_takes_the_hours_of_the_parent_split():
    temporal_period = load_script("temporal_period")
    parent = np.arange(70128, 70128 + 8760)  # the test year 2024 as time_indices_test.npz holds it
    hours = temporal_period.period_indices(parent, "2024-07-01", "2024-09-01")
    assert len(hours) == 62 * 24
    assert hours[0] == 70128 + 182 * 24  # 1 July is day 183 of the leap year
    assert hours[-1] == 70128 + 244 * 24 - 1
    with_gap = np.setdiff1d(parent, hours[:24])  # a bad day in the parent stays out
    assert len(temporal_period.period_indices(with_gap, "2024-07-01", "2024-09-01")) == 61 * 24


@pytest.mark.parametrize(
    "eval_name, by_month",
    [
        (JUL_AUG, True),
        ("eval_mtg_new_val", True),
        ("train_mtg_new", True),
        ("zambia", False),  # dense regions, anchor seviri
        ("sahel_niger_s7", False),
        ("west_africa", False),
        ("eval_mtg_hydrostates_val", True),  # no eval file
    ],
)
def test_diurnal_sums_keep_the_month_on_site_selections_only(eval_name, by_month):
    assert common.diurnal_by_month(eval_name) is by_month


def test_eval_set_can_set_the_month_itself(monkeypatch):
    setting = {"splits": {"test": {"anchor": "seviri"}}, "verification": {"diurnal_months": True}}
    monkeypatch.setattr(common, "eval_set_config", lambda name: setting)
    assert common.diurnal_by_month("any") is True


def test_solar_hour_figures_draw_two_baselines(tmp_path):
    from deep_lst.evaluation.derive import solar_hour_month_scores, solar_hour_scores
    from deep_lst.evaluation.plots import plot_error_skill_by_solar_hour, plot_solar_hour_months

    inits = pd.date_range("2024-07-01", "2024-08-31T18", freq="6h")
    leads = np.arange(1, 25)
    shape = (inits.size, leads.size)
    by_init = xr.Dataset(
        {
            "mse_model": (("init", "lead"), np.full(shape, 2.0)),
            "mse_baseline": (("baseline", "init", "lead"), np.full((2,) + shape, 4.0)),
            "n": (("init", "lead"), np.ones(shape)),
        },
        coords={"init": inits, "lead": leads, "baseline": ["clim_smooth", "persistence"]},
    )
    plot_error_skill_by_solar_hour(solar_hour_scores(by_init, 1.0), tmp_path)
    plot_solar_hour_months(solar_hour_month_scores(by_init, 1.0), tmp_path / "months")
    drawn = sorted(path.name for path in tmp_path.rglob("*.pdf"))
    assert drawn == [
        "error_skill_by_solar_hour.pdf",
        "rmse_by_solar_hour.pdf",
        "skill_by_solar_hour_clim_smooth.pdf",
        "skill_by_solar_hour_persistence.pdf",
    ]
