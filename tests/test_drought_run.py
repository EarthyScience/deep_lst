"""The steps index and figures of the drought study on synthetic stores.

A region of 3 x 4 pixels with a climatology, observations 2 K above it, forecasts 1 K above
the observations and seasonal rollouts 4 K above the climatology. With a reference spread of
2 K for the daily area mean and of 4 K for the dekad mean of a pixel, every number of index.nc
is known.
"""

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from omegaconf import OmegaConf

from deep_lst.analyses.drought import INDEX_FILE, SEASONAL_STORE, run, series, step_outputs
from deep_lst.evaluation.masks import MIN_WINDOW_HOURS
from deep_lst.utils.io import CONF_DIR, ExperimentPaths

RUN = "some_run"
EVAL = "zambia"
OBSERVED_ANOMALY = 2.0
FORECAST_ERROR = 1.0
SEASONAL_ANOMALY = 4.0
SIGMA_AREA = 2.0
SIGMA_DEKAD = 4.0


def pixel_coords():
    lat, lon = np.meshgrid([-15.0, -15.5, -16.0], [25.0, 25.5, 26.0, 26.5], indexing="ij")
    return {"lat": ("pixel", lat.ravel()), "lon": ("pixel", lon.ravel())}


def climatology_values(times, n_pixels):
    """A diurnal cycle around 300 K, the same at every pixel."""
    diurnal = 300.0 + 10.0 * np.sin(2 * np.pi * (times.hour.values - 8) / 24)
    return np.repeat(diurnal[:, None], n_pixels, axis=1).astype(np.float32)


def write_climatology(path, n_pixels, min_window_hours=MIN_WINDOW_HOURS):
    times = pd.date_range("2024-01-01", "2024-12-31 23:00", freq="h")
    months = np.arange(1, 13)
    dataset = xr.Dataset(
        {
            "LST": (("valid_time", "pixel"), climatology_values(times, n_pixels)),
            run.SIGMA_AREA_DAILY: ("month", np.full(12, SIGMA_AREA, dtype=np.float32)),
            run.SIGMA_PIXEL_DEKAD: (("month", "pixel"), np.full((12, n_pixels), SIGMA_DEKAD, dtype=np.float32)),
        },
        coords={"valid_time": times, "month": months, **pixel_coords()},
        attrs={"test_year": "2024", "train_years": "2016–2023", "variable": "LST"},
    )
    if min_window_hours is not None:
        dataset.attrs["anomaly_min_window_hours"] = min_window_hours
    path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_netcdf(path)


def write_store(path, inits, n_leads, n_pixels, forecast_offset):
    """A forecast store: observations OBSERVED_ANOMALY above the climatology, forecasts
    forecast_offset above it."""
    leads = pd.timedelta_range(start="0h", periods=n_leads + 1, freq="h")
    valid = inits.values[:, None] + leads.values[None, :]
    valid_times = pd.DatetimeIndex(valid.ravel())
    climatology = climatology_values(valid_times, n_pixels).reshape(len(inits), n_leads + 1, n_pixels)
    dataset = xr.Dataset(
        {
            "LST_obs": (("init_time", "lead_time", "pixel"), climatology + np.float32(OBSERVED_ANOMALY)),
            "LST_pred": (("init_time", "lead_time", "pixel"), climatology + np.float32(forecast_offset)),
        },
        coords={"init_time": inits, "lead_time": leads, **pixel_coords()},
    )
    dataset.to_zarr(path, mode="w")


@pytest.fixture
def study(tmp_path, monkeypatch):
    """A run folder with the stores of the study and the climatology of its region; the config
    of the analysis. The working directory is the root of both, as for every entry point."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(series, "MIN_JOINT_PIXELS", 1)
    paths = ExperimentPaths()
    n_pixels = 12
    write_climatology(paths.climatology_path(paths.baseline_spatial(EVAL), "smoothed_hourly"), n_pixels)

    inits = pd.date_range("2024-01-01", "2024-05-12 18:00", freq="6h")
    write_store(paths.forecast_path(RUN, "version_0", EVAL), inits, 240, n_pixels, OBSERVED_ANOMALY + FORECAST_ERROR)
    folder = paths.analysis_dir(RUN, "version_0", "drought", EVAL)
    folder.mkdir(parents=True)
    seasonal_inits = pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01"])
    write_store(folder / SEASONAL_STORE, seasonal_inits, 24 * 40, n_pixels, SEASONAL_ANOMALY)

    settings = OmegaConf.load(CONF_DIR / "analyses" / "drought.yaml")["drought"]
    cfg = OmegaConf.create({"experiment": RUN, "version": "version_0", "eval_name": EVAL, "drought": settings})
    return cfg, folder


def test_index_holds_the_known_anomalies(study):
    cfg, folder = study

    run.index(cfg)

    product = xr.open_dataset(folder / INDEX_FILE)
    assert product.attrs["plot_start"] == "2024-01-10"
    assert product.attrs["plot_end"] == "2024-05-10"
    window = slice("2024-01-10", "2024-05-10")

    observed = product.sel(time=window)
    np.testing.assert_allclose(observed["anomaly_area_obs"], OBSERVED_ANOMALY, atol=1e-4)
    np.testing.assert_allclose(observed["index_area_obs"], OBSERVED_ANOMALY / SIGMA_AREA, atol=1e-4)

    forecast_anomaly = OBSERVED_ANOMALY + FORECAST_ERROR
    assert list(product["lead_hours"].values) == [26, 72, 228]
    for lead in (26, 72, 228):
        at_lead = product.sel(lead_hours=lead, time=window)
        assert int(at_lead["anomaly_area_fc"].notnull().sum()) == at_lead.sizes["time"]
        np.testing.assert_allclose(at_lead["anomaly_area_fc"], forecast_anomaly, atol=1e-4)
        np.testing.assert_allclose(at_lead["index_area_fc"], forecast_anomaly / SIGMA_AREA, atol=1e-4)
    # a series at lead L starts L hours after the first init
    first_day = product["anomaly_area_fc"].sel(lead_hours=228).dropna("time")["time"].values[0]
    assert pd.Timestamp(first_day) == pd.Timestamp("2024-01-10")

    mapped = product.sel(dekad=pd.to_datetime(["2024-01-11", "2024-02-11", "2024-03-11", "2024-04-11"]))
    np.testing.assert_allclose(mapped["anomaly_dekad_obs"], OBSERVED_ANOMALY, atol=1e-4)
    np.testing.assert_allclose(mapped["index_dekad_obs"], OBSERVED_ANOMALY / SIGMA_DEKAD, atol=1e-4)

    np.testing.assert_allclose(product["anomaly_obs_by_lead"], OBSERVED_ANOMALY, atol=1e-4)
    np.testing.assert_allclose(product["error_by_lead"], FORECAST_ERROR, atol=1e-4)

    assert product.sizes["seasonal_init"] == 3
    february = product.sel(seasonal_init="2024-02-01")["index_area_seasonal"].dropna("time")
    assert pd.Timestamp(february["time"].values[0]) == pd.Timestamp("2024-02-01")
    np.testing.assert_allclose(february, SEASONAL_ANOMALY / SIGMA_AREA, atol=1e-4)
    np.testing.assert_allclose(product["coverage_offset"], 0.0, atol=1e-4)


def test_figures_are_drawn_from_the_product(study):
    cfg, folder = study
    run.index(cfg)

    run.figures(cfg)

    written = sorted(path.name for path in (folder / "plots").glob("*.pdf"))
    assert written == [
        "anomaly_by_init_and_lead.pdf",
        "fc_daily_lst_anomalies.pdf",
        "fc_daily_lst_anomalies_seasonal.pdf",
        "lst_maps_forecast_sa.pdf",
        "obs_area_anomaly_series.pdf",
        "obs_daily_lst_anomalies.pdf",
        "obs_dekad_lst_anomaly_maps.pdf",
    ]
    for outputs in step_outputs(folder, cfg.drought, EVAL).values():
        for path in outputs:
            assert path.exists()


@pytest.mark.parametrize("stale_rule", [None, MIN_WINDOW_HOURS - 1])
def test_reference_spreads_of_another_rule_are_refused(study, stale_rule):
    """A climatology file written before the rule, or under another threshold."""
    cfg, _ = study
    paths = ExperimentPaths()
    clim_path = paths.climatology_path(paths.baseline_spatial(EVAL), "smoothed_hourly")
    clim_path.unlink()
    write_climatology(clim_path, 12, min_window_hours=stale_rule)

    with pytest.raises(ValueError, match="Rerun the baselines"):
        run.index(cfg)
