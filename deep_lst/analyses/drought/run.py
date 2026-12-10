"""The steps of the drought study (deep_lst/analyse.py analyses=drought step=<step>).

forecast  One long rollout per seasonal init on the region of the study: the inference of the
          run with the inits, horizon and batch size of `drought.seasonal`, written to
          forecast_seasonal.zarr in the folder of the analysis.
index     Data: the run's forecast.zarr on the eval set (standard 240 h inference, observations
          included), forecast_seasonal.zarr, and the smoothed climatology file of the region
          with its reference spreads (assets/baselines/climatology_smoothed_hourly/, written by
          scripts/assets/run_baselines.py with --force_sparse). Only the inits from the first
          month of the study to the end of the plot window are read.
          Method: the standardized daytime anomaly of sti.py, for the observations (area mean
          per day, dekad means per pixel), for the forecasts at the leads `drought.lead_hours`
          (series.lead_series) and for every seasonal trajectory; area means per init and lead.
          Output: index.nc.
figures   The figures of plots.py from index.nc, into plots/. Runs in seconds, without the stores.

The study covers `drought.months` of the test year of the climatology file. Its plot window
starts and ends one longest lead later, because a series at lead L starts L hours after the
first init of the store.
"""

import numpy as np
import pandas as pd
import xarray as xr

from deep_lst.evaluation.cubes import baseline_cube, obs_series, prepare_initialised
from deep_lst.evaluation.masks import DAY_HOURS, MIN_WINDOW_HOURS
from deep_lst.inference.run import run_inference
from deep_lst.utils import ExperimentPaths

from . import INDEX_FILE, SEASONAL_STORE
from .plots import draw_figures
from .series import MIN_JOINT_PIXELS, area_means_by_lead, lead_series, trajectory
from .sti import area_mean, daytime_daily, dekad_mean, standardize

ANALYSIS = "drought"
SIGMA_AREA_DAILY = "LST_anom_daily_std_area_day"  # spread of the daily area mean, (month,)
SIGMA_PIXEL_DEKAD = "LST_anom_dekad_std_day"  # spread of the dekad mean of a pixel, (month, pixel)
COVERAGE_LEAD = 25  # lead [h] at which the pixels of a seasonal trajectory are counted


def analysis_folder(cfg, paths):
    return paths.analysis_dir(cfg.experiment, cfg.version, ANALYSIS, cfg.eval_name)


def study_windows(year, months, longest_lead):
    """(period, plot window) as pairs of days: the months of the study, and the same span
    shifted by the longest lead."""
    period_start = pd.Timestamp(year=year, month=months[0], day=1)
    period_end = pd.Timestamp(year=year, month=months[-1], day=1) + pd.offsets.MonthEnd(0)
    shift = pd.Timedelta(hours=longest_lead)
    plot_start = (period_start + shift).floor("D")
    plot_end = (period_end + shift).ceil("D")
    return (period_start, period_end), (plot_start, plot_end)


def forecast(cfg):
    paths = ExperimentPaths.from_config(cfg.get("paths"))
    seasonal = cfg.drought.seasonal
    seasonal_cfg = cfg.copy()
    seasonal_cfg.splits.test.temporal = seasonal.temporal
    seasonal_cfg.splits.test.init_hours = seasonal.init_hours
    seasonal_cfg.inference_horizon = seasonal.horizon
    seasonal_cfg.analysis.batch_size = seasonal.batch_size
    run_inference(seasonal_cfg, analysis_folder(cfg, paths) / SEASONAL_STORE)


def observed_products(observed, climatology):
    """Daily daytime LST and anomaly of the observations, per pixel: (lst_daily, anomaly_daily)."""
    clim_lst = climatology["LST"].rename({"valid_time": "time"})
    clim_on_obs = clim_lst.reindex(time=observed["time"])
    hourly_anomaly = observed.copy(data=observed.values - clim_on_obs.values)
    return daytime_daily(observed), daytime_daily(hourly_anomaly)


def lead_products(predicted, anomaly_cube, sigma_area, lead_hours, half_width):
    """Area-mean daytime LST, anomaly and index of the forecasts, (lead_hours, time)."""
    per_lead = []
    for lead in lead_hours:
        lst_area = area_mean(lead_series(predicted, lead, half_width))
        anomaly_area = area_mean(lead_series(anomaly_cube, lead, half_width))
        per_lead.append(
            xr.Dataset(
                {
                    "lst_area_fc": lst_area,
                    "anomaly_area_fc": anomaly_area,
                    "index_area_fc": standardize(anomaly_area, sigma_area),
                }
            )
        )
    return xr.concat(per_lead, dim="lead_hours", join="outer").assign_coords(lead_hours=list(lead_hours))


def seasonal_products(seasonal_anomaly, anomaly_daily_obs, sigma_area, period):
    """Area-mean anomaly and index of every seasonal trajectory, (seasonal_init, time), and
    per trajectory the coverage offset: the observed area anomaly on the pixels the trajectory
    covers minus that on all pixels, averaged over the period [K]. A forecast exists only for
    the pixels that were clear at init, so a large offset means the trajectory describes
    another area than the observed series next to it."""
    anomaly_area_obs = area_mean(anomaly_daily_obs)
    per_init = []
    offsets = []
    for position in range(seasonal_anomaly.sizes["init"]):
        hourly = trajectory(seasonal_anomaly, position)
        anomaly_area = area_mean(daytime_daily(hourly))
        per_init.append(
            xr.Dataset(
                {
                    "anomaly_area_seasonal": anomaly_area,
                    "index_area_seasonal": standardize(anomaly_area, sigma_area),
                }
            )
        )
        covered = seasonal_anomaly.isel(init=position).sel(lead=COVERAGE_LEAD).notnull()
        covered = covered.drop_vars(["init", "lead"])
        obs_on_covered = area_mean(anomaly_daily_obs.where(covered))
        difference = (obs_on_covered - anomaly_area_obs).sel(time=slice(period[0], period[1]))
        offsets.append(float(difference.mean()))
    products = xr.concat(per_init, dim="seasonal_init", join="outer")
    products = products.assign_coords(seasonal_init=seasonal_anomaly["init"].values)
    products["coverage_offset"] = ("seasonal_init", np.array(offsets, dtype=np.float32))
    return products


def index(cfg):
    paths = ExperimentPaths.from_config(cfg.get("paths"))
    settings = cfg.drought
    folder = analysis_folder(cfg, paths)
    lead_hours = list(settings.lead_hours)
    months = list(settings.months)

    spatial = paths.baseline_spatial(cfg.eval_name)
    clim_path = paths.climatology_path(spatial, "smoothed_hourly")
    climatology = xr.open_dataset(clim_path)
    if "pixel" not in climatology.dims:
        raise ValueError(f"{clim_path} is on a lat x lon grid: run the baselines with --force_sparse")
    reference_rule = climatology.attrs.get("anomaly_min_window_hours")
    if reference_rule != MIN_WINDOW_HOURS:
        raise ValueError(
            f"{clim_path}: its reference spreads were computed from daily values with at least "
            f"{reference_rule} valid hours (None = written before the rule), the index uses "
            f"{MIN_WINDOW_HOURS}. Rerun the baselines of the region (scripts/assets/run_baselines.py)."
        )
    year = int(climatology.attrs["test_year"])
    period, plot_window = study_windows(year, months, max(lead_hours))
    sigma_area = climatology[SIGMA_AREA_DAILY]
    sigma_dekad = climatology[SIGMA_PIXEL_DEKAD]

    store = xr.open_zarr(paths.forecast_path(cfg.experiment, cfg.version, cfg.eval_name), decode_timedelta=True)
    last_init = plot_window[1] + pd.Timedelta(hours=23)
    store = store.sel(init_time=slice(period[0], last_init))
    print(f"Period     : {period[0].date()} to {period[1].date()}, {store.sizes['init_time']} inits read")

    observed = obs_series(store)["LST"]
    lst_daily, anomaly_daily = observed_products(observed, climatology)
    anomaly_area = area_mean(anomaly_daily)
    observed_part = xr.Dataset(
        {
            "lst_area_obs": area_mean(lst_daily),
            "anomaly_area_obs": anomaly_area,
            "index_area_obs": standardize(anomaly_area, sigma_area),
        }
    )
    anomaly_dekad = dekad_mean(anomaly_daily)
    dekad_part = xr.Dataset(
        {
            "lst_dekad_obs": dekad_mean(lst_daily),
            "anomaly_dekad_obs": anomaly_dekad,
            "index_dekad_obs": standardize(anomaly_dekad, sigma_dekad),
        }
    )
    dekad_part = dekad_part.rename({"time": "dekad"})

    initialised = prepare_initialised(store)
    clim_cube = baseline_cube(clim_path, initialised)
    predicted = initialised["LST"].load()
    anomaly_cube = predicted - clim_cube
    lead_part = lead_products(predicted, anomaly_cube, sigma_area, lead_hours, settings.lead_half_width)
    by_lead_part = area_means_by_lead(store, clim_cube)

    seasonal_path = folder / SEASONAL_STORE
    if not seasonal_path.exists():
        raise FileNotFoundError(f"{seasonal_path} is missing: run the step forecast first")
    seasonal_init = prepare_initialised(xr.open_zarr(seasonal_path, decode_timedelta=True))
    seasonal_anomaly = seasonal_init["LST"].load() - baseline_cube(clim_path, seasonal_init)
    seasonal_part = seasonal_products(seasonal_anomaly, anomaly_daily, sigma_area, period)
    for init_time, offset in zip(seasonal_part["seasonal_init"].values, seasonal_part["coverage_offset"].values):
        print(f"Seasonal init {str(init_time)[:10]}: coverage offset of the observed anomaly {offset:+.2f} K")

    product = xr.merge([observed_part, lead_part, dekad_part, seasonal_part, by_lead_part], join="outer")
    product.attrs = {
        "experiment": cfg.experiment,
        "version": cfg.version,
        "eval_name": cfg.eval_name,
        "year": year,
        "months": months,
        "period_start": str(period[0].date()),
        "period_end": str(period[1].date()),
        "plot_start": str(plot_window[0].date()),
        "plot_end": str(plot_window[1].date()),
        "reference_years": climatology.attrs["train_years"],
        "day_hours": list(DAY_HOURS),
        "min_window_hours": MIN_WINDOW_HOURS,
        "lead_half_width": int(settings.lead_half_width),
        "min_joint_pixels": MIN_JOINT_PIXELS,
    }
    product.to_netcdf(folder / INDEX_FILE)
    print(f"wrote {folder / INDEX_FILE}")


def figures(cfg):
    paths = ExperimentPaths.from_config(cfg.get("paths"))
    folder = analysis_folder(cfg, paths)
    product = xr.open_dataset(folder / INDEX_FILE)
    plots_dir = folder / "plots"
    plots_dir.mkdir(exist_ok=True)
    draw_figures(product, cfg.drought, plots_dir)
    print(f"wrote the figures to {plots_dir}")
