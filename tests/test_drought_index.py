"""The standardized daytime anomaly of the drought study (deep_lst/analyses/drought).

Covered:
  - an index standardized with the reference statistics of the climatology file has unit
    spread per calendar month over the reference years, for the daily area mean and for the
    dekad mean of a pixel: both sides form their daily values from the hourly anomalies with
    the same rule (masks.window_daily_mean), and their aggregations and guards agree
  - the rule itself: a daily value of a window needs MIN_WINDOW_HOURS valid hours
  - the dekad rule
  - a forecast at a fixed lead is placed on the day of its valid time
  - the plot window of a study starts and ends one longest lead after its months
"""

import numpy as np
import pandas as pd
import xarray as xr

from deep_lst.analyses.drought.run import study_windows
from deep_lst.analyses.drought.series import lead_series, trajectory
from deep_lst.analyses.drought.sti import area_mean, daytime_daily, dekad_mean, dekad_start_dates, standardize
from deep_lst.baselines.climatology import window_anomaly_statistics
from deep_lst.evaluation.masks import MIN_WINDOW_HOURS, window_daily_mean

MONTHS = np.arange(1, 13)


def reference_anomalies():
    """Hourly anomalies of 4 reference years at 20 pixels with a seasonal spread. Two thirds of
    the hours are missing, so many days hold fewer than MIN_WINDOW_HOURS hours of the daytime
    window: such a day must count on neither side."""
    rng = np.random.default_rng(0)
    hours = pd.date_range("2020-01-01", "2023-12-31 23:00", freq="h")
    lons = np.linspace(20.0, 28.0, 20)
    seasonal_spread = 2.0 + np.cos(2 * np.pi * hours.dayofyear.values / 365.25)
    values = rng.normal(size=(len(hours), len(lons))) * seasonal_spread[:, None]
    values[rng.random(values.shape) < 0.67] = np.nan
    return values.astype(np.float32), hours, lons


def as_sigma(statistics, name):
    dims, values = statistics[name]
    coords = {"month": MONTHS}
    return xr.DataArray(values, dims=dims, coords=coords)


def test_index_has_unit_spread_in_the_reference_years():
    values, hours, lons = reference_anomalies()
    statistics = window_anomaly_statistics(values, hours, lons, "LST")
    hourly = xr.DataArray(values, dims=("time", "pixel"), coords={"time": hours, "lon": ("pixel", lons)})

    daily = daytime_daily(hourly)
    # the rule bites in this record: days with one or two valid hours exist and are dropped
    solar_hour = (hours.hour.values[:, None] + lons[None, :] / 15) % 24
    in_window = (solar_hour >= 10) & (solar_hour <= 15)
    valid_hours = (np.isfinite(values) & in_window).reshape(-1, 24, len(lons)).sum(axis=1)
    assert ((valid_hours > 0) & (valid_hours < MIN_WINDOW_HOURS)).mean() > 0.3
    np.testing.assert_array_equal(daily.notnull().values, valid_hours >= MIN_WINDOW_HOURS)

    area_index = standardize(area_mean(daily), as_sigma(statistics, "LST_anom_daily_std_area_day"))
    area_spread = area_index.groupby("time.month").std(ddof=1)
    np.testing.assert_allclose(area_spread.values, 1.0, rtol=1e-5)

    dekad_index = standardize(dekad_mean(daily), as_sigma(statistics, "LST_anom_dekad_std_day"))
    dekad_spread = dekad_index.groupby("time.month").std(ddof=1)
    np.testing.assert_allclose(dekad_spread.values, 1.0, rtol=1e-5)


def test_daily_value_of_a_window_needs_three_valid_hours():
    hourly = np.zeros((48, 2), dtype=np.float32)
    in_window = np.zeros((48, 2), dtype=bool)
    in_window[10:16] = True
    in_window[34:40] = True
    hourly[10:16, 0] = [1, 2, 3, 4, 5, 6]
    hourly[34:40, 0] = [1, 2, 3, np.nan, np.nan, np.nan]  # three valid hours: kept
    hourly[10:16, 1] = [1, 2, np.nan, np.nan, np.nan, np.nan]  # two: dropped
    hourly[34:40, 1] = np.nan

    daily = window_daily_mean(hourly, in_window)
    np.testing.assert_array_equal(daily, [[3.5, np.nan], [2.0, np.nan]])

    whole_day = window_daily_mean(hourly)  # every hour of the day is in the window
    np.testing.assert_allclose(whole_day[:, 0], [21 / 24, 6 / 21])


def test_dekads_start_on_the_1st_11th_and_21st():
    day_dates = pd.date_range("2024-01-01", "2024-02-29", freq="D")

    starts = dekad_start_dates(day_dates)

    expected = ["2024-01-01", "2024-01-11", "2024-01-21", "2024-02-01", "2024-02-11", "2024-02-21"]
    assert list(starts) == list(pd.to_datetime(expected))


def test_dekad_mean_needs_two_valid_days():
    day_dates = pd.date_range("2024-01-01", "2024-01-31", freq="D")
    values = np.full((31, 1), np.nan, dtype=np.float32)
    values[0:2, 0] = [1.0, 3.0]  # two valid days in the first dekad
    values[12, 0] = 5.0  # one in the second
    values[20:31, 0] = 7.0  # the third holds the 31st as well
    daily = xr.DataArray(values, dims=("time", "pixel"), coords={"time": day_dates})

    means = dekad_mean(daily)

    np.testing.assert_array_equal(means.values[:, 0], [2.0, np.nan, 7.0])


def test_daytime_series_may_start_and_end_inside_a_day():
    hours = pd.date_range("2024-03-01 01:00", periods=35, freq="h")  # as an observation series: from 01 UTC
    values = np.zeros((35, 1), dtype=np.float32)
    values[9:15, 0] = [1, 2, 3, 4, 5, 6]  # solar 10-15 h at lon 0 on day 1
    values[33:35, 0] = [7, 9]  # the series ends after two window hours of day 2
    hourly = xr.DataArray(values, dims=("time", "pixel"), coords={"time": hours, "lon": ("pixel", [0.0])})

    daily = daytime_daily(hourly)

    assert list(daily["time"].values) == list(pd.to_datetime(["2024-03-01", "2024-03-02"]).values)
    np.testing.assert_array_equal(daily.values[:, 0], [3.5, np.nan])


def forecast_cube():
    """Forecasts whose value is the day of the year of their valid time; lon 30 = UTC + 2 h."""
    inits = pd.date_range("2024-01-01", "2024-01-20 18:00", freq="6h")
    leads = np.arange(1, 241)
    valid = inits.values[:, None] + leads[None, :] * np.timedelta64(1, "h")
    day_of_year = pd.DatetimeIndex(valid.ravel()).dayofyear.values.reshape(valid.shape)
    values = day_of_year[:, :, None].astype(np.float32)
    coords = {"init": inits, "lead": leads, "lon": ("pixel", [30.0])}
    return xr.DataArray(values, dims=("init", "lead", "pixel"), coords=coords)


def test_lead_series_lies_on_the_valid_day():
    cube = forecast_cube()

    daily = lead_series(cube, target_lead=228, half_width=6)

    # the first valid day is 9.5 days after the first init; every day holds its own number
    assert pd.Timestamp(daily["time"].values[0]) == pd.Timestamp("2024-01-10")
    np.testing.assert_array_equal(daily.values[:, 0], daily["time"].dt.dayofyear.values)


def test_trajectory_runs_over_the_valid_times_of_one_init():
    cube = forecast_cube()

    series = trajectory(cube, position=4)  # init 2024-01-02 00:00

    assert pd.Timestamp(series["time"].values[0]) == pd.Timestamp("2024-01-02 01:00")
    assert series.sizes["time"] == 240
    assert "init" not in series.coords


def test_plot_window_is_shifted_by_the_longest_lead():
    period, plot_window = study_windows(2024, [1, 2, 3, 4], 228)

    assert period == (pd.Timestamp("2024-01-01"), pd.Timestamp("2024-04-30"))
    assert plot_window == (pd.Timestamp("2024-01-10"), pd.Timestamp("2024-05-10"))
