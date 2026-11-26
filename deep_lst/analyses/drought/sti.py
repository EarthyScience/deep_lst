"""The standardized daytime LST anomaly (a standardized temperature index, STI).

1. Hourly anomaly: LST minus the smoothed hourly climatology at the same pixel, day of year and
   hour of day (deep_lst/baselines/climatology.py). Anomalies are taken hourly first and
   averaged after, so that cloud gaps do not alias the diurnal cycle into the daily mean.
2. Daytime window: the hours whose local solar hour, (UTC hour + lon / 15) mod 24, lies in
   DAY_HOURS (both ends included), the window of the verification masks.
3. Daily value of a pixel: the mean of its hourly values in the window, kept when at least
   MIN_WINDOW_HOURS of them are valid. The rule and the function that applies it live next to
   the window in deep_lst/evaluation/masks.py (window_daily_mean); the reference spreads of
   step 5 are computed from daily values formed by the same function.
4. Aggregation: the mean over the pixels of the region (area_mean), or the mean over the days
   of a calendar dekad (dekad_mean: days 1-10, 11-20, 21-end).
5. Standardization: the aggregated anomaly divided by the standard deviation of the SAME
   aggregation in the reference years, per calendar month (standardize). The reference spreads
   are written next to the climatology by the baselines run (anomaly_statistics):
   LST_anom_daily_std_area_day for the daily area mean, LST_anom_dekad_std_day for the dekad
   mean of a pixel. Dividing by the spread of the same aggregation keeps the meaning of the
   +-1 / +-2 sigma classes; a mean of standardized values would have a variance below one.

No distribution is fitted: for a near-normal variable the chain of the SPI (fitted
distribution -> normal deviate) reduces to this z score. The reference mean of an anomaly is
close to zero by construction and is not subtracted.

The dekad rule and the guards (MIN_DEKAD_DAYS, MIN_PIXEL_FRACTION) are those of the reference
statistics, imported from where they are computed.
"""

import pandas as pd
import xarray as xr

from deep_lst.baselines.climatology import MIN_DEKAD_DAYS, MIN_PIXEL_FRACTION, dekad_means
from deep_lst.evaluation.masks import DAY_HOURS, HOURS_PER_DAY, window_daily_mean

DEKAD_START_DAYS = (1, 11, 21)


def in_day_window(utc_hour, lon):
    solar_hour = (utc_hour + lon / 15) % 24
    return (solar_hour >= DAY_HOURS[0]) & (solar_hour <= DAY_HOURS[1])


def daytime_daily(hourly):
    """Hourly (time, pixel) values with a lon coordinate -> their daily value of the daytime
    window per day and pixel (masks.window_daily_mean). The series is laid onto whole UTC days;
    hours it does not hold count as missing."""
    hourly = hourly.transpose("time", "pixel")
    times = pd.DatetimeIndex(hourly["time"].values)
    days = pd.date_range(times[0].floor("D"), times[-1].floor("D"), freq="D")
    all_hours = pd.date_range(days[0], periods=len(days) * HOURS_PER_DAY, freq="h")
    hourly = hourly.reindex(time=all_hours)
    in_window = in_day_window(hourly["time"].dt.hour, hourly["lon"]).transpose("time", "pixel")
    values = window_daily_mean(hourly.values, in_window.values)
    coords = {name: coord for name, coord in hourly.coords.items() if "time" not in coord.dims}
    coords["time"] = days
    return xr.DataArray(values, dims=("time", "pixel"), coords=coords)


def dekad_start_dates(day_dates):
    """Start date of every calendar dekad that day_dates (sorted days) touch."""
    dekad_number = (day_dates.day - 1) // 10
    dekad_number = dekad_number.where(dekad_number < 2, 2)  # the 31st belongs to the third dekad
    start_day = dekad_number * 10 + 1
    offset_days = day_dates.day - start_day
    starts = day_dates.normalize() - pd.to_timedelta(offset_days, unit="D")
    return starts.unique()


def dekad_mean(daily):
    """Daily (time, pixel) values -> their calendar-dekad means; NaN below MIN_DEKAD_DAYS valid
    days. The time coordinate becomes the start date of the dekad."""
    daily = daily.transpose("time", "pixel")
    day_dates = pd.DatetimeIndex(daily["time"].values)
    means, _ = dekad_means(daily.values, day_dates, MIN_DEKAD_DAYS)
    coords = {name: coord for name, coord in daily.coords.items() if "time" not in coord.dims}
    coords["time"] = dekad_start_dates(day_dates)
    return xr.DataArray(means, dims=("time", "pixel"), coords=coords)


def area_mean(series):
    """Mean over the pixels; NaN where fewer than MIN_PIXEL_FRACTION of them are valid."""
    valid_fraction = series.notnull().mean("pixel")
    return series.mean("pixel").where(valid_fraction >= MIN_PIXEL_FRACTION)


def standardize(series, sigma):
    """A (time[, pixel]) series divided by the reference spread of its calendar month;
    sigma is (month[, pixel])."""
    sigma = sigma.drop_vars(["lat", "lon"], errors="ignore")
    months = series["time"].dt.month
    standardized = series / sigma.sel(month=months)
    return standardized.drop_vars("month")
