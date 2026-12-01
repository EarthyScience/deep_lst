"""Forcing on the 3-hourly grid of a forecast: aggregation of hourly series and the way back.

A forecast with 3-hourly output provides, at 00, 03, ... 21 UTC (the stamps):

    instantaneous variables   the value at the stamp
    accumulated variables     the total of the three hours that end at the stamp

The model runs on hourly steps, so such a series is disaggregated to the hourly axis:

    instantaneous   linear interpolation between two stamps
    accumulated     the total is shared among its three hours, in equal parts or by weights
                    (shortwave radiation: by the cosine of the solar zenith angle)

The aggregation turns hourly ERA5 into what a 3-hourly forecast would provide. Aggregation and
disaggregation together give the ERA5 forcing with the time resolution of the forecast and
nothing else changed (`degrade_hourly`).

An hourly array has the hours on its last axis and comes with `first_hour`, the T1H index of
its first hour. A T1H index that is a multiple of three is a stamp. An accumulated value at hour
t is the accumulation over the hour that ends at t, as in the ERA5 stores. Arrays are float;
NaN marks a missing value.
"""

import numpy as np

from deep_lst.utils import features

STEP_HOURS = 3  # output step of the forecast

INSTANTANEOUS = ("sp", "u10", "v10", "tcwv", "tcc", "t2m", "d2m", "stl1", "stl2", "swvl1", "swvl2")
ACCUMULATED = ("ssrd", "strd", "tp")
SOLAR_WEIGHTED = ("ssrd",)  # accumulated variables shared among the hours by the sun's height


def stamp_positions(first_hour, n_hours):
    """Positions on an hourly axis at which a 3-hourly forecast has output.

    Args:
        first_hour: T1H index of the first hour of the axis.
        n_hours: Length of the axis.
    """
    first_stamp = (-first_hour) % STEP_HOURS
    return np.arange(first_stamp, n_hours, STEP_HOURS)


def complete_blocks(positions):
    """True for the stamps whose three hours all lie on the hourly axis."""
    return positions >= STEP_HOURS - 1


def aggregate_instantaneous(hourly, first_hour):
    """Hourly values -> the values at the stamps. (..., n_hours) -> (..., n_stamps)"""
    hourly = np.asarray(hourly)
    positions = stamp_positions(first_hour, hourly.shape[-1])
    return hourly[..., positions]


def aggregate_accumulated(hourly, first_hour):
    """Hourly accumulations -> the total of the three hours that end at each stamp.

    Returns:
        (..., n_stamps). NaN where one of the three hours is missing or before the axis.
    """
    hourly = np.asarray(hourly)
    positions = stamp_positions(first_hour, hourly.shape[-1])
    complete = complete_blocks(positions)
    block_ends = positions[complete]

    block_totals = np.zeros(hourly.shape[:-1] + (block_ends.size,), dtype=hourly.dtype)
    for hours_back in range(STEP_HOURS):
        block_totals = block_totals + hourly[..., block_ends - hours_back]

    totals = np.full(hourly.shape[:-1] + (positions.size,), np.nan, dtype=hourly.dtype)
    totals[..., complete] = block_totals
    return totals


def disaggregate_instantaneous(stamps, first_hour, n_hours):
    """Values at the stamps -> hourly values, linear in time between two stamps.

    Returns:
        (..., n_hours). The stamps keep their value. NaN before the first and after the last
        stamp, and between two stamps of which one is missing.
    """
    stamps = np.asarray(stamps)
    positions = stamp_positions(first_hour, n_hours)
    hourly = np.full(stamps.shape[:-1] + (n_hours,), np.nan, dtype=stamps.dtype)
    hourly[..., positions] = stamps

    earlier = stamps[..., :-1]
    later = stamps[..., 1:]
    for hours_after in range(1, STEP_HOURS):
        fraction = hours_after / STEP_HOURS
        hourly[..., positions[:-1] + hours_after] = (1.0 - fraction) * earlier + fraction * later
    return hourly


def disaggregate_accumulated(totals, first_hour, n_hours, weights=None):
    """3-hour totals -> hourly accumulations that add up to the totals.

    Args:
        totals: Total of the three hours that end at each stamp. (..., n_stamps)
        first_hour: T1H index of the first hour of the hourly axis.
        n_hours: Length of the hourly axis.
        weights: Weight of every hour, not negative. (..., n_hours) An hour gets its weight
            divided by the weights of its three hours. Default, and where the three weights
            are all zero: a third each.

    Returns:
        (..., n_hours). NaN after the last stamp and in the hours of a missing total.
    """
    totals = np.asarray(totals)
    hourly_shape = totals.shape[:-1] + (n_hours,)
    if weights is None:
        weights = np.ones(hourly_shape, dtype=totals.dtype)
    positions = stamp_positions(first_hour, n_hours)
    complete = complete_blocks(positions)
    block_ends = positions[complete]
    block_totals = totals[..., complete]

    weight_sums = np.zeros(block_totals.shape, dtype=totals.dtype)
    for hours_back in range(STEP_HOURS):
        weight_sums = weight_sums + weights[..., block_ends - hours_back]

    hourly = np.full(hourly_shape, np.nan, dtype=totals.dtype)
    for hours_back in range(STEP_HOURS):
        hour_weights = weights[..., block_ends - hours_back]
        shares = np.full(block_totals.shape, 1.0 / STEP_HOURS, dtype=totals.dtype)
        np.divide(hour_weights, weight_sums, out=shares, where=weight_sums > 0)
        hourly[..., block_ends - hours_back] = block_totals * shares
    return hourly


def shortwave_weights(lat, lon, first_hour, n_hours):
    """Weight of every hour for the disaggregation of downward shortwave radiation.

    The weight of the hour that ends at t is the cosine of the solar zenith angle, set to zero
    below the horizon, averaged over the start and the end of that hour.

    Args:
        lat, lon: Coordinates of the cells in degrees. (n_cells,)
        first_hour: T1H index of the first hour of the axis.
        n_hours: Length of the axis.

    Returns:
        (n_cells, n_hours)
    """
    lat = np.asarray(lat, dtype=np.float64).reshape(-1, 1)
    lon = np.asarray(lon, dtype=np.float64).reshape(-1, 1)
    hours = np.arange(first_hour - 1, first_hour + n_hours)  # one more: the start of the first hour
    solar = features.solar_features(lat, lon, hours)
    cos_zenith = np.cos(np.deg2rad(solar["solar_zenith"]))
    sun_height = np.clip(cos_zenith, 0.0, None)
    at_start = sun_height[:, :-1]
    at_end = sun_height[:, 1:]
    return 0.5 * (at_start + at_end)


def degrade_hourly(hourly, variable, first_hour, weights=None):
    """An hourly series as a 3-hourly forecast would provide it, back on the hourly axis.

    Args:
        hourly: Hourly values of one variable in physical units. (..., n_hours)
        variable: Its name; decides between instantaneous and accumulated.
        first_hour: T1H index of the first hour.
        weights: `shortwave_weights` of the same cells and hours; needed for the variables of
            SOLAR_WEIGHTED and not used for the others.

    Returns:
        (..., n_hours), NaN where the 3-hourly series does not determine the hour.
    """
    hourly = np.asarray(hourly)
    n_hours = hourly.shape[-1]
    if variable in INSTANTANEOUS:
        stamps = aggregate_instantaneous(hourly, first_hour)
        return disaggregate_instantaneous(stamps, first_hour, n_hours)
    if variable in ACCUMULATED:
        totals = aggregate_accumulated(hourly, first_hour)
        if variable not in SOLAR_WEIGHTED:
            return disaggregate_accumulated(totals, first_hour, n_hours)
        if weights is None:
            raise ValueError(f"{variable!r} is shared among the hours by the sun's height and needs weights")
        return disaggregate_accumulated(totals, first_hour, n_hours, weights)
    raise ValueError(f"{variable!r} is neither in INSTANTANEOUS nor in ACCUMULATED")
