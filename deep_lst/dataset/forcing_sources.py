"""Forcing sources for the override mode `source` (deep_lst/dataset/overrides.py).

era5_degraded   the stored ERA5 and ERA5-Land forcing as a 3-hourly forecast would provide
                it, filled back to hourly (deep_lst/preprocessing/forcing_disaggregation.py):
                the arm A' of the forecast-forcing comparison
climatology     the smoothed hourly climatology of an input on the hourly leaf `data`
                (reviewer 2, point 2b); the same object serves the state modes climatology
                and mask (C1, overrides.py)

The degraded series is built once per dataset, in memory, for every preloaded cell over the
whole preload axis, and only for the variables that the overrides take from this source.

The series is degraded along valid time, not per init. This gives what a forecast started at
the init would give as long as the init lies on the 3-hour grid (00, 03, ... UTC): the hours
between the init and the next stamp are interpolated from the value at the init, and the first
3-hour total covers the three hours after the init. So the source refuses an init off the grid.

Instantaneous variables are degraded in the normalised units of the preload: interpolation
commutes with the z-score, so the values at the stamps stay those of the store, bit for bit.
Accumulated variables are degraded in physical units, because their 3-hour totals are sums,
and normalised again with the statistics of the run.

The climatology is a table per variable, (day of year, UTC hour, preloaded cell), built once
per dataset, in memory, for the variables that the overrides take from it: the smoothed hourly
climatology of the LST baseline (deep_lst/baselines/climatology.py, ±7 days), from the hours of
the preload axis in the years before the year of the first init of the split (2016-2023 for a
split in 2024). It is computed in physical units, denormalised as the baseline does, and
normalised again with the statistics of the run. A missing (day, hour) of a cell stays missing;
a forcing source never returns it (overrides.from_source raises).
"""

import numpy as np
import pandas as pd
import torch

from deep_lst.baselines.climatology import smoothed_hourly_climatology
from deep_lst.dataset.overrides import CLIMATOLOGY, STATE_MODES
from deep_lst.dataset.preload import PRELOAD_START_DAY
from deep_lst.preprocessing.forcing_disaggregation import (
    ACCUMULATED,
    INSTANTANEOUS,
    SOLAR_WEIGHTED,
    STEP_HOURS,
    degrade_hourly,
    shortwave_weights,
)
from deep_lst.stores import T1H
from deep_lst.utils import StatsZarrNormalizer
from deep_lst.utils.io import stats_spatial
from deep_lst.utils.normalisation import VariableNormalizer

ERA5_DEGRADED = "era5_degraded"
CLIMATOLOGY_WINDOW_DAYS = 7  # ± days of the circular day-of-year window, as the LST baseline
DEGRADED_MODALITIES = ("era5", "era5_land")
PRELOAD_FIRST_HOUR = PRELOAD_START_DAY * 24  # T1H index of the first hour of the preload axis


class DegradedSource:
    """Hourly series on valid time, one per (modality, variable), in normalised units.

    Attributes:
        series: {modality: {variable: tensor (n_cells, n_hours)}}, rows as in the preload.
        first_hour: T1H index of the first hour of every series.
    """

    def __init__(self, series, first_hour):
        self.series = series
        self.first_hour = first_hour

    def window(self, modality, variable, row, init_hour, horizon):
        """The values at init_hour + 1 ... init_hour + horizon (overrides.py, forcing sources)."""
        what = f"{ERA5_DEGRADED}: {modality}.{variable} at init hour {init_hour}"
        if init_hour % STEP_HOURS != 0:
            raise LookupError(f"{what}: the init is not on the {STEP_HOURS}-hour grid of a forecast")
        if variable not in self.series.get(modality, {}):
            raise LookupError(f"{what}: not built; the source serves {self._served()}")

        series = self.series[modality][variable]
        start = init_hour - self.first_hour + 1
        stop = start + horizon
        if start < 0 or stop > series.shape[1]:
            raise LookupError(f"{what}: the {horizon} hours after the init are not on the preload axis")
        return series[row, start:stop]

    def _served(self):
        served = []
        for modality, by_variable in self.series.items():
            for variable in by_variable:
                served.append(f"{modality}.{variable}")
        return served


def requested_variables(overrides, source_name):
    """{modality: [variables]} that the override entries take from one source."""
    requested = {}
    for entry in overrides or []:
        if entry.get("mode") != "source" or entry.get("source") != source_name:
            continue
        variables = requested.setdefault(entry["modality"], [])
        for variable in entry["variables"]:
            if variable not in variables:
                variables.append(variable)
    return requested


def check_degradable(modality, variables, shared, view):
    """Fail on a variable this source cannot degrade, when the dataset is built."""
    where = f"{ERA5_DEGRADED}: {modality}"
    if modality not in DEGRADED_MODALITIES:
        raise ValueError(f"{where} is not one of {list(DEGRADED_MODALITIES)}")
    if view[modality].get("transform") is not None:
        raise ValueError(f"{where} has a value transform; the degradation needs plain z-scores")
    hourly_variables = shared["var_names"][modality].get("data", [])
    for variable in variables:
        if variable not in INSTANTANEOUS + ACCUMULATED:
            raise ValueError(f"{where}.{variable} is neither instantaneous nor accumulated")
        if variable not in hourly_variables:
            raise ValueError(f"{where}.{variable} is not in the hourly leaf `data` of the preload")


def degrade_modality(modality, variables, shared, normalizer):
    """{variable: tensor (n_cells, n_hours)} of one modality, degraded, in normalised units."""
    hourly_variables = shared["var_names"][modality]["data"]
    column = shared["columns"][modality]["data"]
    n_hours = column.shape[1]

    weights = None
    if any(variable in SOLAR_WEIGHTED for variable in variables):
        cell_lonlat = shared["cell_lonlat"][modality]
        weights = shortwave_weights(cell_lonlat[:, 1], cell_lonlat[:, 0], PRELOAD_FIRST_HOUR, n_hours)

    degraded = {}
    for variable in variables:
        normalised = column[:, :, hourly_variables.index(variable)].numpy()
        if variable in INSTANTANEOUS:
            degraded_normalised = degrade_hourly(normalised, variable, PRELOAD_FIRST_HOUR)
        else:
            position = normalizer.variables.index(variable)
            mean = np.float64(normalizer.mean[position])
            std = np.float64(normalizer.std[position])
            physical = normalised.astype(np.float64) * std + mean
            degraded_physical = degrade_hourly(physical, variable, PRELOAD_FIRST_HOUR, weights)
            degraded_normalised = (degraded_physical - mean) / std
        degraded[variable] = torch.from_numpy(degraded_normalised.astype(np.float32))
    return degraded


def build_era5_degraded(shared, paths, view):
    """The source era5_degraded of one dataset (builder, see overrides.py)."""
    requested = requested_variables(view.get("overrides"), ERA5_DEGRADED)
    stats_tag = stats_spatial(view)
    series = {}
    for modality, variables in requested.items():
        check_degradable(modality, variables, shared, view)
        normalizer = VariableNormalizer(paths.stats_zarr_path(modality, stats_tag), variables)
        series[modality] = degrade_modality(modality, variables, shared, normalizer)
    return DegradedSource(series, PRELOAD_FIRST_HOUR)


class ClimatologySource:
    """Smoothed hourly climatology, one table per (modality, variable), in normalised units.

    Attributes:
        tables: {modality: {variable: tensor (367, 24, n_cells)}}, [day of year, UTC hour, row],
            rows as in the preload.
        days, hours: day of year and UTC hour of every hour of the preload axis, (n_hours,).
        first_hour: T1H index of the first hour of the preload axis.
        years: the years the climatology is computed from.
    """

    def __init__(self, tables, days, hours, first_hour, years):
        self.tables = tables
        self.days = days
        self.hours = hours
        self.first_hour = first_hour
        self.years = years

    def values(self, modality, variable, row, first_hour, n_hours):
        """The climatology at the hours first_hour ... first_hour + n_hours - 1 (T1H indices),
        float32 (n_hours,); NaN where a (day, hour) of the cell has no value."""
        what = f"{CLIMATOLOGY}: {modality}.{variable} at the hours from {first_hour}"
        if variable not in self.tables.get(modality, {}):
            raise LookupError(f"{what}: not built; the source serves {self._served()}")
        start = first_hour - self.first_hour
        stop = start + n_hours
        if start < 0 or stop > len(self.days):
            raise LookupError(f"{what}: {n_hours} hours are not on the preload axis")
        table = self.tables[modality][variable]
        return table[self.days[start:stop], self.hours[start:stop], row]

    def window(self, modality, variable, row, init_hour, horizon):
        """The values at init_hour + 1 ... init_hour + horizon (overrides.py, forcing sources)."""
        return self.values(modality, variable, row, init_hour + 1, horizon)

    def _served(self):
        served = []
        for modality, by_variable in self.tables.items():
            for variable in by_variable:
                served.append(f"{modality}.{variable}")
        return served


def climatology_variables(overrides):
    """{modality: [variables]} that the override entries take from the climatology: the forcing
    of mode source with source climatology, and the state of the modes climatology and mask."""
    requested = {}
    for entry in overrides or []:
        from_source = entry.get("mode") == "source" and entry.get("source") == CLIMATOLOGY
        if not from_source and entry.get("mode") not in STATE_MODES:
            continue
        variables = requested.setdefault(entry["modality"], [])
        for variable in entry["variables"]:
            if variable not in variables:
                variables.append(variable)
    return requested


def first_init_year(paths, view):
    """Year of the first init time of a split: from its temporal index file, else start_time."""
    if view.get("temporal") is not None:
        hours_since_start = np.load(paths.temporal_indices_path(view["temporal"]))["time_indices"]
        first_hour = int(hours_since_start.min()) + PRELOAD_FIRST_HOUR
    else:
        first_hour = T1H.date_to_index(view["start_time"])
    return pd.Timestamp(T1H.index_to_startdate(first_hour)).year


def preload_timestamps(n_hours):
    """The hours of the preload axis, as the baselines label them (base.py)."""
    start = pd.Timestamp(T1H.index_to_startdate(PRELOAD_FIRST_HOUR)).tz_localize(None)
    return pd.date_range(start=start, periods=n_hours, freq="h")


def check_climatology(modality, variables, shared, view):
    """Fail on a variable the climatology cannot serve, when the dataset is built."""
    where = f"{CLIMATOLOGY}: {modality}"
    if view[modality].get("transform") is not None:
        raise ValueError(f"{where} has a value transform; the climatology needs plain z-scores")
    hourly_variables = shared["var_names"][modality].get("data", [])
    for variable in variables:
        if variable not in hourly_variables:
            raise ValueError(f"{where}.{variable} is not in the hourly leaf `data` of the preload")


def climatology_tables(modality, variables, shared, stats_zarr, in_years, days, hours):
    """{variable: tensor (367, 24, n_cells)} of one modality, in normalised units.

    The preload is denormalised as the LST baseline does it (StatsZarrNormalizer on float32,
    base.py), the climatology computed in float64 from the hours `in_years`, and normalised
    again as the preload is (VariableNormalizer)."""
    hourly_variables = shared["var_names"][modality]["data"]
    column = shared["columns"][modality]["data"]
    denormaliser = StatsZarrNormalizer(stats_zarr)
    tables = {}
    for variable in variables:
        normalised = column[:, :, hourly_variables.index(variable)].numpy()
        physical = denormaliser.denormalise(normalised, variable)
        in_years_physical = physical[:, in_years].astype(np.float64)
        table = smoothed_hourly_climatology(in_years_physical, days[in_years], hours[in_years], CLIMATOLOGY_WINDOW_DAYS)
        normaliser = VariableNormalizer(stats_zarr, [variable])
        table_normalised = normaliser.normalise(table[..., None])[..., 0]
        tables[variable] = torch.from_numpy(np.ascontiguousarray(table_normalised, dtype=np.float32))
    return tables


def build_climatology(shared, paths, view):
    """The source climatology of one dataset (builder, see overrides.py)."""
    requested = climatology_variables(view.get("overrides"))
    test_year = first_init_year(paths, view)
    first_modality = next(iter(shared["columns"]))
    n_hours = shared["columns"][first_modality]["data"].shape[1]
    timestamps = preload_timestamps(n_hours)
    in_years = timestamps.year < test_year
    years = sorted(set(timestamps[in_years].year))
    if not years:
        raise ValueError(f"{CLIMATOLOGY}: the preload has no year before {test_year}, the year of the first init")
    days = timestamps.day_of_year.values
    hours = timestamps.hour.values

    stats_tag = stats_spatial(view)
    tables = {}
    for modality, variables in requested.items():
        check_climatology(modality, variables, shared, view)
        stats_zarr = paths.stats_zarr_path(modality, stats_tag)
        tables[modality] = climatology_tables(modality, variables, shared, stats_zarr, in_years, days, hours)
    print(f"Climatology of {years[0]}-{years[-1]} for {requested}")
    days_tensor = torch.from_numpy(days.astype(np.int64))
    hours_tensor = torch.from_numpy(hours.astype(np.int64))
    return ClimatologySource(tables, days_tensor, hours_tensor, PRELOAD_FIRST_HOUR, years)
