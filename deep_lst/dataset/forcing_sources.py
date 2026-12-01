"""Forcing sources for the override mode `source` (deep_lst/dataset/overrides.py).

era5_degraded   the stored ERA5 and ERA5-Land forcing as a 3-hourly forecast would provide
                it, filled back to hourly (deep_lst/preprocessing/forcing_disaggregation.py):
                the arm A' of the forecast-forcing comparison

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
"""

import numpy as np
import torch

from deep_lst.dataset.preload import PRELOAD_START_DAY
from deep_lst.preprocessing.forcing_disaggregation import (
    ACCUMULATED,
    INSTANTANEOUS,
    SOLAR_WEIGHTED,
    STEP_HOURS,
    degrade_hourly,
    shortwave_weights,
)
from deep_lst.utils.io import stats_spatial
from deep_lst.utils.normalisation import VariableNormalizer

ERA5_DEGRADED = "era5_degraded"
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
