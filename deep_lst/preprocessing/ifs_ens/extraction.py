"""Control forecasts of the IFS ENS, read from the dynamical.org catalog, as values of the store
ifs_ens_control_2024.zarr (scripts/preprocessing/preprocess_ifs_ens.py).

The source is the virtual store of the IFS ENS 15-day forecasts at 0.25 degree: one chunk is one
global GRIB field of one variable, lead time, member and initialisation, read over the network.
The source grid is the grid of era5_product.zarr (721 x 1440, 90 to -90, -180 to 179.75).

One initialisation of the store holds the 14 forcing variables of the model, under their names
in the ERA5 and ERA5-Land stores, at the lead times 0 to 144 h every 3 h, from the control member
(member 0: "a control member (0) and 50 perturbed members (1-50)", dynamical.org catalog page).
The values are kept as the source returns them: temperatures in degree Celsius, radiation and
precipitation accumulated since the initialisation. Total cloud cover (tcc) is not taken: the
source holds NaN for it until the initialisation of 2025-11-20.
"""

import time

import dynamical_catalog
import numpy as np

SOURCE_DATASET = "ecmwf-ifs-ens-forecast-15-day-0-25-degree-virtual"
CONTROL_MEMBER = 0
LEAD_HOURS = np.arange(0, 145, 3)

# name in the ERA5 / ERA5-Land stores -> name in the source
VARIABLES = {
    "sp": "pressure_surface",
    "u10": "wind_u_10m",
    "v10": "wind_v_10m",
    "ssrd": "downward_short_wave_radiation_run_total_surface",
    "strd": "downward_long_wave_radiation_run_total_surface",
    "tp": "total_precipitation_run_total_surface",
    "tcwv": "precipitable_water_atmosphere",
    "stl1": "soil_temperature_layer_1",
    "stl2": "soil_temperature_layer_2",
    "swvl1": "volumetric_soil_moisture_layer_1",
    "swvl2": "volumetric_soil_moisture_layer_2",
    "t2m": "temperature_2m",
    "d2m": "dew_point_temperature_2m",
    "skt": "skin_temperature_surface",
}

STORE_DTYPE = np.dtype([(name, "<f4") for name in VARIABLES])
STORE_FILL_VALUE = (np.nan,) * len(VARIABLES)

N_ATTEMPTS = 6  # reads of one variable before an initialisation is given up
FIRST_WAIT_SECONDS = 30  # wait after the first failed read; doubled after every further one


def open_source():
    """The source dataset, without dask: a selection is read when its values are requested."""
    return dynamical_catalog.open(SOURCE_DATASET, chunks=None)


def check_source_grid(source, lat, lon):
    """Raise unless the source has exactly the latitudes and longitudes of the store."""
    if not np.array_equal(source["latitude"].values, lat):
        raise ValueError("the latitudes of the source differ from those of the store")
    if not np.array_equal(source["longitude"].values, lon):
        raise ValueError("the longitudes of the source differ from those of the store")


def source_units(source):
    """{store variable: unit in the source}."""
    units = {}
    for name, source_name in VARIABLES.items():
        units[name] = source[source_name].attrs["units"]
    return units


def read_variable(source, source_name, init):
    """All lead times of one variable of the control forecast of one initialisation.

    Returns:
        float64 array (n_leads, n_lat, n_lon).
    """
    field = source[source_name].sel(init_time=init, ensemble_member=CONTROL_MEMBER)
    field = field.sel(lead_time=LEAD_HOURS.astype("timedelta64[h]"))
    return field.values


def read_variable_with_retry(source, source_name, init):
    """read_variable, repeated after a wait when the read fails (the bucket throttles requests).

    Returns:
        values: As from read_variable.
        n_failed: Number of failed reads before the one that succeeded.
    """
    wait_seconds = FIRST_WAIT_SECONDS
    for attempt in range(1, N_ATTEMPTS + 1):
        try:
            return read_variable(source, source_name, init), attempt - 1
        except Exception as error:
            if attempt == N_ATTEMPTS:
                raise
            print(f"{init} {source_name}: read {attempt} failed ({error!r}), next try in {wait_seconds} s", flush=True)
            time.sleep(wait_seconds)
            wait_seconds = wait_seconds * 2


def init_values(source, init):
    """Store values of one initialisation.

    Returns:
        values: Struct array (STORE_DTYPE) of shape (n_leads, n_lat, n_lon).
        read_seconds: {variable: seconds to read all its leads, waits after failed reads included}.
        n_failed: Number of failed reads over all variables.
    """
    n_lat = source["latitude"].size
    n_lon = source["longitude"].size
    values = np.empty((LEAD_HOURS.size, n_lat, n_lon), dtype=STORE_DTYPE)
    read_seconds = {}
    n_failed = 0
    for name, source_name in VARIABLES.items():
        start_time = time.perf_counter()
        values[name], n_failed_variable = read_variable_with_retry(source, source_name, init)
        read_seconds[name] = time.perf_counter() - start_time
        n_failed = n_failed + n_failed_variable
    return values, read_seconds, n_failed


def empty_fields(values):
    """Variables and lead times whose field holds no value at all.

    Args:
        values: Struct array (n_leads, n_lat, n_lon), as from init_values.

    Returns:
        List of "<variable> <lead>h", empty when every field has values.
    """
    empty = []
    for name in values.dtype.names:
        for position, lead in enumerate(LEAD_HOURS):
            if np.isnan(values[name][position]).all():
                empty.append(f"{name} {lead}h")
    return empty
