"""The forcing sources era5_degraded, ifs_control and climatology (deep_lst/dataset/forcing_sources.py).

Covered:
  - instantaneous variables: the values at the stamps after the init are the stored ones,
    bit for bit; the hours between are linear
  - accumulated variables: the 3-hour totals are conserved in physical units; shortwave
    radiation stays zero at night
  - gate: with the override, every hour up to and including the init is the plain sample,
    bit for bit, and only the hours after the init come from the source
  - an init off the 3-hour grid, hours past the preload axis and a variable that was not
    built raise LookupError; a variable the source cannot degrade is refused at build time
  - ifs_control (synthetic IFS store): the inits are those of the split; at the leads the
    values are the store values in the units of the stores, normalised; the 0.1° ERA5-Land
    cell reads the 0.25° cell it lies in; precipitation keeps its 3-hour totals in metres;
    up to the init the sample is the plain one; a missing init, a horizon past 144 h and an
    init that was not built are refused
  - climatology: built from the years before the year of the first init only (from start_time
    or the temporal index file), per (day of year, UTC hour) the mean of the ±7-day window,
    circular over the year end, normalised with the statistics of the run; window() returns
    the hours after the init; what it cannot serve is refused or raises
"""

import numpy as np
import pandas as pd
import pytest
import torch

from deep_lst.dataset.dataset import STORE_EPOCH_OFFSET, MultimodalDataset
from deep_lst.dataset.forcing_sources import (
    PRELOAD_FIRST_HOUR,
    build_climatology,
    build_era5_degraded,
    build_ifs_control,
)
from deep_lst.dataset.overrides import build_overrides
from deep_lst.preprocessing.forcing_disaggregation import shortwave_weights
from deep_lst.stores import T1H
from deep_lst.utils.io import ExperimentPaths
from deep_lst.utils.statistics import write_statistics

N_HOURS = 96
LOOKBACK = 6
HORIZON = 7
INIT_HOURS = (30, 54)  # hours on the preload axis: 06 UTC of the second and of the third day
ERA5_VARIABLES = ["sp", "tp", "ssrd"]
STATISTICS = {"sp": (95000.0, 5000.0), "tp": (1.0e-4, 5.0e-4), "ssrd": (8.0e5, 1.1e6)}
CELL_LONLAT = np.array([[0.0, 14.0], [25.0, -20.0]])
STATS_TAG = "tiny"


def physical_series():
    """(2 cells, N_HOURS, 3) physical values of sp, tp, ssrd; ssrd follows the sun."""
    rng = np.random.default_rng(3)
    sp = rng.uniform(90000.0, 100000.0, size=(2, N_HOURS))
    tp = rng.uniform(0.0, 2.0e-3, size=(2, N_HOURS))
    sun = shortwave_weights(CELL_LONLAT[:, 1], CELL_LONLAT[:, 0], PRELOAD_FIRST_HOUR, N_HOURS)
    ssrd = 3.0e6 * sun * rng.uniform(0.3, 1.0, size=(2, N_HOURS))  # clouds
    return np.stack([sp, tp, ssrd], axis=-1)


def normalise(physical):
    means = np.array([STATISTICS[variable][0] for variable in ERA5_VARIABLES], dtype=np.float32)
    stds = np.array([STATISTICS[variable][1] for variable in ERA5_VARIABLES], dtype=np.float32)
    return (physical.astype(np.float32) - means) / stds


def denormalise(values, variable):
    mean, std = STATISTICS[variable]
    return np.asarray(values, dtype=np.float64) * np.float64(np.float32(std)) + np.float64(np.float32(mean))


def make_shared():
    columns = {
        "era5": {"data": torch.from_numpy(normalise(physical_series()))},
        "seviri": {"data": torch.arange(2 * N_HOURS, dtype=torch.float32).reshape(2, N_HOURS, 1)},
    }
    return {
        "columns": columns,
        "inverse": {"era5": np.array([0, 1]), "seviri": np.array([0, 1])},
        "var_names": {"era5": {"data": list(ERA5_VARIABLES)}, "seviri": {"data": ["LST"]}},
        "cell_lonlat": {"era5": CELL_LONLAT, "seviri": CELL_LONLAT},
        "spatial": STATS_TAG,
        "fingerprint": "abc",
    }


@pytest.fixture
def paths(tmp_path):
    means = [STATISTICS[variable][0] for variable in ERA5_VARIABLES]
    stds = [STATISTICS[variable][1] for variable in ERA5_VARIABLES]
    group = {"variables": ERA5_VARIABLES, "mean": means, "std": stds, "min": means, "max": means}
    paths = ExperimentPaths(assets_root=tmp_path)
    stats_zarr = paths.stats_zarr_path("era5", STATS_TAG)
    stats_zarr.parent.mkdir(parents=True)
    write_statistics(stats_zarr, {"data": group})
    return paths


def entries(variables=ERA5_VARIABLES, modality="era5"):
    return [{"modality": modality, "variables": list(variables), "mode": "source", "source": "era5_degraded"}]


def view(overrides, transform=None):
    return {"stats_spatial": STATS_TAG, "overrides": overrides, "era5": {"transform": transform}}


def make_dataset(shared, overrides=None):
    indices = []
    for init_hour in INIT_HOURS:
        for anchor in (0, 1):
            indices.append((anchor, STORE_EPOCH_OFFSET + init_hour))
    return MultimodalDataset(
        shared["columns"],
        shared["inverse"],
        shared["var_names"],
        shared["cell_lonlat"],
        np.array(indices),
        n_spatial=2,
        lookback={"era5": LOOKBACK, "seviri": LOOKBACK},
        horizon={"era5": HORIZON, "seviri": HORIZON},
        computed_stats={"era5": {"solar_zenith": (0.0, 1.0)}, "seviri": {"solar_zenith": (0.0, 1.0)}},
        quality_mask={"era5": None, "seviri": None},
        overrides=overrides,
    )


def assert_identical(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


def test_preload_axis_and_inits_lie_on_the_3_hour_grid():
    assert PRELOAD_FIRST_HOUR == STORE_EPOCH_OFFSET
    assert PRELOAD_FIRST_HOUR % 3 == 0
    assert all(init_hour % 3 == 0 for init_hour in INIT_HOURS)


# ── the degraded series ───────────────────────────────────────────────────────


def test_instantaneous_values_at_the_stamps_are_the_stored_ones(paths):
    shared = make_shared()
    source = build_era5_degraded(shared, paths, view(entries()))
    stored = shared["columns"]["era5"]["data"][:, :, 0]  # sp, normalised

    init_hour = 30
    values = source.window("era5", "sp", 1, PRELOAD_FIRST_HOUR + init_hour, HORIZON)  # hours 31 ... 37

    assert values.shape == (HORIZON,)
    for stamp in (33, 36):
        assert_identical(values[stamp - init_hour - 1], stored[1, stamp])
    at_init = stored[1, 30]
    at_first_stamp = stored[1, 33]
    expected = torch.stack([(2 * at_init + at_first_stamp) / 3, (at_init + 2 * at_first_stamp) / 3])
    torch.testing.assert_close(values[:2], expected)


@pytest.mark.parametrize("variable", ["tp", "ssrd"])
def test_accumulated_totals_are_conserved_in_physical_units(paths, variable):
    shared = make_shared()
    source = build_era5_degraded(shared, paths, view(entries()))
    channel = ERA5_VARIABLES.index(variable)
    stored = denormalise(shared["columns"]["era5"]["data"][:, :, channel].numpy(), variable)

    for row in (0, 1):
        degraded = denormalise(source.series["era5"][variable][row].numpy(), variable)
        for block_end in range(3, N_HOURS, 3):  # 3-hour blocks ending at 03, 06, ... UTC
            block = slice(block_end - 2, block_end + 1)
            np.testing.assert_allclose(degraded[block].sum(), stored[row, block].sum(), rtol=1e-5, atol=1e-6)


def test_shortwave_stays_dark_at_night(paths):
    shared = make_shared()
    source = build_era5_degraded(shared, paths, view(entries()))
    sun = shortwave_weights(CELL_LONLAT[:, 1], CELL_LONLAT[:, 0], PRELOAD_FIRST_HOUR, N_HOURS)
    degraded = source.series["era5"]["ssrd"].numpy()
    stored = shared["columns"]["era5"]["data"][:, :, ERA5_VARIABLES.index("ssrd")].numpy()

    night = (sun == 0.0) & np.isfinite(degraded)
    assert night.sum() > 20
    # zero radiation in normalised units, as the store holds it (to float32 rounding)
    np.testing.assert_allclose(degraded[night], stored[night], rtol=0, atol=1e-6)


def test_only_the_requested_variables_are_built(paths):
    source = build_era5_degraded(make_shared(), paths, view(entries(["sp"])))

    assert list(source.series) == ["era5"]
    assert list(source.series["era5"]) == ["sp"]
    with pytest.raises(LookupError, match="not built"):
        source.window("era5", "tp", 0, PRELOAD_FIRST_HOUR + 30, HORIZON)


# ── the gate: the lookback stays as stored ────────────────────────────────────


def test_up_to_the_init_the_sample_is_the_plain_one(paths):
    shared = make_shared()
    plain = make_dataset(shared)
    overrides = entries()
    forced = make_dataset(shared, build_overrides(overrides, shared, paths, view(overrides)))
    source = build_era5_degraded(shared, paths, view(overrides))

    for index, (init_hour, row) in enumerate([(30, 0), (30, 1), (54, 0), (54, 1)]):
        plain_sample = plain[index]
        forced_sample = forced[index]
        for variable in ERA5_VARIABLES:
            changed = forced_sample["era5", variable].flatten()
            stored = plain_sample["era5", variable].flatten()
            assert_identical(changed[: LOOKBACK + 1], stored[: LOOKBACK + 1])
            expected = source.window("era5", variable, row, PRELOAD_FIRST_HOUR + init_hour, HORIZON)
            assert_identical(changed[LOOKBACK + 1 :], expected)
            assert not torch.equal(changed[LOOKBACK + 1 :], stored[LOOKBACK + 1 :])
        # what is not overridden stays as it is
        assert_identical(forced_sample["seviri", "LST"], plain_sample["seviri", "LST"])
        assert_identical(forced_sample["era5", "solar_zenith"], plain_sample["era5", "solar_zenith"])


# ── refusals ──────────────────────────────────────────────────────────────────


def test_an_init_off_the_grid_and_hours_past_the_axis_raise(paths):
    source = build_era5_degraded(make_shared(), paths, view(entries()))

    with pytest.raises(LookupError, match="3-hour grid"):
        source.window("era5", "sp", 0, PRELOAD_FIRST_HOUR + 31, HORIZON)
    with pytest.raises(LookupError, match="preload axis"):
        source.window("era5", "sp", 0, PRELOAD_FIRST_HOUR + N_HOURS - 3, HORIZON)


@pytest.mark.parametrize(
    "overrides, transform, message",
    [
        (entries(["LST"], modality="seviri"), None, "is not one of"),
        (entries(["skt"]), None, "neither instantaneous nor accumulated"),
        (entries(["t2m"]), None, "not in the hourly leaf"),
        (entries(["sp"]), "signed_log1p", "value transform"),
    ],
)
def test_what_cannot_be_degraded_is_refused_when_the_dataset_is_built(paths, overrides, transform, message):
    with pytest.raises(ValueError, match=message):
        build_era5_degraded(make_shared(), paths, view(overrides, transform))


# ── climatology ───────────────────────────────────────────────────────────────

CLIM_DAYS = 366 + 31  # 2016 (a leap year) and January 2017
CLIM_HOURS = 24 * CLIM_DAYS
CLIM_STATISTICS = {"era5": {"sp": (95000.0, 5000.0)}, "seviri": {"LST": (300.0, 10.0), "FVC": (0.4, 0.2)}}


@pytest.fixture
def clim_paths(tmp_path):
    paths = ExperimentPaths(assets_root=tmp_path)
    for modality, statistics in CLIM_STATISTICS.items():
        variables = list(statistics)
        means = [statistics[variable][0] for variable in variables]
        stds = [statistics[variable][1] for variable in variables]
        group = {"variables": variables, "mean": means, "std": stds, "min": means, "max": means}
        stats_zarr = paths.stats_zarr_path(modality, STATS_TAG)
        stats_zarr.parent.mkdir(parents=True, exist_ok=True)
        write_statistics(stats_zarr, {"data": group})
    return paths


def clim_shared(sp_physical, lst_physical):
    """A preload of two cells over CLIM_HOURS: era5 sp and seviri LST hourly, FVC daily."""

    def normalised(physical, modality, variable):
        mean, std = CLIM_STATISTICS[modality][variable]
        values = (physical.astype(np.float32) - np.float32(mean)) / np.float32(std)
        return torch.from_numpy(values[..., None])

    columns = {
        "era5": {"data": normalised(sp_physical, "era5", "sp")},
        "seviri": {"data": normalised(lst_physical, "seviri", "LST"), "data_daily": torch.zeros(2, CLIM_HOURS, 1)},
    }
    return {
        "columns": columns,
        "var_names": {"era5": {"data": ["sp"]}, "seviri": {"data": ["LST"], "data_daily": ["FVC"]}},
        "spatial": STATS_TAG,
    }


def clim_view(overrides, start_time="2017-01-10", temporal=None, transform=None):
    return {
        "stats_spatial": STATS_TAG,
        "temporal": temporal,
        "start_time": start_time,
        "overrides": overrides,
        "era5": {"transform": transform},
        "seviri": {"transform": None},
    }


CLIM_ENTRIES = [
    {"modality": "era5", "variables": ["sp"], "mode": "source", "source": "climatology"},
    {"modality": "seviri", "variables": ["LST"], "mode": "climatology"},
]


def axis_calendar():
    timestamps = pd.date_range("2016-01-01", periods=CLIM_HOURS, freq="h")
    return timestamps, timestamps.day_of_year.values, timestamps.hour.values


def denormalised(modality, variable, values):
    mean, std = CLIM_STATISTICS[modality][variable]
    return np.asarray(values, dtype=np.float64) * std + mean


def test_climatology_of_a_series_without_a_season_is_its_diurnal_cycle(clim_paths):
    timestamps, _, hours = axis_calendar()
    cells = np.arange(2)[:, None]
    sp = 95000.0 + 100.0 * cells + 10.0 * hours[None, :]
    sp[:, timestamps.year == 2017] = 0.0  # the year of the inits must not enter
    shared = clim_shared(sp, np.full((2, CLIM_HOURS), 300.0))

    source = build_climatology(shared, clim_paths, clim_view(CLIM_ENTRIES))

    assert source.years == [2016]
    table = denormalised("era5", "sp", source.tables["era5"]["sp"].numpy())
    expected = 95000.0 + 100.0 * np.arange(2)[None, None, :] + 10.0 * np.arange(24)[None, :, None]
    np.testing.assert_allclose(table[1:], np.broadcast_to(expected, table[1:].shape), atol=0.05)
    assert np.isnan(table[0]).all()  # there is no day 0


@pytest.mark.parametrize("doy, hour", [(100, 13), (2, 5), (366, 23)])
def test_climatology_is_the_mean_of_the_7_day_window(clim_paths, doy, hour):
    timestamps, days, hours = axis_calendar()
    rng = np.random.default_rng(5)
    lst = rng.uniform(280.0, 330.0, size=(2, CLIM_HOURS))
    lst[rng.random(lst.shape) < 0.4] = np.nan  # clouds
    shared = clim_shared(np.full((2, CLIM_HOURS), 95000.0), lst)

    source = build_climatology(shared, clim_paths, clim_view(CLIM_ENTRIES))

    window_days = ((doy - 1 + np.arange(-7, 8)) % 366) + 1  # circular over the year end
    in_window = (timestamps.year == 2016) & (hours == hour) & np.isin(days, window_days)
    stored = denormalised("seviri", "LST", shared["columns"]["seviri"]["data"][:, :, 0].numpy())
    expected = np.nanmean(stored[:, in_window], axis=1)
    table = denormalised("seviri", "LST", source.tables["seviri"]["LST"][doy, hour].numpy())
    np.testing.assert_allclose(table, expected, atol=1e-3)


def test_climatology_window_returns_the_hours_after_the_init(clim_paths):
    _, days, hours = axis_calendar()
    shared = clim_shared(np.full((2, CLIM_HOURS), 95000.0), np.full((2, CLIM_HOURS), 300.0))
    source = build_climatology(shared, clim_paths, clim_view(CLIM_ENTRIES))
    init_hour = PRELOAD_FIRST_HOUR + 24 * 370 + 6

    window = source.window("era5", "sp", 1, init_hour, HORIZON)

    offset = init_hour - PRELOAD_FIRST_HOUR
    table = source.tables["era5"]["sp"]
    expected = torch.stack([table[days[offset + lead], hours[offset + lead], 1] for lead in range(1, HORIZON + 1)])
    assert_identical(window, expected)
    assert_identical(source.values("era5", "sp", 1, init_hour + 1, HORIZON), window)
    with pytest.raises(LookupError, match="preload axis"):
        source.window("era5", "sp", 0, PRELOAD_FIRST_HOUR + CLIM_HOURS - 3, HORIZON)
    with pytest.raises(LookupError, match="not built"):
        source.window("seviri", "FVC", 0, init_hour, HORIZON)


def test_climatology_years_come_from_the_temporal_index_file(clim_paths):
    shared = clim_shared(np.full((2, CLIM_HOURS), 95000.0), np.full((2, CLIM_HOURS), 300.0))
    index_file = clim_paths.temporal_indices_path("tiny_test")
    index_file.parent.mkdir(parents=True)
    hours_since_start = np.arange(24 * 370, 24 * 372)  # 2017-01-05 and 06, hours since 2016-01-01
    np.savez(index_file, time_indices=hours_since_start)

    source = build_climatology(shared, clim_paths, clim_view(CLIM_ENTRIES, start_time=None, temporal="tiny_test"))

    assert source.years == [2016]


@pytest.mark.parametrize(
    "overrides, start_time, transform, message",
    [
        (CLIM_ENTRIES, "2016-06-01", None, "no year before 2016"),
        (
            [{"modality": "seviri", "variables": ["FVC"], "mode": "source", "source": "climatology"}],
            "2017-01-10",
            None,
            "not in the hourly leaf",
        ),
        (CLIM_ENTRIES, "2017-01-10", "signed_log1p", "value transform"),
    ],
)
def test_what_the_climatology_cannot_serve_is_refused(clim_paths, overrides, start_time, transform, message):
    shared = clim_shared(np.full((2, CLIM_HOURS), 95000.0), np.full((2, CLIM_HOURS), 300.0))

    with pytest.raises(ValueError, match=message):
        build_climatology(shared, clim_paths, clim_view(overrides, start_time=start_time, transform=transform))


# ── ifs_control ───────────────────────────────────────────────────────────────

IFS_LEADS = np.arange(0, 145, 3)
IFS_FIELDS = ["sp", "tp", "ssrd", "t2m"]
IFS_LAT = 14.0 - 0.25 * np.arange(137)  # 14 N to 20 S
IFS_LON = 0.25 * np.arange(101)  # 0 to 25 E
IFS_INITS = [6, 30, 54, 78]  # hours on the preload axis: 06 UTC of the first four days
LAND_LONLAT = CELL_LONLAT + np.array([0.1, -0.1])  # 0.1° cells, inside the 0.25° cells of CELL_LONLAT
LAND_STATISTICS = {"t2m": (295.0, 8.0)}


def ifs_values(n_inits):
    """Forecast values of a synthetic IFS store, (n_inits, n_leads, n_lat, n_lon), in its units."""
    dtype = np.dtype([(field, "<f4") for field in IFS_FIELDS])
    shape = (n_inits, IFS_LEADS.size, IFS_LAT.size, IFS_LON.size)
    values = np.zeros(shape, dtype=dtype)
    lead_number = np.arange(IFS_LEADS.size)[None, :, None, None]
    init_number = np.arange(n_inits)[:, None, None, None]
    cell_number = np.arange(IFS_LAT.size * IFS_LON.size).reshape(IFS_LAT.size, IFS_LON.size)[None, None]
    values["sp"] = 95000.0 + 100.0 * init_number + 10.0 * lead_number + cell_number % 7
    values["tp"] = 0.4 * lead_number + 0.1 * init_number * lead_number  # mm since the init
    values["ssrd"] = 1.0e6 * lead_number  # J m-2 since the init
    values["t2m"] = 25.0 + 0.1 * lead_number - init_number + 0.001 * (cell_number % 100)
    return values


@pytest.fixture
def ifs_paths(tmp_path):
    from deep_lst.stores import writer

    paths = ExperimentPaths(assets_root=tmp_path, product_root=tmp_path)
    era5_group = {
        "variables": ERA5_VARIABLES,
        "mean": [STATISTICS[variable][0] for variable in ERA5_VARIABLES],
        "std": [STATISTICS[variable][1] for variable in ERA5_VARIABLES],
    }
    land_group = {
        "variables": ["t2m"],
        "mean": [LAND_STATISTICS["t2m"][0]],
        "std": [LAND_STATISTICS["t2m"][1]],
    }
    for modality, group in (("era5", era5_group), ("era5_land", land_group)):
        group["min"] = group["mean"]
        group["max"] = group["mean"]
        stats_zarr = paths.stats_zarr_path(modality, STATS_TAG)
        stats_zarr.parent.mkdir(parents=True, exist_ok=True)
        write_statistics(stats_zarr, {"data": group})

    inits = PRELOAD_FIRST_HOUR + np.array(IFS_INITS)
    values = ifs_values(len(IFS_INITS))
    fill_value = (np.nan,) * len(IFS_FIELDS)
    store = paths.product_store_path("ifs_ens_control_2024")
    chunk_cells = (IFS_LAT.size, IFS_LON.size)
    writer.write_product_store(
        store,
        "ifs_ens_control_2024",
        T1H,
        IFS_LAT,
        IFS_LON,
        1,
        chunk_cells,
        inits,
        values,
        fill_value,
        "synthetic",
        lead_hours=IFS_LEADS,
    )
    return paths


def ifs_shared():
    shared = make_shared()
    land_t2m = np.full((2, N_HOURS, 1), 300.0, dtype=np.float32)
    shared["columns"]["era5_land"] = {"data": torch.from_numpy((land_t2m - 295.0) / 8.0)}
    shared["inverse"]["era5_land"] = np.array([0, 1])
    shared["var_names"]["era5_land"] = {"data": ["t2m"]}
    shared["cell_lonlat"]["era5_land"] = LAND_LONLAT
    return shared


def ifs_entries():
    return [
        {"modality": "era5", "variables": list(ERA5_VARIABLES), "mode": "source", "source": "ifs_control"},
        {"modality": "era5_land", "variables": ["t2m"], "mode": "source", "source": "ifs_control"},
    ]


def ifs_view(overrides, end_time="2016-01-05T00"):
    window = {"lookback": LOOKBACK, "horizon": HORIZON, "transform": None}
    return {
        "stats_spatial": STATS_TAG,
        "overrides": overrides,
        "start_time": "2016-01-01T00",
        "end_time": end_time,
        "temporal": None,
        "init_hours": [6],
        "era5": dict(window),
        "era5_land": dict(window),
        "seviri": dict(window),
    }


def store_cell(lon, lat):
    """lat and lon index of the IFS cell nearest to a point."""
    return int(np.rint((IFS_LAT[0] - lat) / 0.25)), int(np.rint((lon - IFS_LON[0]) / 0.25))


def test_ifs_inits_are_those_of_the_split_and_the_stamps_are_the_store_values(ifs_paths):
    source = build_ifs_control(ifs_shared(), ifs_paths, ifs_view(ifs_entries()))
    assert sorted(source.init_positions) == [PRELOAD_FIRST_HOUR + hour for hour in IFS_INITS]
    values = ifs_values(len(IFS_INITS))

    init_number = 2
    init_hour = PRELOAD_FIRST_HOUR + IFS_INITS[init_number]
    for row in (0, 1):
        lat_index, lon_index = store_cell(*CELL_LONLAT[row])
        window = source.window("era5", "sp", row, init_hour, 144)
        stored = values["sp"][init_number, :, lat_index, lon_index]
        expected = (stored[1:] - np.float32(95000.0)) / np.float32(5000.0)
        assert_identical(window[2::3], torch.from_numpy(expected))  # hours 3, 6, ... are the leads

        # the 0.1° ERA5-Land cell reads the 0.25° cell it lies in, in Kelvin
        land_lat_index, land_lon_index = store_cell(*LAND_LONLAT[row])
        assert (land_lat_index, land_lon_index) == (lat_index, lon_index)
        land_window = source.window("era5_land", "t2m", row, init_hour, 144)
        stored_t2m = values["t2m"][init_number, :, lat_index, lon_index].astype(np.float64)
        kelvin = (stored_t2m[1:] + 273.15).astype(np.float32)
        expected_t2m = (kelvin - np.float32(295.0)) / np.float32(8.0)
        assert_identical(land_window[2::3], torch.from_numpy(expected_t2m))


def test_ifs_precipitation_keeps_the_3_hour_totals_in_metres(ifs_paths):
    source = build_ifs_control(ifs_shared(), ifs_paths, ifs_view(ifs_entries()))
    values = ifs_values(len(IFS_INITS))
    init_number = 1
    init_hour = PRELOAD_FIRST_HOUR + IFS_INITS[init_number]
    lat_index, lon_index = store_cell(*CELL_LONLAT[0])

    hourly = denormalise(source.window("era5", "tp", 0, init_hour, 144).numpy(), "tp")
    run_totals = values["tp"][init_number, :, lat_index, lon_index].astype(np.float64)
    expected = np.diff(run_totals) / 1000.0
    np.testing.assert_allclose(hourly.reshape(48, 3).sum(axis=1), expected, rtol=1e-5, atol=1e-9)


def test_ifs_up_to_the_init_the_sample_is_the_plain_one(ifs_paths):
    shared = make_shared()  # ERA5 and SEVIRI, as make_dataset expects
    overrides = ifs_entries()[:1]
    view_dict = ifs_view(overrides)
    plain = make_dataset(shared)
    forced = make_dataset(shared, build_overrides(overrides, shared, ifs_paths, view_dict))
    source = build_ifs_control(shared, ifs_paths, view_dict)

    for index, (init_hour, row) in enumerate([(30, 0), (30, 1), (54, 0), (54, 1)]):
        plain_sample = plain[index]
        forced_sample = forced[index]
        for variable in ERA5_VARIABLES:
            changed = forced_sample["era5", variable].flatten()
            stored = plain_sample["era5", variable].flatten()
            assert_identical(changed[: LOOKBACK + 1], stored[: LOOKBACK + 1])
            expected = source.window("era5", variable, row, PRELOAD_FIRST_HOUR + init_hour, HORIZON)
            assert_identical(changed[LOOKBACK + 1 :], expected)
        assert_identical(forced_sample["seviri", "LST"], plain_sample["seviri", "LST"])


def test_ifs_missing_inits_long_horizons_and_unbuilt_inits_are_refused(ifs_paths):
    with pytest.raises(ValueError, match="1 of 5 inits of the split have no forecast"):
        build_ifs_control(ifs_shared(), ifs_paths, ifs_view(ifs_entries(), end_time="2016-01-06T00"))

    source = build_ifs_control(ifs_shared(), ifs_paths, ifs_view(ifs_entries()))
    with pytest.raises(LookupError, match="the forecast reaches 144"):
        source.window("era5", "sp", 0, PRELOAD_FIRST_HOUR + 30, 145)
    with pytest.raises(LookupError, match="no forecast of this init"):
        source.window("era5", "sp", 0, PRELOAD_FIRST_HOUR + 33, HORIZON)
