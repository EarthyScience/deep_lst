"""The forcing source era5_degraded (deep_lst/dataset/forcing_sources.py).

Covered:
  - instantaneous variables: the values at the stamps after the init are the stored ones,
    bit for bit; the hours between are linear
  - accumulated variables: the 3-hour totals are conserved in physical units; shortwave
    radiation stays zero at night
  - gate: with the override, every hour up to and including the init is the plain sample,
    bit for bit, and only the hours after the init come from the source
  - an init off the 3-hour grid, hours past the preload axis and a variable that was not
    built raise LookupError; a variable the source cannot degrade is refused at build time
"""

import numpy as np
import pytest
import torch

from deep_lst.dataset.dataset import STORE_EPOCH_OFFSET, MultimodalDataset
from deep_lst.dataset.forcing_sources import PRELOAD_FIRST_HOUR, build_era5_degraded
from deep_lst.dataset.overrides import build_overrides
from deep_lst.preprocessing.forcing_disaggregation import shortwave_weights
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
