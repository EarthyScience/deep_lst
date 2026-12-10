"""Overrides of the inputs of a sample (deep_lst/dataset/overrides.py).

Covered:
  - without overrides the dataset serves the stored windows, as views of the preload
  - persist_init: the value at init is held, a gap at init falls back to the last finite hour,
    a lookback without a finite value leaves the rollout missing, the daily leaf is held too
  - the lookback, the other variables and the preload itself stay as they are
  - the packed batch: step input and forcing history carry the same override
  - source: the hours after init come from the forcing source; a missing init, a wrong
    length and a value that is not finite raise; a source is built once
  - state modes: climatology replaces the state up to and including the init, mask leaves the
    lookback missing and starts from the climatology; the hours after the init stay as stored,
    the unchanged channel is kept as <var>_observed and packed into y_obs; a missing
    climatology stays missing; the climatology is built once for state and forcing entries
  - the config validation refuses what cannot be overridden, before any data is read
  - split_views hands the overrides to every view, and no key without them
  - every variant of the campaign review_future_inputs passes the config validation
"""

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from deep_lst.dataset import overrides as overrides_module
from deep_lst.dataset.collator import Collator
from deep_lst.dataset.dataset import STORE_EPOCH_OFFSET, MultimodalDataset
from deep_lst.dataset.forcing_sources import ClimatologySource
from deep_lst.dataset.overrides import Override, build_overrides, check_overrides
from deep_lst.utils.config import get_packing_keys, split_views, validate_config

CONF_DIR = Path(__file__).resolve().parents[1] / "conf"
N_HOURS = 96
LOOKBACK = 6
HORIZON = 5
INIT_SLOT = LOOKBACK
INIT_HOURS = (30, 54)  # hours on the preload axis: 06 UTC of the second and of the third day
VIEW = {
    "era5_land": {"inputs": ["swvl1", "stl1"], "context_vars": ["swvl1", "stl1"]},
    "seviri": {"inputs": ["FVC", "DEM"], "prognostics": ["LST"], "context_vars": ["LST"]},
}


def stored_columns():
    """Two cells per modality. A value encodes its variable, its cell and its hour:
    1000 * (variable number + 1) + 100 * cell + hour; FVC holds the day, repeated over its hours."""
    hours = torch.arange(N_HOURS, dtype=torch.float32)
    cells = torch.arange(2, dtype=torch.float32)
    hourly = 100 * cells[:, None] + hours[None, :]
    daily = 100 * cells[:, None] + torch.div(hours, 24, rounding_mode="floor")[None, :]
    soil = torch.stack([1000 + hourly, 2000 + hourly], dim=-1)  # swvl1, stl1
    columns = {
        "era5_land": {"data": soil},
        "seviri": {
            "data": (3000 + hourly).unsqueeze(-1),
            "data_daily": (4000 + daily).unsqueeze(-1),
            "data_static": torch.tensor([[5.0], [6.0]]),
        },
    }
    return columns


def make_dataset(columns, overrides=None):
    var_names = {
        "era5_land": {"data": ["swvl1", "stl1"]},
        "seviri": {"data": ["LST"], "data_daily": ["FVC"], "data_static": ["DEM"]},
    }
    inverse = {"era5_land": np.array([0, 1]), "seviri": np.array([0, 1])}
    cell_lonlat = {"era5_land": np.array([[20.0, 5.0], [21.0, 6.0]]), "seviri": np.array([[20.0, 5.0], [21.0, 6.0]])}
    indices = []
    for init_hour in INIT_HOURS:
        for anchor in (0, 1):
            indices.append((anchor, STORE_EPOCH_OFFSET + init_hour))
    return MultimodalDataset(
        columns,
        inverse,
        var_names,
        cell_lonlat,
        np.array(indices),
        n_spatial=2,
        lookback={"era5_land": LOOKBACK, "seviri": LOOKBACK},
        horizon={"era5_land": HORIZON, "seviri": HORIZON},
        computed_stats={"era5_land": {"solar_zenith": (0.0, 1.0)}, "seviri": {"solar_zenith": (0.0, 1.0)}},
        quality_mask={"era5_land": None, "seviri": None},
        overrides=overrides,
    )


def persist(modality, variables):
    return {modality: [Override(modality, variables, "persist_init")]}


def assert_identical(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


def shares_storage(first, second):
    return first.untyped_storage().data_ptr() == second.untyped_storage().data_ptr()


def stored_window(columns, modality, leaf, channel, cell, init_hour):
    return columns[modality][leaf][cell, init_hour - LOOKBACK : init_hour + HORIZON + 1, channel]


# ── no override ───────────────────────────────────────────────────────────────


def test_without_overrides_the_stored_windows_are_served():
    columns = stored_columns()
    plain = make_dataset(columns)
    empty = make_dataset(columns, overrides={})

    for index, (init_hour, cell) in enumerate([(30, 0), (30, 1), (54, 0), (54, 1)]):
        sample = plain[index]
        assert_identical(
            sample["era5_land", "swvl1"].flatten(), stored_window(columns, "era5_land", "data", 0, cell, init_hour)
        )
        assert_identical(
            sample["seviri", "FVC"].flatten(), stored_window(columns, "seviri", "data_daily", 0, cell, init_hour)
        )
        for key in sample.keys(include_nested=True, leaves_only=True):
            assert_identical(empty[index][key], sample[key])
    # a window is a view of the preload: nothing was copied on the way
    assert shares_storage(plain[0]["era5_land", "swvl1"], columns["era5_land"]["data"])
    assert build_overrides(None, {}, None, {}) == {}
    assert build_overrides([], {}, None, {}) == {}


# ── persist_init ──────────────────────────────────────────────────────────────


def test_persist_init_holds_the_value_at_the_init_time():
    columns = stored_columns()
    untouched = stored_columns()
    plain = make_dataset(columns)
    held = make_dataset(columns, persist("era5_land", ["swvl1"]))

    for index in range(4):
        stored = plain[index]["era5_land", "swvl1"].flatten()
        changed = held[index]["era5_land", "swvl1"].flatten()
        assert_identical(changed[: INIT_SLOT + 1], stored[: INIT_SLOT + 1])
        assert_identical(changed[INIT_SLOT + 1 :], stored[INIT_SLOT].repeat(HORIZON))
        # the variable next to it and the other modality are served as stored
        assert_identical(held[index]["era5_land", "stl1"], plain[index]["era5_land", "stl1"])
        assert_identical(held[index]["seviri", "LST"], plain[index]["seviri", "LST"])
    # the overridden channel is a copy, the preload is not written
    assert not shares_storage(held[0]["era5_land", "swvl1"], columns["era5_land"]["data"])
    assert_identical(columns["era5_land"]["data"], untouched["era5_land"]["data"])


def test_persist_init_falls_back_to_the_last_finite_hour_before_a_gap_at_init():
    columns = stored_columns()
    columns["era5_land"]["data"][0, 29:31, 0] = float("nan")  # the init hour 30 and the hour before
    held = make_dataset(columns, persist("era5_land", ["swvl1"]))

    changed = held[0]["era5_land", "swvl1"].flatten()

    assert_identical(changed[INIT_SLOT + 1 :], torch.full((HORIZON,), 1028.0))  # hour 28 of cell 0
    assert torch.isnan(changed[INIT_SLOT - 1 : INIT_SLOT + 1]).all()  # the gap itself stays a gap


def test_persist_init_without_a_finite_value_in_the_lookback_leaves_the_rollout_missing():
    columns = stored_columns()
    columns["era5_land"]["data"][0, 30 - LOOKBACK : 31, 0] = float("nan")
    held = make_dataset(columns, persist("era5_land", ["swvl1"]))

    changed = held[0]["era5_land", "swvl1"].flatten()

    assert torch.isnan(changed).all()
    assert torch.isfinite(held[2]["era5_land", "swvl1"]).all()  # the next init of the same cell is not affected


def test_persist_init_holds_the_daily_leaf_at_the_value_of_the_init_day():
    columns = stored_columns()
    # the init at hour 54 with a horizon of 30 hours would cross into the fourth day
    dataset = make_dataset(columns, persist("seviri", ["FVC"]))
    dataset.horizon["seviri"] = 30
    dataset.horizon["era5_land"] = 30

    changed = dataset[3]["seviri", "FVC"].flatten()

    init_day_value = 4000 + 100 * 1 + 2  # cell 1, third day
    assert_identical(changed[INIT_SLOT + 1 :], torch.full((30,), float(init_day_value)))
    stored = columns["seviri"]["data_daily"][1, 54 + 1 : 54 + 31, 0]
    assert stored.max() == init_day_value + 1  # the store itself moves on to the next day


def test_the_step_input_and_the_forcing_history_carry_the_same_override():
    columns = stored_columns()
    collator = Collator("mlp", get_packing_keys(VIEW))
    plain = collator([make_dataset(columns)[index] for index in range(4)])
    held = collator([make_dataset(columns, persist("era5_land", ["swvl1"]))[index] for index in range(4)])
    packing = get_packing_keys(VIEW)
    input_channel = packing["input_keys"].index(("era5_land", "swvl1"))
    context_channel = packing["forcing_context_keys"].index(("era5_land", "swvl1"))

    step_input = held["X_dyn"][:, :, 0, 0, input_channel]
    history = held["X_dyn_ctx"][:, :, 0, 0, context_channel]

    assert_identical(step_input, history)
    assert_identical(step_input[:, INIT_SLOT + 1 :], step_input[:, INIT_SLOT : INIT_SLOT + 1].expand(-1, HORIZON))
    assert not torch.equal(step_input, plain["X_dyn"][:, :, 0, 0, input_channel])
    # every other packed channel, and the state, are those of the stored inputs
    other_inputs = [channel for channel in range(len(packing["input_keys"])) if channel != input_channel]
    assert_identical(held["X_dyn"][..., other_inputs], plain["X_dyn"][..., other_inputs])
    assert_identical(held["y_prog"], plain["y_prog"])


# ── source ────────────────────────────────────────────────────────────────────


class SyntheticSource:
    """A forcing source by init time: it knows the init at hour 30 only. A value encodes the
    variable, the row and the lead: 7000 + 100 * row + lead for swvl1, 8000 + ... for stl1."""

    offsets = {"swvl1": 7000.0, "stl1": 8000.0}
    known_init = STORE_EPOCH_OFFSET + 30

    def __init__(self):
        self.calls = []

    def window(self, modality, variable, row, init_hour, horizon):
        self.calls.append((modality, variable, row, init_hour, horizon))
        if init_hour != self.known_init:
            raise LookupError(f"no forecast initialised at hour {init_hour}")
        leads = torch.arange(1, horizon + 1, dtype=torch.float32)
        return self.offsets[variable] + 100 * row + leads


BUILT = []


def build_synthetic_source(shared, paths, view):
    source = SyntheticSource()
    BUILT.append((shared, paths, view, source))
    return source


@pytest.fixture
def synthetic_source(monkeypatch):
    BUILT.clear()
    monkeypatch.setitem(overrides_module.SOURCE_BUILDERS, "synthetic", build_synthetic_source)
    return BUILT


def source_entries():
    return [{"modality": "era5_land", "variables": ["swvl1", "stl1"], "mode": "source", "source": "synthetic"}]


def test_source_replaces_the_hours_after_the_init_time(synthetic_source):
    columns = stored_columns()
    shared = {"spatial": "tiny", "fingerprint": "abc"}
    built = build_overrides(source_entries(), shared, "the paths", VIEW)
    plain = make_dataset(columns)
    forced = make_dataset(columns, built)

    sample = forced[1]  # init hour 30, cell 1

    leads = torch.arange(1, HORIZON + 1, dtype=torch.float32)
    for variable, offset in (("swvl1", 7000.0), ("stl1", 8000.0)):
        changed = sample["era5_land", variable].flatten()
        stored = plain[1]["era5_land", variable].flatten()
        assert_identical(changed[: INIT_SLOT + 1], stored[: INIT_SLOT + 1])
        assert_identical(changed[INIT_SLOT + 1 :], offset + 100 + leads)
    # the builder got the preload, the paths and the view; the source the sample's place
    assert synthetic_source[0][:3] == (shared, "the paths", VIEW)
    source = synthetic_source[0][3]
    assert source.calls[0] == ("era5_land", "swvl1", 1, STORE_EPOCH_OFFSET + 30, HORIZON)


def test_source_that_does_not_cover_the_init_raises(synthetic_source):
    forced = make_dataset(stored_columns(), build_overrides(source_entries(), {}, None, VIEW))

    with pytest.raises(LookupError, match="no forecast initialised"):
        forced[2]  # init hour 54: the stored forcing must not be served in its place


def test_source_values_must_cover_the_horizon_and_be_finite(synthetic_source, monkeypatch):
    forced = make_dataset(stored_columns(), build_overrides(source_entries(), {}, None, VIEW))
    source = synthetic_source[0][3]

    def too_short(modality, variable, row, init_hour, horizon):
        return torch.zeros(horizon - 1)

    def with_a_gap(modality, variable, row, init_hour, horizon):
        values = torch.zeros(horizon)
        values[2] = float("nan")
        return values

    monkeypatch.setattr(source, "window", too_short)
    with pytest.raises(ValueError, match=f"expected {HORIZON} hours"):
        forced[0]
    monkeypatch.setattr(source, "window", with_a_gap)
    with pytest.raises(ValueError, match="not finite"):
        forced[0]


def test_a_source_is_built_once_and_can_be_named_by_its_import_path(monkeypatch):
    BUILT.clear()
    import_path = f"{__name__}:build_synthetic_source"
    monkeypatch.setitem(overrides_module.SOURCE_BUILDERS, "synthetic", import_path)
    entries = [
        {"modality": "era5_land", "variables": ["swvl1"], "mode": "source", "source": "synthetic"},
        {"modality": "era5_land", "variables": ["stl1"], "mode": "source", "source": "synthetic"},
    ]

    built = build_overrides(entries, {}, None, VIEW)

    assert len(BUILT) == 1
    first, second = built["era5_land"]
    assert first.source is second.source
    assert first.variables == ["swvl1"] and second.variables == ["stl1"]


# ── state modes ───────────────────────────────────────────────────────────────

MISSING_CLIMATOLOGY = (1, 26)  # (row, preload hour) without a climatology: 02 UTC of day 2


def synthetic_climatology():
    """A ClimatologySource on the 96 hours of the test preload. The climatology of LST at
    preload hour h of row r is 9000 + 100 * r + h, except at MISSING_CLIMATOLOGY; that of
    era5_land.swvl1 is 6000 + 100 * r + h."""
    hours_on_axis = torch.arange(N_HOURS)
    days = 1 + torch.div(hours_on_axis, 24, rounding_mode="floor")
    hours = hours_on_axis % 24
    tables = {}
    for modality, variable, offset in (("seviri", "LST", 9000.0), ("era5_land", "swvl1", 6000.0)):
        table = torch.full((367, 24, 2), float("nan"))
        for row in (0, 1):
            table[days, hours, row] = offset + 100 * row + hours_on_axis.float()
        tables[modality] = {variable: table}
    row, hour = MISSING_CLIMATOLOGY
    tables["seviri"]["LST"][days[hour], hours[hour], row] = float("nan")
    return ClimatologySource(tables, days, hours, STORE_EPOCH_OFFSET, [2015])


@pytest.fixture
def climatology_builds(monkeypatch):
    builds = []

    def build_climatology(shared, paths, view):
        builds.append(view)
        return synthetic_climatology()

    monkeypatch.setitem(overrides_module.SOURCE_BUILDERS, "climatology", build_climatology)
    return builds


def state_entries(mode):
    return [{"modality": "seviri", "variables": ["LST"], "mode": mode}]


def state_dataset(mode):
    return make_dataset(stored_columns(), build_overrides(state_entries(mode), {}, None, VIEW))


SAMPLES = [(30, 0), (30, 1), (54, 0), (54, 1)]  # (init hour, row) of the four samples


def test_climatology_replaces_the_state_up_to_and_including_the_init(climatology_builds):
    plain = make_dataset(stored_columns())
    changed = state_dataset("climatology")

    for index, (init_hour, row) in enumerate(SAMPLES):
        sample = changed[index]
        stored = plain[index]["seviri", "LST"].flatten()
        lst = sample["seviri", "LST"].flatten()
        hours = torch.arange(init_hour - LOOKBACK, init_hour + 1, dtype=torch.float32)
        expected = 9000 + 100 * row + hours
        if row == MISSING_CLIMATOLOGY[0]:
            expected[hours == MISSING_CLIMATOLOGY[1]] = float("nan")
        assert_identical(lst[: INIT_SLOT + 1], expected)
        assert_identical(lst[INIT_SLOT + 1 :], stored[INIT_SLOT + 1 :])  # the targets
        assert_identical(sample["seviri", "LST_observed"].flatten(), stored)
        for key in plain[index].keys(include_nested=True, leaves_only=True):
            if key != ("seviri", "LST"):
                assert_identical(sample[key], plain[index][key])


def test_mask_leaves_the_lookback_missing_and_starts_from_the_climatology(climatology_builds):
    plain = make_dataset(stored_columns())
    changed = state_dataset("mask")

    for index, (init_hour, row) in enumerate(SAMPLES):
        lst = changed[index]["seviri", "LST"].flatten()
        stored = plain[index]["seviri", "LST"].flatten()
        assert torch.isnan(lst[:INIT_SLOT]).all()
        assert lst[INIT_SLOT].item() == 9000 + 100 * row + init_hour
        assert_identical(lst[INIT_SLOT + 1 :], stored[INIT_SLOT + 1 :])
        assert_identical(changed[index]["seviri", "LST_observed"].flatten(), stored)


def test_a_missing_climatology_stays_missing(climatology_builds):
    lst = state_dataset("climatology")[1]["seviri", "LST"].flatten()  # init hour 30, row 1

    slot = MISSING_CLIMATOLOGY[1] - (30 - LOOKBACK)
    assert torch.isnan(lst[slot])
    assert torch.isfinite(lst[: INIT_SLOT + 1]).sum() == LOOKBACK


def test_the_packed_batch_keeps_the_observed_state_as_y_obs(climatology_builds):
    columns = stored_columns()
    state_view = {**VIEW, "overrides": state_entries("climatology")}
    packing = get_packing_keys(state_view)
    plain = Collator("mlp", get_packing_keys(VIEW))([make_dataset(columns)[index] for index in range(4)])
    changed = Collator("mlp", packing)([state_dataset("climatology")[index] for index in range(4)])

    assert packing["observed_keys"] == [("seviri", "LST_observed")]
    assert "observed_keys" not in get_packing_keys(VIEW)
    assert "y_obs" not in plain.keys()
    assert_identical(changed["y_obs"], plain["y_prog"])
    assert_identical(changed["y_prog"][:, INIT_SLOT + 1 :], plain["y_prog"][:, INIT_SLOT + 1 :])
    assert not torch.equal(changed["y_prog"][:, INIT_SLOT], plain["y_prog"][:, INIT_SLOT])
    assert_identical(changed["X_dyn"], plain["X_dyn"])
    assert_identical(changed["X_dyn_ctx"], plain["X_dyn_ctx"])


def test_state_and_forcing_entries_share_one_climatology(climatology_builds):
    entries = [
        *state_entries("mask"),
        {"modality": "era5_land", "variables": ["swvl1"], "mode": "source", "source": "climatology"},
    ]

    built = build_overrides(entries, {}, None, VIEW)
    forced = make_dataset(stored_columns(), built)

    assert len(climatology_builds) == 1
    assert built["seviri"][0].source is built["era5_land"][0].source
    swvl1 = forced[3]["era5_land", "swvl1"].flatten()  # init hour 54, row 1
    leads = torch.arange(55, 55 + HORIZON, dtype=torch.float32)
    assert_identical(swvl1[INIT_SLOT + 1 :], 6000 + 100 + leads)
    assert "swvl1_observed" not in forced[3]["era5_land"].keys()  # only a state mode keeps it


# ── config ────────────────────────────────────────────────────────────────────


def train_config(overrides):
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base="1.3"):
        composed = compose(config_name="train")
    config = OmegaConf.to_container(composed, resolve=True)
    config["overrides"] = overrides
    return config


def test_default_config_has_no_overrides_and_views_without_the_key():
    config = train_config([])
    assert "overrides" in config

    check_overrides(config)
    views = split_views(config)

    assert all("overrides" not in view for view in views.values())


def test_overrides_reach_every_view():
    entries = [{"modality": "era5_land", "variables": ["swvl1", "swvl2"], "mode": "persist_init"}]
    config = train_config(entries)

    validate_config(config)
    views = split_views(config)

    assert [view["overrides"] for view in views.values()] == [entries, entries, entries]
    assert get_packing_keys(views["test"]) == get_packing_keys(split_views(train_config([]))["test"])


@pytest.mark.parametrize(
    "entry, message",
    [
        ({"modality": "seviri", "variables": ["DEM"], "mode": "persist_init"}, "is static"),
        ({"modality": "seviri", "variables": ["LANDCOV"], "mode": "persist_init"}, "is static"),
        ({"modality": "era5", "variables": ["solar_zenith"], "mode": "persist_init"}, "not read from a store"),
        ({"modality": "seviri", "variables": ["LST"], "mode": "persist_init"}, "state of the model"),
        ({"modality": "glofas_v4", "variables": ["dis24"], "mode": "persist_init"}, "not a modality of the run"),
        ({"modality": "era5", "variables": ["no_such"], "mode": "persist_init"}, "not read from a store"),
        ({"modality": "era5_land", "variables": ["skt"], "mode": "persist_init"}, "not an input of the run"),
        ({"modality": "era5", "variables": [], "mode": "persist_init"}, "no variables"),
        ({"modality": "era5", "variables": ["tp"], "mode": "hold"}, "mode must be one of"),
        ({"modality": "era5", "variables": ["tp"]}, "mode must be one of"),
        ({"modality": "era5", "variables": ["tp"], "mode": "persist_init", "source": "x"}, "unknown \\['source'\\]"),
        ({"modality": "era5", "variables": ["tp"], "mode": "source"}, "missing \\['source'\\]"),
        ({"modality": "era5", "variables": ["tp"], "mode": "source", "source": "nowhere"}, "no forcing source"),
        ({"modality": "seviri", "variables": ["LST"], "mode": "source", "source": "climatology"}, "state of the model"),
        ({"modality": "era5", "variables": ["tp"], "mode": "climatology"}, "not a state of the model"),
        ({"modality": "seviri", "variables": ["FVC"], "mode": "mask"}, "not a state of the model"),
        ({"modality": "seviri", "variables": ["LST"], "mode": "mask", "source": "x"}, "unknown \\['source'\\]"),
    ],
)
def test_overrides_that_cannot_be_served_are_refused_with_the_config(entry, message):
    config = train_config([entry])

    with pytest.raises(ValueError, match=message):
        validate_config(config)


def test_the_overrides_of_the_review_are_accepted():
    campaign = yaml.safe_load((CONF_DIR / "campaign" / "review_future_inputs.yaml").read_text())

    for variant, settings in campaign["variants"].items():
        validate_config(train_config(settings["overrides"]))
