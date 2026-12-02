"""Overrides of the inputs of a sample, relative to its init time.

An override changes stored inputs of a forecast as the dataset serves them, without touching
the preload: soil moisture held at its value at the init time, or the forcing of the rollout
taken from another source than the store. The same dataset serves training and inference, so
an override acts on both.

The config key `overrides` is a list, empty by default. One entry:

    overrides:
      - modality: era5_land
        variables: [stl1, stl2, swvl1, swvl2]
        mode: persist_init
      - modality: era5
        variables: [sp, u10, v10, ssrd, strd, tp, tcwv]
        mode: source
        source: <name of a forcing source>
      - modality: seviri
        variables: [LST]
        mode: climatology

The modes (MODES; a new mode is one function in that table):

    persist_init   after the init time the variable keeps its last finite value at or before
                   the init time, searched within the lookback
    source         after the init time the variable is read from a forcing source
    climatology    a state: every hour up to and including the init time (the lookback and the
                   start state of the rollout) is the smoothed hourly climatology
    mask           a state: the hours before the init time are missing, the init time (the
                   start state) is the smoothed hourly climatology

A forcing mode (persist_init, source) takes an input of the run that is read from a store on a
time axis (the leaves `data` and `data_daily`). A state mode (climatology, mask; STATE_MODES)
takes a state of the model (a prognostic or diagnostic) on the hourly leaf `data`; it reads the
source `climatology`, built from the preload (forcing_sources.py). Static variables, computed
features, a state under a forcing mode and a forcing under a state mode are refused by
check_overrides, which runs with the config validation, before any data is read.

A state mode keeps the unchanged channel next to the changed one as <variable>_observed
(observed_name). The collator packs these into `y_obs` (get_packing_keys, `observed_keys`), and
the inference writes the observation of lead 0 from it, so the store keeps the true init
observation; its start state is the climatology, so it records every init with a forecast as
filled (deep_lst/inference/forecast.py). The hours after the init time are never changed by a
state mode: they are the targets of the forecast.

A state mode is meant for inference. Training on it is not guarded: the teacher-forcing targets
(deep_lst/losses/rollout.py) would start from the climatology at the init time, and the source
refuses a split without a year before its first init (any split that starts in 2016).

A channel is the window of one variable of one sample, a tensor (lookback + horizon + 1, 1, 1,
1) in the normalised units of the model. Its slot `lookback` is the init time. The collator
packs the step input and the forcing history of the model from the same channel, so an
override reaches both.

Forcing sources (the contract of the mode `source`)
---------------------------------------------------
A forcing source is an object with one method:

    window(modality, variable, row, init_hour, horizon) -> torch.Tensor of shape (horizon,)

    modality, variable   as in the config (the names of the stored variable it replaces)
    row                  row of the cell in the preload of the modality: the index into
                         shared["columns"][modality][<leaf>] and shared["cell_lonlat"][modality]
    init_hour            init time as an hour index on the 1970 epoch (stores.T1H); the sample's
                         `time_idx`
    horizon              number of hours wanted

    It returns the values at init_hour + 1 ... init_hour + horizon, float32, in the units the
    preload holds for that variable: normalised with the statistics of the run, after the
    transform of the modality. Every value is finite.
    It raises LookupError when it does not cover the init time or one of the leads. The stored
    forcing is never used in its place: a value that is not finite raises as well.

A source on valid time (ERA5 degraded to 3-hourly) reads the hours init_hour + 1 ... of its
series; a source by init time and lead (an IFS forecast) looks the init up and returns its
leads 1 ... horizon. Both fit the one method.

A source is made by its builder, registered under the name the config uses:

    builder(shared, paths, view) -> forcing source

    shared   the preload of the selection (MultimodalDataset.preload_shared): columns, inverse,
             var_names, cell_lonlat, anchor_ids, spatial, and `fingerprint`, the key of the
             preload cache, for a cache of the source's own
    paths    the ExperimentPaths of the run (stores, statistics, preload cache root)
    view     the dataset dict of the split (deep_lst.utils.config.split_views)

The builder is called once per dataset, so once per split; what is expensive belongs into a
cache of its own. SOURCE_BUILDERS maps the name to the builder, or to "<module>:<function>"
to import it only when the source is used.

Registered sources (deep_lst/dataset/forcing_sources.py):

    era5_degraded   ERA5 and ERA5-Land as a 3-hourly forecast would provide them, filled
                    back to hourly; inits on the 3-hour grid only
    climatology     the smoothed hourly climatology of an input on the hourly leaf, from the
                    years before the year of the first init of the split. The state modes read
                    it through its second method values(modality, variable, row, first_hour,
                    n_hours), which also returns the hours up to the init time, NaN where the
                    climatology has no value.
    ifs_control     the IFS control forecast started at the init, in the units of the stores,
                    filled back to hourly; inits of the store only (00 and 12 UTC, 2024-04-01
                    to 2024-12-31), leads to 144 h; every init of the split must be in the store
"""

import importlib
from dataclasses import dataclass

import torch

from deep_lst.dataset.preload import STATIC_LEAVES

# name of a forcing source -> its builder, or "<module>:<function>" of the builder
SOURCE_BUILDERS = {
    "era5_degraded": "deep_lst.dataset.forcing_sources:build_era5_degraded",
    "climatology": "deep_lst.dataset.forcing_sources:build_climatology",
    "ifs_control": "deep_lst.dataset.forcing_sources:build_ifs_control",
}
CLIMATOLOGY = "climatology"  # the source the state modes read
STATE_MODES = ("climatology", "mask")


@dataclass
class Window:
    """Where a sample lies: what a mode needs to know besides the channel."""

    modality: str
    row: int  # row of the cell in the preload of the modality
    init_hour: int  # init time, hour index on the 1970 epoch
    lookback: int  # the init time is slot `lookback` of a channel
    horizon: int


@dataclass
class Override:
    """One entry of the config key `overrides`, with its forcing source built."""

    modality: str
    variables: list
    mode: str
    source: object = None


# --- the modes ---


def persist_init(channel, variable, window, override):
    """The channel with every hour after the init time set to the last finite value at or
    before it. Without a finite value in the lookback the hours after init are missing."""
    init_slot = window.lookback
    history = channel[: init_slot + 1].flatten()
    finite_slots = torch.nonzero(torch.isfinite(history)).flatten()
    if len(finite_slots) > 0:
        held_value = history[finite_slots[-1]]
    else:
        held_value = float("nan")

    changed = channel.clone()  # the channel is a view into the shared preload
    changed[init_slot + 1 :] = held_value
    return changed


def from_source(channel, variable, window, override):
    """The channel with the hours after the init time read from the forcing source."""
    values = override.source.window(window.modality, variable, window.row, window.init_hour, window.horizon)
    values = torch.as_tensor(values, dtype=channel.dtype)
    what = f"{window.modality}.{variable} at init hour {window.init_hour}"
    if values.shape != (window.horizon,):
        raise ValueError(f"forcing source of {what}: expected {window.horizon} hours, got shape {tuple(values.shape)}")
    if not torch.isfinite(values).all():
        raise ValueError(f"forcing source of {what}: values that are not finite")

    changed = channel.clone()  # the channel is a view into the shared preload
    changed[window.lookback + 1 :] = values.reshape(-1, 1, 1, 1)
    return changed


def climatology_state(channel, variable, window, override):
    """The channel with every hour up to and including the init time set to the climatology."""
    first_hour = window.init_hour - window.lookback
    values = override.source.values(window.modality, variable, window.row, first_hour, window.lookback + 1)
    changed = channel.clone()  # the channel is a view into the shared preload
    changed[: window.lookback + 1] = values.to(channel.dtype).reshape(-1, 1, 1, 1)
    return changed


def mask_state(channel, variable, window, override):
    """The channel with the hours before the init time missing and the init time set to the
    climatology."""
    values = override.source.values(window.modality, variable, window.row, window.init_hour, 1)
    changed = channel.clone()  # the channel is a view into the shared preload
    changed[: window.lookback] = float("nan")
    changed[window.lookback] = values.to(channel.dtype).reshape(1, 1, 1)
    return changed


MODES = {
    "persist_init": persist_init,
    "source": from_source,
    "climatology": climatology_state,
    "mask": mask_state,
}
# keys of an entry besides modality, variables and mode
MODE_KEYS = {
    "persist_init": (),
    "source": ("source",),
    "climatology": (),
    "mask": (),
}


def observed_name(variable):
    """Name of the unchanged channel that a state mode keeps next to the changed one."""
    return f"{variable}_observed"


def state_override_keys(overrides):
    """[(modality, variable)] of the states that a state mode changes, in the order of the entries."""
    keys = []
    for entry in overrides or []:
        if entry.get("mode") not in STATE_MODES:
            continue
        for variable in entry["variables"]:
            key = (entry["modality"], variable)
            if key not in keys:
                keys.append(key)
    return keys


# --- config validation ---


def check_overrides(config):
    """Fail on an override the run cannot serve, before any data is read.

    config: a run config (conf/train.yaml layout) with sources, features and modality_ids.
    """
    overrides = config.get("overrides") or []
    for number, entry in enumerate(overrides):
        where = f"overrides[{number}]"
        mode = entry.get("mode")
        if mode not in MODES:
            raise ValueError(f"{where}: mode must be one of {list(MODES)}, got {mode!r}")
        known_keys = ("modality", "variables", "mode", *MODE_KEYS[mode])
        unknown_keys = [key for key in entry if key not in known_keys]
        missing_keys = [key for key in known_keys if key not in entry]
        if unknown_keys or missing_keys:
            raise ValueError(
                f"{where}: mode {mode} takes the keys {list(known_keys)}; unknown {unknown_keys}, "
                f"missing {missing_keys}"
            )
        if mode == "source" and entry["source"] not in SOURCE_BUILDERS:
            raise ValueError(
                f"{where}: no forcing source {entry['source']!r}; registered are {sorted(SOURCE_BUILDERS)}"
            )

        modality = entry["modality"]
        if modality not in config["modality_ids"]:
            raise ValueError(f"{where}: {modality!r} is not a modality of the run ({config['modality_ids']})")
        if not entry["variables"]:
            raise ValueError(f"{where}: no variables")
        for variable in entry["variables"]:
            check_variable(config, modality, variable, where, mode)


def check_variable(config, modality, variable, where, mode):
    """One overridden variable: under a forcing mode a stored input on a time axis that is not a
    state of the model; under a state mode a state of the model on the hourly leaf."""
    name = f"{modality}.{variable}"
    roles = config["features"].get(modality, {})
    is_state = variable in roles.get("prognostics", []) or variable in roles.get("diagnostics", [])
    if mode in STATE_MODES:
        if not is_state:
            raise ValueError(f"{where}: {name} is not a state of the model; mode {mode} changes a state")
        if variable not in config["sources"][modality]["load"].get("data", []):
            raise ValueError(f"{where}: {name} is not on the hourly leaf `data`")
        return
    if is_state:
        raise ValueError(f"{where}: {name} is a state of the model, not a forcing")

    leaf_of_variable = None
    for leaf, variables in config["sources"][modality]["load"].items():
        if variable in variables:
            leaf_of_variable = leaf
    if leaf_of_variable is None:
        raise ValueError(f"{where}: {name} is not read from a store (computed features cannot be overridden)")
    if leaf_of_variable in STATIC_LEAVES:
        raise ValueError(f"{where}: {name} is static, it has no init time")

    used = roles.get("inputs", []) + roles.get("context_vars", [])
    if variable not in used:
        raise ValueError(f"{where}: {name} is not an input of the run")


# --- building and applying ---


def build_source(name, shared, paths, view):
    """The forcing source registered under a name, built for one dataset."""
    builder = SOURCE_BUILDERS[name]
    if isinstance(builder, str):
        module_name, function_name = builder.split(":")
        builder = getattr(importlib.import_module(module_name), function_name)
    return builder(shared, paths, view)


def build_overrides(entries, shared, paths, view):
    """{modality: [Override]} of the config entries, in their order; each forcing source is
    built once, also when several entries name it."""
    sources = {}
    by_modality = {}
    for entry in entries or []:
        source = None
        name = None
        if entry["mode"] == "source":
            name = entry["source"]
        elif entry["mode"] in STATE_MODES:
            name = CLIMATOLOGY
        if name is not None:
            if name not in sources:
                sources[name] = build_source(name, shared, paths, view)
            source = sources[name]
        override = Override(entry["modality"], list(entry["variables"]), entry["mode"], source)
        by_modality.setdefault(override.modality, []).append(override)
    return by_modality


def apply_overrides(channels, overrides, window):
    """Replace the overridden channels of one modality of one sample, in place in `channels`.
    A state mode keeps the unchanged channel as <variable>_observed."""
    for override in overrides:
        mode_function = MODES[override.mode]
        for variable in override.variables:
            if override.mode in STATE_MODES:
                channels[observed_name(variable)] = channels[variable]
            channels[variable] = mode_function(channels[variable], variable, window, override)
