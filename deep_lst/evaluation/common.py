import argparse
import re

import climpred
import numpy as np
import xarray as xr
import yaml

from deep_lst.utils.io import ExperimentPaths, arm_name, check_forecast, eval_set_config, split_arm

from .cubes import (
    anomaly_ensemble,
    attach_classes,
    attach_coverage,
    attach_init_observation,
    attach_init_state,
    baseline_cube,
    obs_series,
    prepare_initialised,
)
from .masks import MASKS, MONTHLY_WINDOWS, register_month_windows, stack_windows

VERIFY_KWARGS = {"metric": "mse", "comparison": "e2o", "alignment": "maximize", "skipna": True}

EVAL_CENTERS = {
    "Dahra": (-15.43, 15.35),
    "West\n Africa": (-3.00, 8.00),
    "Sahel": (9.50, 15.50),
    "Gobabeb": (15.04, -23.56),
    "Johannesburg": (28.05, -26.20),
    "Antananarivo": (46.50, -19.50),
    "Passage": (37.79, 3.36),
    "Yangambi": (24.5, 0.81),
    "Bouamir": (12.82, 3.19),
}


def nearest_pixel(field, name, max_offset_deg=None):
    """Index of the pixel closest to a named evaluation centre; None if the centre
    lies farther than max_offset_deg from every pixel (centre outside the region)."""
    lon, lat = EVAL_CENTERS[name]
    distance = (field["lon"].values - lon) ** 2 + (field["lat"].values - lat) ** 2
    index = int(np.argmin(distance))
    if max_offset_deg is not None and distance[index] > max_offset_deg**2:
        return None
    return index


def lookback_hours(paths, experiment, version):
    """Longest input window in the experiment's snapshot config, in hours.

    Read rather than hard-coded: the shaded region in the site figure claims "this is
    what the model saw", so a stale constant would be a silent lie in the figure."""
    config = yaml.safe_load((paths.experiment_dir(experiment) / version / "config.yml").read_text())
    found = []
    stack = [config]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            if "lookback" in node:
                found.append(int(node["lookback"]))
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return max(found)


def build_parser(extra_windows=()):
    """extra_windows: window names a verifier computes itself, beyond the masks (verif_cell's "amplitude")."""
    parser = argparse.ArgumentParser(description="Verify model and baselines with climpred.")
    parser.add_argument("--experiment", type=str, required=True, help="Experiment name (experiments/<experiment>/...).")
    parser.add_argument("--version", type=str, default="version_0", help="Experiment version.")
    parser.add_argument(
        "--eval_name",
        type=str,
        required=True,
        help="Eval name (results subfolder holding forecast.zarr); the spatial selection is derived from it.",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Verify a variant of the inference (other inputs or another init fill, deep_lst/launch.py): "
        "its forecast store, with the outputs next to it, in results/analyses/<variant>/<eval_name>.",
    )
    parser.add_argument(
        "--windows",
        nargs="+",
        choices=list(MASKS) + list(extra_windows),
        default=["all", "day", "night"],
        help="Solar windows to stack along the 'window' dim; one shared verify pass.",
    )
    parser.add_argument(
        "--months",
        nargs="+",
        type=int,
        default=list(range(1, 13)),
        choices=range(1, 13),
        metavar="M",
        help="Months to filter by (1-12); if given, the 'month' mask is applied.",
    )
    parser.add_argument(
        "--monthly",
        action="store_true",
        help="Add the twelve single-month windows m01-m12 (month-by-month maps); verif_pixel then writes by_pixel_monthly.nc.",
    )
    parser.add_argument(
        "--campaign",
        type=str,
        default=None,
        help="Verify the forecast as an arm of this campaign, on the samples of --mask; the outputs go to "
        "results/campaigns/<campaign>/<eval_name>/arms/<arm>/, never next to the store (deep_lst/launch.py).",
    )
    parser.add_argument(
        "--mask",
        type=str,
        default=None,
        help="With --campaign: the reference arm, <run> or <run>/<variant>. Only the samples where its forecast "
        "store has a forecast are verified.",
    )
    return parser


# The reference forecasts a verification can score, in the order of every table and figure.
BASELINES = ("clim_smooth", "persistence", "era5land")
# The ones every verification scores: the anomalies, the maps and the forecast limit rest on
# the climatology, the site figures and the gifs on persistence as well.
REQUIRED_BASELINES = ("clim_smooth", "persistence")


def baseline_files(paths, spatial, names=BASELINES):
    """Files of the reference forecasts `names` on a selection, {name: path}."""
    files = {
        "clim_smooth": paths.climatology_path(spatial, "smoothed_hourly"),
        "persistence": paths.persistence_path(spatial),
        "era5land": paths.modality_baseline_path("era5_land", spatial),
    }
    return {name: files[name] for name in names}


def reference_baselines(eval_name):
    """The reference forecasts of an eval set: verification.baselines of conf/eval/<eval_name>.yaml
    in the order of BASELINES, all of BASELINES where the set names none or has no eval file."""
    eval_set = eval_set_config(re.sub(r"_s\d+$", "", eval_name)) or {}
    named = (eval_set.get("verification") or {}).get("baselines")
    if named is None:
        return list(BASELINES)
    unknown = [name for name in named if name not in BASELINES]
    if unknown:
        raise ValueError(f"eval set {eval_name}: unknown baselines {unknown}; known are {list(BASELINES)}")
    missing = [name for name in REQUIRED_BASELINES if name not in named]
    if missing:
        raise ValueError(f"eval set {eval_name}: the baselines must include {missing}")
    return [name for name in BASELINES if name in named]


def diurnal_by_month(eval_name):
    """Whether the diurnal sums of an eval set keep the month of the init:
    verification.diurnal_months of conf/eval/<eval_name>.yaml; by default yes on site selections
    and no on the dense regions (anchor seviri), where the month would multiply a large file
    by twelve. Yes for an eval name without an eval file."""
    eval_set = eval_set_config(re.sub(r"_s\d+$", "", eval_name))
    if eval_set is None:
        return True
    named = (eval_set.get("verification") or {}).get("diurnal_months")
    if named is not None:
        return bool(named)
    return eval_set["splits"]["test"].get("anchor", "mtg") != "seviri"


def mask_to_arm(args, initilised):
    """The forecast of `initilised` where the store of the reference arm (--mask) has one:
    an arm of a campaign verified on the samples of the reference."""
    if args.mask is None:
        return initilised
    run, variant = split_arm(args.mask)
    store = args.paths.results_dir(run, args.version, args.eval_name, variant) / "forecast.zarr"
    check_forecast(store)
    reference = prepare_initialised(xr.open_dataset(store))["LST"]
    for coord in ("init", "lead", "pixel"):
        if not np.array_equal(reference[coord].values, initilised[coord].values):
            raise ValueError(f"{store} has other {coord} values than the forecast verified")
    masked = initilised.copy()
    masked["LST"] = initilised["LST"].where(reference.notnull().values)
    return masked


def setup_verif(extra_windows=()):
    args = build_parser(extra_windows).parse_args()
    if (args.campaign is None) != (args.mask is None):
        raise ValueError("--campaign and --mask go together: an arm is verified on the samples of the reference")
    args.windows = args.windows + register_month_windows(args.months)
    if args.monthly:
        args.windows = args.windows + MONTHLY_WINDOWS
    args.paths = ExperimentPaths()
    args.spatial = args.paths.baseline_spatial(args.eval_name)
    args.baselines = reference_baselines(args.eval_name)

    forecast = xr.open_dataset(forecast_path(args))
    initilised = mask_to_arm(args, prepare_initialised(forecast))
    initilised = attach_classes(initilised, args.paths.spatial_indices_path(args.spatial))
    obs = obs_series(forecast)
    lookback = lookback_hours(args.paths, args.experiment, args.version)
    initilised = attach_coverage(initilised, obs, lookback)
    initilised = attach_init_observation(initilised, obs, lookback, forecast)
    state_path = args.paths.assets_root / "static" / f"fvc_init_state_{args.spatial}.nc"
    if state_path.exists():  # only the selections with a state file get the greenness windows
        initilised = attach_init_state(initilised, state_path, variables=None)  # greenness + lookback states
    hydro_path = args.paths.assets_root / "static" / f"hydro_init_state_{args.spatial}.nc"
    if hydro_path.exists():  # hydrological states at init (wetness, ...) as coords for the per-cell product
        initilised = attach_init_state(initilised, hydro_path, variables=None)
    return args, initilised, obs


def forecast_path(args):
    """The forecast store that is verified: the run's on the eval set, or that of a variant."""
    variant = getattr(args, "variant", None)
    store = args.paths.results_dir(args.experiment, args.version, args.eval_name, variant) / "forecast.zarr"
    check_forecast(store)
    return store


def verification_dir(args, kind):
    """The folder of the outputs of a verification: next to the store, or, for an arm of a
    campaign verified on the samples of the reference (--campaign), in the campaign's folder."""
    variant = getattr(args, "variant", None)
    campaign = getattr(args, "campaign", None)
    if campaign is not None:
        arm = arm_name(args.experiment, variant)
        folder = args.paths.arm_dir(campaign, args.eval_name, arm) / kind
        folder.mkdir(parents=True, exist_ok=True)
        return folder
    return args.paths.verification_dir(args.experiment, args.version, args.eval_name, kind, variant)


def build_ensembles(args, initilised, obs):
    files = baseline_files(args.paths, args.spatial, args.baselines)
    cubes = np.stack([baseline_cube(path, initilised) for path in files.values()])
    # Score the baselines on the model's samples only. The rollout issues no forecast from a
    # cloudy init hour (NaN seed state), so without this mask climpred averages each baseline
    # over every observed hour -- a superset the model is never scored on -- and the skill
    # score compares two different sample sets. Climatology and persistence are valid wherever
    # the model is, so their sample set becomes identical to the model's and the joint counts
    # (per_init_counts / per_pixel_counts) remain the exact pooling weights.
    cubes = np.where(np.isfinite(initilised["LST"].values), cubes, np.nan)
    baseline_init = xr.Dataset(
        {"LST": (("baseline", "init", "lead", "pixel"), cubes)},
        coords=dict(initilised.coords) | {"baseline": list(files)},
    )
    baseline_init["lead"].attrs["units"] = "hours"

    hindcast = climpred.HindcastEnsemble(stack_windows(initilised, args.windows)).add_observations(obs)
    baselines = climpred.HindcastEnsemble(stack_windows(baseline_init, args.windows)).add_observations(obs)
    return hindcast, baselines


def build_anomaly_ensemble(args, initilised, obs):
    clim_path = baseline_files(args.paths, args.spatial)["clim_smooth"]
    anomaly_init, anomaly_obs = anomaly_ensemble(initilised, obs, clim_path, args.windows)
    acc_hindcast = climpred.HindcastEnsemble(anomaly_init).add_observations(anomaly_obs)
    return acc_hindcast, anomaly_obs
