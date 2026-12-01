"""Degraded against hourly forcing: the inputs that a variant takes from the source era5_degraded,
on the sites and in the period of an eval set, by UTC hour. Part one of the S6 report
(docs/ROADMAP.md); part two, the forecasts of the arms, is the stage compare of the campaign.

No model is involved: the script compares inputs with inputs. The variables are those of the
variant in the campaign file, the sites and the period those of the eval set, the unit the
training standard deviation of the campaign's first run. The series is degraded with one day
more on each side of the period, so that the hours at its ends are degraded as in the dataset,
which degrades the whole preload axis (deep_lst/dataset/forcing_sources.py).

    python -m deep_lst.preprocessing.forcing_degradation_report \\
        --campaign forecast_forcing --variant era5_3hourly --eval_name eval_mtg_new_val_jul_aug

Writes results/campaigns/<campaign>/<eval_name>/inputs/<variant>.csv, one row per variable and
UTC hour of the period: n values, bias and rmse of degraded minus hourly, the 99th percentile of
the absolute difference (all three divided by std), and std, the training standard deviation in
the units of the store. Run from the repository root.
"""

import argparse

import numpy as np
import pandas as pd

from deep_lst.dataset.dataset import STORE_EPOCH_OFFSET, _load_anchor_ids
from deep_lst.dataset.forcing_sources import ERA5_DEGRADED, requested_variables
from deep_lst.dataset.preload import preload_modalities
from deep_lst.launch import CONF_DIR, campaign_runs, load_yaml, read_launch, run_config
from deep_lst.preprocessing.forcing_disaggregation import SOLAR_WEIGHTED, degrade_hourly, shortwave_weights
from deep_lst.utils.io import ExperimentPaths
from deep_lst.utils.statistics import read_variable_statistics

MARGIN_DAYS = 1


def degraded_variables(campaign, variant):
    """{modality: [variables]} that a variant of a campaign takes from era5_degraded."""
    variants = campaign.get("variants") or {}
    if variant not in variants:
        raise ValueError(f"the campaign has no variant {variant}; it has {list(variants)}")
    requested = requested_variables(variants[variant].get("overrides"), ERA5_DEGRADED)
    if not requested:
        raise ValueError(f"the variant {variant} takes nothing from {ERA5_DEGRADED}")
    return requested


def eval_period(eval_name, paths):
    """Spatial selection, anchor and the hours (since 1970) of the test split of an eval set."""
    split = load_yaml(CONF_DIR / "eval" / f"{eval_name}.yaml")["splits"]["test"]
    time_indices = np.load(paths.temporal_indices_path(split["temporal"]))["time_indices"]
    hours = time_indices.astype(np.int64) + STORE_EPOCH_OFFSET
    return split["spatial"], split["anchor"], hours


def store_sources(run_sources, requested):
    """The sources block that loads only the requested variables, from the stores of the run."""
    sources = {}
    for modality, variables in requested.items():
        stores = {}
        for store, store_variables in run_sources[modality]["stores"].items():
            in_store = [variable for variable in variables if variable in store_variables]
            if in_store:
                stores[store] = in_store
        sources[modality] = {"stores": stores, "load": {"data": list(variables)}}
    return sources


def error_table(hourly, variable, first_hour, keep, std, weights=None):
    """Rows by UTC hour of degraded minus hourly over the hours `keep`, in units of std.

    hourly: (n_cells, n_hours) physical values from first_hour on; keep: (n_hours,) bool.
    """
    degraded = degrade_hourly(hourly, variable, first_hour, weights)
    error = (degraded - hourly)[:, keep] / std
    utc_hour = (first_hour + np.flatnonzero(keep)) % 24
    rows = []
    for hour in range(24):
        values = error[:, utc_hour == hour]
        values = values[np.isfinite(values)]
        rows.append(
            {
                "variable": variable,
                "utc_hour": hour,
                "n": values.size,
                "bias": values.mean(),
                "rmse": np.sqrt((values**2).mean()),
                "p99_abs": np.quantile(np.abs(values), 0.99),
                "std": std,
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--campaign", default="forecast_forcing")
    parser.add_argument("--variant", default="era5_3hourly")
    parser.add_argument("--eval_name", default="eval_mtg_new_val_jul_aug")
    args = parser.parse_args()

    paths = ExperimentPaths()
    campaign = read_launch(args.campaign)
    requested = degraded_variables(campaign, args.variant)
    run = campaign_runs(campaign)[0]
    config = run_config(run, paths)
    stats_spatial = config["splits"]["test"]["stats_spatial"]

    spatial, anchor, hours = eval_period(args.eval_name, paths)
    first_day = int(hours.min()) // 24 - MARGIN_DAYS
    end_day = int(hours.max()) // 24 + 1 + MARGIN_DAYS
    first_hour = first_day * 24
    sources = store_sources(config["sources"], requested)
    anchor_ids = _load_anchor_ids(spatial, paths)
    shared = preload_modalities(
        sources, list(requested), anchor, anchor_ids, paths, stats_spatial=None, day_range=(first_day, end_day)
    )

    rows = []
    for modality, variables in requested.items():
        hourly_all = shared["columns"][modality]["data"].numpy().astype(np.float64)  # (cells, hours, variables)
        n_hours = hourly_all.shape[1]
        keep = np.isin(first_hour + np.arange(n_hours), hours)
        lonlat = shared["cell_lonlat"][modality]
        statistics = read_variable_statistics(paths.stats_zarr_path(modality, stats_spatial))
        names = shared["var_names"][modality]["data"]
        print(f"{modality}: {hourly_all.shape[0]} cells, {keep.sum()} hours", flush=True)
        for variable in variables:
            weights = None
            if variable in SOLAR_WEIGHTED:
                weights = shortwave_weights(lonlat[:, 1], lonlat[:, 0], first_hour, n_hours)
            hourly = hourly_all[:, :, names.index(variable)]
            std = statistics[variable][1]
            for row in error_table(hourly, variable, first_hour, keep, std, weights):
                rows.append({"modality": modality, **row})

    table = pd.DataFrame(rows)
    out = paths.campaign_dir(args.campaign, args.eval_name) / "inputs" / f"{args.variant}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"wrote {out}")
    pd.set_option("display.width", 250)
    print(table.pivot(index="variable", columns="utc_hour", values="rmse").round(3).to_string())


if __name__ == "__main__":
    main()
