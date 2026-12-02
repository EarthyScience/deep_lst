"""The inputs of a forecast-forcing variant against the hourly ERA5 and ERA5-Land inputs, on the
sites and in the period of an eval set. Part one of the S6 and S8 reports (docs/ROADMAP.md);
part two, the forecasts of the arms, is the stage compare of the campaign.

No model is involved: the script compares inputs with inputs. The variables are those of the
variant in the campaign file, the sites and the period those of the eval set, the unit the
training standard deviation of the campaign's first run. What the report does depends on the
source the variant takes its forcing from:

era5_degraded (arm A')
    The series is degraded with one day more on each side of the period, so that the hours at
    its ends are degraded as in the dataset, which degrades the whole preload axis
    (deep_lst/dataset/forcing_sources.py). Writes inputs/<variant>.csv, one row per variable
    and UTC hour of the period: n values, bias and rmse of degraded minus hourly, the 99th
    percentile of the absolute difference (all three divided by std), and std, the training
    standard deviation in the units of the store.

ifs_control (arm B)
    The forecast of every init of the eval set (inits at its init hours), as the source builds
    it (forcing_sources.forecast_hours: nearest IFS cell, units of the stores, filled back to
    hourly), against the stored hours init + 1 ... init + 144. Writes
      inputs/<variant>.csv             covariate shift: one row per variable, lead day and UTC
                                       hour of the valid time, the same columns as above for
                                       forecast minus stored
      inputs/<variant>_init_jump.csv   the jump at the init: one row per variable and init hour.
                                       lead0_*: IFS lead 0 (its initial state) minus the stored
                                       value at the init, instantaneous variables only.
                                       step_rmse_stored: rmse of the stored hour +1 minus the
                                       stored init, the step the model meets in arm A;
                                       step_rmse_forecast: the forecast hour +1 minus the stored
                                       init, the step it meets in arm B. All divided by std.

    python -m deep_lst.preprocessing.forcing_degradation_report \\
        --campaign forecast_forcing --variant era5_3hourly --eval_name eval_mtg_new_val_jul_aug

The files are in results/campaigns/<campaign>/<eval_name>/. Run from the repository root.
"""

import argparse

import numpy as np
import pandas as pd

from deep_lst.dataset.dataset import STORE_EPOCH_OFFSET, _load_anchor_ids
from deep_lst.dataset.forcing_sources import (
    ERA5_DEGRADED,
    IFS_CONTROL,
    IFS_STORE,
    forecast_hours,
    read_forecasts,
    requested_variables,
)
from deep_lst.dataset.preload import preload_modalities
from deep_lst.launch import CONF_DIR, campaign_runs, load_yaml, read_launch, run_config
from deep_lst.preprocessing.forcing_disaggregation import (
    INSTANTANEOUS,
    SOLAR_WEIGHTED,
    degrade_hourly,
    shortwave_weights,
)
from deep_lst.preprocessing.ifs_ens.forcing import to_store_units
from deep_lst.stores import IfsEnsControlReader
from deep_lst.utils.io import ExperimentPaths
from deep_lst.utils.statistics import read_variable_statistics

MARGIN_DAYS = 1
REPORTED_SOURCES = (ERA5_DEGRADED, IFS_CONTROL)


def variant_source(campaign, variant):
    """The source a variant of a campaign takes its forcing from, and what it takes.

    Returns:
        (source name, {modality: [variables]})
    """
    variants = campaign.get("variants") or {}
    if variant not in variants:
        raise ValueError(f"the campaign has no variant {variant}; it has {list(variants)}")
    overrides = variants[variant].get("overrides")
    found = {}
    for source in REPORTED_SOURCES:
        requested = requested_variables(overrides, source)
        if requested:
            found[source] = requested
    if len(found) != 1:
        raise ValueError(
            f"the variant {variant} takes its forcing from {sorted(found)}; "
            f"the report needs exactly one of {list(REPORTED_SOURCES)}"
        )
    source = next(iter(found))
    return source, found[source]


def eval_period(eval_name, paths):
    """Spatial selection, anchor, the hours (since 1970) and the init hours (UTC, or None for
    every hour) of the test split of an eval set."""
    split = load_yaml(CONF_DIR / "eval" / f"{eval_name}.yaml")["splits"]["test"]
    time_indices = np.load(paths.temporal_indices_path(split["temporal"]))["time_indices"]
    hours = time_indices.astype(np.int64) + STORE_EPOCH_OFFSET
    return split["spatial"], split["anchor"], hours, split.get("init_hours")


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


def error_statistics(values):
    """n, bias, rmse and p99 of the absolute value of the finite values."""
    values = values[np.isfinite(values)]
    return {
        "n": values.size,
        "bias": values.mean(),
        "rmse": np.sqrt((values**2).mean()),
        "p99_abs": np.quantile(np.abs(values), 0.99),
    }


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
        rows.append({"variable": variable, "utc_hour": hour, **error_statistics(values), "std": std})
    return rows


def forecast_error_table(error, variable, inits, std):
    """Rows by lead day and UTC hour of the valid time of forecast minus stored.

    Args:
        error: (forecast - stored) / std at the hours init + 1 ... (n_cells, n_inits, n_hours)
        variable: Name of the variable.
        inits: T1H index of every init. (n_inits,)
        std: Training standard deviation, in the units of the store.
    """
    n_hours = error.shape[2]
    leads = np.arange(1, n_hours + 1)
    lead_day = (leads - 1) // 24 + 1
    utc_hour = (np.asarray(inits)[:, None] + leads[None, :]) % 24  # (n_inits, n_hours)
    rows = []
    for day in range(1, lead_day.max() + 1):
        for hour in range(24):
            selected = (lead_day[None, :] == day) & (utc_hour == hour)
            values = error[:, selected]
            rows.append(
                {"variable": variable, "lead_day": day, "utc_hour": hour, **error_statistics(values), "std": std}
            )
    return rows


def init_jump_rows(lead0, forecast, stored, variable, inits, std):
    """Rows by init hour of the jump at the init, in units of std.

    Args:
        lead0: IFS lead 0 in the units of the stores, None for an accumulated variable.
            (n_cells, n_inits)
        forecast: Forecast at the hours init + 1 ... (n_cells, n_inits, n_hours)
        stored: Stored values at the hours init, init + 1, ... (n_cells, n_inits, n_hours + 1)
    """
    init_hours = np.asarray(inits) % 24
    rows = []
    for init_hour in np.unique(init_hours):
        of_hour = init_hours == init_hour
        at_init = stored[:, of_hour, 0]
        row = {"variable": variable, "init_hour": int(init_hour)}
        if lead0 is None:
            row.update({"lead0_bias": np.nan, "lead0_rmse": np.nan, "lead0_p99_abs": np.nan})
        else:
            lead0_error = error_statistics((lead0[:, of_hour] - at_init) / std)
            row.update({f"lead0_{key}": value for key, value in lead0_error.items() if key != "n"})
        stored_step = error_statistics((stored[:, of_hour, 1] - at_init) / std)
        forecast_step = error_statistics((forecast[:, of_hour, 0] - at_init) / std)
        row.update(
            {
                "n": forecast_step["n"],
                "step_rmse_stored": stored_step["rmse"],
                "step_rmse_forecast": forecast_step["rmse"],
                "std": std,
            }
        )
        rows.append(row)
    return rows


def degraded_rows(requested, shared, first_hour, hours, statistics_by_modality):
    """Rows of the table of a variant on era5_degraded."""
    rows = []
    for modality, variables in requested.items():
        hourly_all = shared["columns"][modality]["data"].numpy().astype(np.float64)  # (cells, hours, variables)
        n_hours = hourly_all.shape[1]
        keep = np.isin(first_hour + np.arange(n_hours), hours)
        lonlat = shared["cell_lonlat"][modality]
        statistics = statistics_by_modality[modality]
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
    return rows


def forecast_rows(requested, shared, first_hour, inits, statistics_by_modality, paths):
    """Rows of the shift table and of the init-jump table of a variant on ifs_control."""
    reader = IfsEnsControlReader(paths.product_store_path(IFS_STORE))
    shift_rows = []
    jump_rows = []
    for modality, variables in requested.items():
        hourly_all = shared["columns"][modality]["data"].numpy().astype(np.float64)  # (cells, hours, variables)
        cell_lonlat = shared["cell_lonlat"][modality]
        store_rows = reader.spatial_grid.nearest_rows(cell_lonlat[:, 0], cell_lonlat[:, 1])
        forecasts = read_forecasts(reader, store_rows, inits)  # (cells, inits, leads, store variables)
        statistics = statistics_by_modality[modality]
        names = shared["var_names"][modality]["data"]
        print(f"{modality}: {hourly_all.shape[0]} cells, {len(inits)} inits", flush=True)
        for variable in variables:
            std = statistics[variable][1]
            lead_values = forecasts[..., reader.variables.index(variable)]
            forecast = forecast_hours(lead_values, variable, inits, cell_lonlat).astype(np.float64)
            n_hours = forecast.shape[2]
            positions = (np.asarray(inits) - first_hour)[:, None] + np.arange(n_hours + 1)[None, :]
            stored = hourly_all[:, positions, names.index(variable)]  # (cells, inits, hours from the init)
            error = (forecast - stored[:, :, 1:]) / std
            for row in forecast_error_table(error, variable, inits, std):
                shift_rows.append({"modality": modality, **row})
            lead0 = None
            if variable in INSTANTANEOUS:
                lead0 = to_store_units(lead_values[:, :, 0], variable)
            for row in init_jump_rows(lead0, forecast, stored, variable, inits, std):
                jump_rows.append({"modality": modality, **row})
    return shift_rows, jump_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--campaign", default="forecast_forcing")
    parser.add_argument("--variant", default="era5_3hourly")
    parser.add_argument("--eval_name", default="eval_mtg_new_val_jul_aug")
    args = parser.parse_args()

    paths = ExperimentPaths()
    campaign = read_launch(args.campaign)
    source, requested = variant_source(campaign, args.variant)
    run = campaign_runs(campaign)[0]
    config = run_config(run, paths)
    stats_spatial = config["splits"]["test"]["stats_spatial"]
    statistics_by_modality = {}
    for modality in requested:
        statistics_by_modality[modality] = read_variable_statistics(paths.stats_zarr_path(modality, stats_spatial))

    spatial, anchor, hours, init_hours = eval_period(args.eval_name, paths)
    inits = hours
    if init_hours is not None:
        inits = hours[np.isin(hours % 24, init_hours)]
    last_hour = int(hours.max())
    if source == IFS_CONTROL:
        last_hour = int(inits.max()) + 144  # the stored hours of the last forecast
    first_day = int(hours.min()) // 24 - MARGIN_DAYS
    end_day = last_hour // 24 + 1 + MARGIN_DAYS
    first_hour = first_day * 24
    sources = store_sources(config["sources"], requested)
    anchor_ids = _load_anchor_ids(spatial, paths)
    shared = preload_modalities(
        sources, list(requested), anchor, anchor_ids, paths, stats_spatial=None, day_range=(first_day, end_day)
    )

    inputs_dir = paths.campaign_dir(args.campaign, args.eval_name) / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    if source == ERA5_DEGRADED:
        table = pd.DataFrame(degraded_rows(requested, shared, first_hour, hours, statistics_by_modality))
        out = inputs_dir / f"{args.variant}.csv"
        table.to_csv(out, index=False)
        print(f"wrote {out}")
        print(table.pivot(index="variable", columns="utc_hour", values="rmse").round(3).to_string())
        return

    shift_rows, jump_rows = forecast_rows(requested, shared, first_hour, inits, statistics_by_modality, paths)
    shift = pd.DataFrame(shift_rows)
    jump = pd.DataFrame(jump_rows)
    shift_out = inputs_dir / f"{args.variant}.csv"
    jump_out = inputs_dir / f"{args.variant}_init_jump.csv"
    shift.to_csv(shift_out, index=False)
    jump.to_csv(jump_out, index=False)
    print(f"wrote {shift_out} and {jump_out}")
    by_day = shift.assign(squared=shift["rmse"] ** 2 * shift["n"]).groupby(["variable", "lead_day"])
    pooled_rmse = np.sqrt(by_day["squared"].sum() / by_day["n"].sum()).unstack("lead_day")
    print("rmse by lead day, pooled over the hours (units of the training std):")
    print(pooled_rmse.round(3).to_string())
    print("jump at the init (units of the training std):")
    print(jump.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
