"""Figures of the drought study, drawn from index.nc (run.index) alone.

    obs_dekad_lst_anomaly_maps.pdf       observed daytime LST and its anomaly, one dekad per month
    obs_area_anomaly_series.pdf          observed area-mean anomaly per day, in K and in sigma
    obs_daily_lst_anomalies.pdf          maps of the standardized dekad anomaly over the observed
                                         area index
    fc_daily_lst_anomalies.pdf           observed daytime LST and anomaly with the forecasts at
                                         the leads of the study
    lst_maps_forecast_sa.pdf             maps of the observed daytime LST over the area index of
                                         the observations and of the forecasts
    anomaly_by_init_and_lead.pdf         area means per init and lead: observed anomaly, forecast
                                         anomaly, forecast error
    fc_daily_lst_anomalies_seasonal.pdf  area index of the observations and of every seasonal
                                         trajectory

The maps show the dekad `map_dekad` (1, 2 or 3) of every month of the study; the region has to
be a full lat x lon box. Series are drawn over the plot window of the study (run.study_windows),
the seasonal figure over its months.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .sti import DEKAD_START_DAYS

TEXT_SIZES = {"axes.labelsize": 16, "axes.titlesize": 16, "xtick.labelsize": 16, "ytick.labelsize": 16}
LEAD_COLORS = ("tab:blue", "tab:orange", "tab:red")
SEASONAL_COLORS = ("tab:blue", "tab:orange", "tab:purple")
INDEX_LIMIT = 2.5  # colour range of the standardized maps [sigma]
ANOMALY_LIMIT = 8  # colour range of the anomaly maps and panels [K]
ERROR_LIMIT = 4  # colour range of the forecast error panel [K]


def lead_label(hours):
    if hours < 96:
        return f"{hours} h"
    return f"{hours / 24:g} d"


def study_months(product):
    return [int(month) for month in np.atleast_1d(product.attrs["months"])]


def mapped_dekads(product, map_dekad):
    """(first day, last day, title) of the mapped dekad of every month of the study."""
    year = int(product.attrs["year"])
    dekads = []
    for month in study_months(product):
        first_day = pd.Timestamp(year=year, month=month, day=DEKAD_START_DAYS[map_dekad - 1])
        if map_dekad == 3:
            last_day = first_day + pd.offsets.MonthEnd(0)
        else:
            last_day = first_day + pd.Timedelta(days=9)
        title = f"{first_day:%b} {first_day.day}–{last_day.day} {first_day:%y}"
        dekads.append((first_day, last_day, title))
    return dekads


def to_grid(field):
    """(dekad, pixel) -> (dekad, lat, lon) for pcolormesh."""
    return field.set_index(pixel=["lat", "lon"]).unstack("pixel")


def data_limits(grid, dekads):
    fields = [grid.sel(dekad=first_day) for first_day, _, _ in dekads]
    vmin = float(min(field.min() for field in fields))
    vmax = float(max(field.max() for field in fields))
    return vmin, vmax


def draw_map_row(fig, axes, grid, dekads, cmap, limits, label, shrink):
    for ax, (first_day, _, title) in zip(axes, dekads):
        field = grid.sel(dekad=first_day)
        mesh = ax.pcolormesh(grid["lon"], grid["lat"], field, cmap=cmap, vmin=limits[0], vmax=limits[1])
        ax.set_facecolor("0.85")
        ax.set_aspect("equal")
        ax.set_title(title)
    fig.colorbar(mesh, ax=list(axes), shrink=shrink, label=label)


def draw_sigma_levels(ax, strong_color="0.8"):
    """Zero line and the +-1 / +-2 sigma levels of a standardized panel."""
    ax.axhline(0, color="0.6", lw=1.0, zorder=1)
    for level in (-1, 1):
        ax.axhline(level, color="0.8", lw=0.9, ls="--", zorder=1)
    for level in (-2, 2):
        ax.axhline(level, color=strong_color, lw=0.9, ls="--", zorder=1)


def set_time_axis(ax, first_day, last_day):
    ax.set_xlim(np.datetime64(first_day), np.datetime64(last_day))
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")


def plot_window(product):
    return pd.Timestamp(product.attrs["plot_start"]), pd.Timestamp(product.attrs["plot_end"])


def in_window(series, window):
    return series.sel(time=slice(window[0], window[1]))


def plot_observed_maps(product, dekads, out_dir):
    """Observed daytime LST over its anomaly, the mapped dekad of every month."""
    lst_grid = to_grid(product["lst_dekad_obs"])
    anomaly_grid = to_grid(product["anomaly_dekad_obs"])
    n_months = len(dekads)
    fig, axes = plt.subplots(
        2, n_months, figsize=(4 * n_months, 8), sharex=True, sharey=True, constrained_layout=True, squeeze=False
    )
    draw_map_row(fig, axes[0], lst_grid, dekads, "inferno", data_limits(lst_grid, dekads), "Daytime LST (K)", 0.9)
    anomaly_limits = (-ANOMALY_LIMIT, ANOMALY_LIMIT)
    draw_map_row(fig, axes[1], anomaly_grid, dekads, "RdBu_r", anomaly_limits, "Daytime LST anomaly (K)", 0.9)
    for ax in axes[-1]:
        ax.set_xlabel("Longitude")
    for ax in axes[:, 0]:
        ax.set_ylabel("Latitude")
    fig.savefig(out_dir / "obs_dekad_lst_anomaly_maps.pdf")
    plt.close(fig)


def plot_observed_series(product, out_dir):
    """Observed area-mean daytime anomaly per day, in K and standardized."""
    window = plot_window(product)
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, constrained_layout=True)
    panels = [
        (axes[0], product["anomaly_area_obs"], "Daytime anomaly (K)"),
        (axes[1], product["index_area_obs"], "Standardized anomaly (σ)"),
    ]
    for ax, daily, label in panels:
        ax.axhline(0, color="0.6", lw=0.8, zorder=1)
        daily = in_window(daily, window)
        ax.plot(daily["time"], daily, color="k", lw=1.6, label="Observed daily, area mean")
        ax.set_ylabel(label)
    for level in (-2, -1, 1, 2):
        axes[1].axhline(level, color="0.8", lw=0.8, ls="--", zorder=1)
    axes[0].legend(frameon=False, loc="upper left")
    day_hours = product.attrs["day_hours"]
    axes[0].set_title(
        f"{product.attrs['eval_name']} {product.attrs['year']}, daytime window (solar {day_hours[0]}–{day_hours[1]} h)"
    )
    set_time_axis(axes[1], window[0], window[1])
    fig.savefig(out_dir / "obs_area_anomaly_series.pdf")
    plt.close(fig)


def plot_maps_over_series(product, dekads, grid, cmap, limits, map_label, series, legend_size, out_path):
    """One map per month on top, the standardized area series below.

    series: (daily series, colour, line width, label) per line."""
    window = plot_window(product)
    map_keys = [f"map{position}" for position in range(len(dekads))]
    layout = [map_keys, ["series"] * len(dekads)]
    fig, axes = plt.subplot_mosaic(
        layout, figsize=(15, 7.5), constrained_layout=True, gridspec_kw={"height_ratios": [1.5, 1]}
    )
    map_axes = [axes[key] for key in map_keys]
    draw_map_row(fig, map_axes, grid, dekads, cmap, limits, map_label, 0.85)
    for ax in map_axes:
        ax.set_xlabel("Lon")
    map_axes[0].set_ylabel("Lat")
    for ax in map_axes[1:]:
        ax.set_yticklabels([])

    ax = axes["series"]
    for first_day, last_day, _ in dekads:
        day_after = last_day + pd.Timedelta(days=1)
        ax.axvspan(np.datetime64(first_day), np.datetime64(day_after), color="0.92", zorder=0)
    draw_sigma_levels(ax, strong_color="red")
    for daily, color, line_width, label in series:
        daily = in_window(daily, window).dropna("time")
        ax.plot(daily["time"], daily, color=color, lw=line_width, label=label)
    set_time_axis(ax, window[0], window[1])
    ax.set_ylabel("Standardized anomaly", fontweight="bold")
    ax.set_xlabel("Time", fontweight="bold")
    ax.legend(loc="upper left", fontsize=legend_size, frameon=False)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def forecast_lines(product, variable, line_width):
    """(series, colour, line width, label) of the forecast at every lead of the study."""
    lines = []
    for lead, color in zip(product["lead_hours"].values, LEAD_COLORS):
        daily = product[variable].sel(lead_hours=lead)
        lines.append((daily, color, line_width, f"Forecast {lead_label(int(lead))}"))
    return lines


def plot_forecast_series(product, out_dir):
    """Observed daytime LST and anomaly (area means) with the forecasts at the leads."""
    window = plot_window(product)
    panels = [
        ("Daytime LST (K)", product["lst_area_obs"], forecast_lines(product, "lst_area_fc", 1.0)),
        ("Daytime anomaly (K)", product["anomaly_area_obs"], forecast_lines(product, "anomaly_area_fc", 1.0)),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, constrained_layout=True)
    for ax, (label, observed, lines) in zip(axes, panels):
        observed = in_window(observed, window)
        ax.plot(observed["time"], observed, color="k", lw=2.0, label="Observed daily", zorder=3)
        for daily, color, line_width, name in lines:
            daily = in_window(daily, window).dropna("time")
            ax.plot(daily["time"], daily, color=color, lw=line_width, marker="o", ms=4, label=name)
        ax.set_ylabel(label)
    axes[1].axhline(0, color="0.6", lw=0.8, zorder=1)
    axes[0].legend(frameon=False, ncols=2, loc="upper left")
    set_time_axis(axes[1], window[0], window[1])
    fig.align_ylabels()
    fig.savefig(out_dir / "fc_daily_lst_anomalies.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_by_init_and_lead(product, events, out_dir):
    """Area means per init and lead; a dashed line follows every event date through the leads."""
    by_lead = product[["anomaly_obs_by_lead", "anomaly_forecast_by_lead", "error_by_lead"]]
    init_times = by_lead["init"].values
    panels = [
        ("anomaly_obs_by_lead", "observed − climatology (K)", ANOMALY_LIMIT),
        ("anomaly_forecast_by_lead", "forecast − climatology (K)", ANOMALY_LIMIT),
        ("error_by_lead", "forecast − observed (K)", ERROR_LIMIT),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(13, 12), sharex=True, constrained_layout=True)
    for ax, (variable, label, limit) in zip(axes, panels):
        field = by_lead[variable].transpose("lead", "init")
        mesh = ax.pcolormesh(
            init_times, by_lead["lead"], field, cmap="RdBu_r", vmin=-limit, vmax=limit, rasterized=True
        )
        for event in events:
            lead_of_event = (np.datetime64(event) - init_times) / np.timedelta64(1, "h")
            ax.plot(init_times, lead_of_event, color="k", lw=0.8, ls="--")
        ax.set_facecolor("0.85")
        ax.set_ylim(1, int(by_lead["lead"].max()))
        ax.set_ylabel("lead time (h)")
        fig.colorbar(mesh, ax=ax, label=label)
    axes[-1].set_xlabel("init time")
    plt.setp(axes[-1].get_xticklabels(), rotation=45, ha="right")
    fig.savefig(out_dir / "anomaly_by_init_and_lead.pdf")
    plt.close(fig)


def plot_seasonal(product, out_dir):
    """Observed area index against every seasonal trajectory, over the months of the study."""
    period = (pd.Timestamp(product.attrs["period_start"]), pd.Timestamp(product.attrs["period_end"]))
    fig, ax = plt.subplots(figsize=(11, 4), constrained_layout=True)
    draw_sigma_levels(ax)
    observed = in_window(product["index_area_obs"], period)
    ax.plot(observed["time"], observed, color="k", lw=1.6, label="Observed", zorder=3)
    for init_time, color in zip(product["seasonal_init"].values, SEASONAL_COLORS):
        init_time = pd.Timestamp(init_time)
        ax.axvline(np.datetime64(init_time), color=color, lw=1.4, ls=":", zorder=1)
        daily = in_window(product["index_area_seasonal"].sel(seasonal_init=init_time), period).dropna("time")
        ax.plot(daily["time"], daily, color=color, lw=1.2, label=f"Init {init_time:%m-%d}")
    ax.set_ylabel("Standardized anomaly", fontweight="bold", fontsize=16)
    ax.set_xlabel("Valid time", fontweight="bold", fontsize=16)
    ax.set_xlim(np.datetime64(period[0]), np.datetime64(period[1] + pd.Timedelta(days=1)))
    ax.legend(frameon=False, ncols=2, fontsize=16)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=14)
    fig.savefig(out_dir / "fc_daily_lst_anomalies_seasonal.pdf", bbox_inches="tight")
    plt.close(fig)


def draw_figures(product, settings, out_dir):
    plt.rcParams.update(TEXT_SIZES)
    dekads = mapped_dekads(product, settings.map_dekad)
    observed_line = (product["index_area_obs"], "k", 1.8, "Observed")

    plot_observed_maps(product, dekads, out_dir)
    plot_observed_series(product, out_dir)
    plot_maps_over_series(
        product,
        dekads,
        to_grid(product["index_dekad_obs"]),
        "RdBu_r",
        (-INDEX_LIMIT, INDEX_LIMIT),
        "Standardized dekad anomaly",
        [observed_line],
        16,
        out_dir / "obs_daily_lst_anomalies.pdf",
    )
    plot_forecast_series(product, out_dir)
    lst_grid = to_grid(product["lst_dekad_obs"])
    plot_maps_over_series(
        product,
        dekads,
        lst_grid,
        "inferno",
        data_limits(lst_grid, dekads),
        "Daytime LST (K)",
        [observed_line, *forecast_lines(product, "index_area_fc", 1.4)],
        14,
        out_dir / "lst_maps_forecast_sa.pdf",
    )
    plot_by_init_and_lead(product, list(settings.events), out_dir)
    plot_seasonal(product, out_dir)
