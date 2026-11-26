"""Forecast cubes (init, lead, pixel) as series over valid time, for the drought index.

Forecasts are placed at their valid time, init + lead. A series at a fixed lead can therefore
only start `lead` hours after the first init of the store.
"""

import numpy as np
import xarray as xr

from deep_lst.evaluation.masks import MIN_WINDOW_HOURS

from .sti import in_day_window

# Pixels with a forecast and an observation that an (init, lead) area mean needs.
MIN_JOINT_PIXELS = 500


def lead_series(cube, target_lead, half_width, min_hours=MIN_WINDOW_HOURS):
    """Daily daytime series of a forecast cube at one lead.

    Per init and pixel: the mean over the leads within +-half_width hours of target_lead that
    fall into the daytime window, kept with at least min_hours such leads. The value is assigned
    to the calendar day of init + target_lead and averaged over the inits that reach that day.
    Which init hours contribute follows from the window: an init whose daytime hours fall
    outside the lead band contributes nothing."""
    band = cube.sel(lead=slice(target_lead - half_width, target_lead + half_width))
    valid_hour = (band["init"].dt.hour + band["lead"]) % 24
    in_window = in_day_window(valid_hour, band["lon"])
    per_init = band.where(in_window).mean("lead")
    window_hours = in_window.sum("lead")
    per_init = per_init.where(window_hours >= min_hours)

    valid_day = (band["init"] + np.timedelta64(target_lead, "h")).dt.floor("D")
    per_init = per_init.assign_coords(valid_day=valid_day)
    daily = per_init.groupby("valid_day").mean("init")
    return daily.rename({"valid_day": "time"})


def trajectory(cube, position):
    """The forecast of one init as an hourly (time, pixel) series over its valid times."""
    one_init = cube.isel(init=position)
    lead_hours = one_init["lead"].values * np.timedelta64(1, "h")
    valid_times = one_init["init"].values + lead_hours
    series = one_init.rename({"lead": "time"}).assign_coords(time=valid_times)
    return series.drop_vars("init")


def joint_mean(values, joint, enough):
    """Mean of (init, lead, pixel) values over the joint pixels; NaN where they are not enough."""
    total = np.where(joint, values, 0.0).sum(axis=2)
    count = np.maximum(joint.sum(axis=2), 1)
    return np.where(enough, total / count, np.nan)


def area_means_by_lead(forecast, clim_cube, block=100):
    """Area means per (init, lead) over the pixels with a forecast and an observation:
    observed anomaly, forecast anomaly and forecast error [K], NaN below MIN_JOINT_PIXELS.

    forecast: the store (LST_pred, LST_obs with lead 0 first); clim_cube: the climatology at
    the leads 1..H of every init, (init, lead, pixel). Read in blocks of inits."""
    n_init = forecast.sizes["init_time"]
    n_lead = forecast.sizes["lead_time"] - 1
    shape = (n_init, n_lead)
    anomaly_obs = np.full(shape, np.nan, dtype=np.float32)
    anomaly_forecast = np.full(shape, np.nan, dtype=np.float32)
    error = np.full(shape, np.nan, dtype=np.float32)

    for start in range(0, n_init, block):
        stop = min(start + block, n_init)
        rows = {"init_time": slice(start, stop), "lead_time": slice(1, None)}
        predicted = forecast["LST_pred"].isel(rows).values
        observed = forecast["LST_obs"].isel(rows).values
        climatology = clim_cube[start:stop]
        joint = np.isfinite(predicted) & np.isfinite(observed)
        enough = joint.sum(axis=2) >= MIN_JOINT_PIXELS

        anomaly_obs[start:stop] = joint_mean(observed - climatology, joint, enough)
        anomaly_forecast[start:stop] = joint_mean(predicted - climatology, joint, enough)
        error[start:stop] = joint_mean(predicted - observed, joint, enough)

    lead = (forecast["lead_time"].values[1:] / np.timedelta64(1, "h")).astype(int)
    coords = {"init": forecast["init_time"].values, "lead": lead}
    return xr.Dataset(
        {
            "anomaly_obs_by_lead": (("init", "lead"), anomaly_obs),
            "anomaly_forecast_by_lead": (("init", "lead"), anomaly_forecast),
            "error_by_lead": (("init", "lead"), error),
        },
        coords=coords,
    )
