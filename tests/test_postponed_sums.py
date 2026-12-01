"""The month of the init in the diurnal sums and the init in the anomaly sums: the new
dimensions only postpone a sum. Summed over them, the files hold the sums over the whole
period, and every score derived from them is unchanged.

Covered, on synthetic forecast cubes with gaps:
  - stats.diurnal_sums and stats.amplitude_sums per init month, summed over the months,
    against a sample-by-sample computation over the whole period
  - one month of the sums equals the sums of that month's inits alone
  - derive.diurnal_scores gives the same scores from the month sums as from the period sums
  - stats.anomaly_moments per init, summed over the inits, against the sums over (init, pixel)
  - ACC and R2 of a group of inits come from its summed moments: they equal the correlation
    of the pooled samples, not the mean of the per-month correlations
"""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from deep_lst.evaluation.derive import anomaly_scores, diurnal_scores
from deep_lst.evaluation.stats import (
    AMPLITUDE_MODEL_SUMS,
    MIN_OBSERVED_HOURS,
    MODEL_SUMS,
    amplitude_sums,
    anomaly_moments,
    diurnal_sums,
    local_solar_hour,
)

INITS = pd.date_range("2024-06-20", "2024-08-10", freq="12h")  # three months, 00 and 12 UTC
N_LEADS = 72  # three forecast days
LON = np.array([-15.0, 0.0, 7.5, 22.0, 35.0])
KG_CLASS = np.array([5, 5, 2, 9, 2])  # arid, arid, tropical, temperate, tropical
RTOL = 1e-12


def synthetic_cubes(seed=0):
    """Forecast, obs and two references (init, lead, pixel) with a diurnal cycle, noise and
    gaps (cloudy obs, a missing forecast init, gaps in persistence)."""
    rng = np.random.default_rng(seed)
    shape = (INITS.size, N_LEADS, LON.size)
    hours = (INITS.hour.values[:, None, None] + np.arange(1, N_LEADS + 1)[None, :, None]) % 24
    cycle = 300.0 + 10.0 * np.sin(2 * np.pi * (hours + LON[None, None, :] / 15.0) / 24.0)
    observed = cycle + rng.normal(0.0, 2.0, shape)
    forecast = observed + rng.normal(0.5, 1.5, shape)
    clim = cycle + rng.normal(0.0, 0.5, shape)
    persistence = observed + rng.normal(0.0, 3.0, shape)
    observed[rng.random(shape) < 0.3] = np.nan
    forecast[3] = np.nan  # an init without a forecast
    clim[rng.random(shape) < 0.02] = np.nan
    persistence[rng.random(shape) < 0.1] = np.nan
    initilised = xr.Dataset(
        {"LST": (("init", "lead", "pixel"), forecast.astype(np.float32))},
        coords={
            "init": INITS,
            "lead": np.arange(1, N_LEADS + 1),
            "pixel": np.arange(LON.size),
            "lon": ("pixel", LON),
            "kg_class": ("pixel", KG_CLASS),
        },
    )
    references = {"clim": clim.astype(np.float32), "persistence": persistence.astype(np.float32)}
    return initilised, observed.astype(np.float32), references


def period_diurnal_sums(initilised, observed, references):
    """The sums of the diurnal pass over the whole period, sample by sample: what the pass
    wrote before the month dimension."""
    forecast = initilised["LST"].values.astype(np.float64)
    obs = observed.astype(np.float64)
    clim = references["clim"].astype(np.float64)
    n_init, n_lead, n_px = forecast.shape
    leads = initilised["lead"].values
    names = list(MODEL_SUMS) + [f"{stat}_persistence" for stat in ("n", "se", "e", "sum_o", "sum_oo")]
    names += [f"{stat}_clim" for stat in ("n", "se", "e", "sum_o", "sum_oo")]
    sums = {name: np.zeros((24, n_lead // 24, n_px)) for name in names}
    for position, lead in enumerate(leads):
        day = (lead - 1) // 24
        hour = local_solar_hour(initilised["init"].dt.hour.values, int(lead), initilised["lon"].values)
        for i in range(n_init):
            for p in range(n_px):
                f, o, c = forecast[i, position, p], obs[i, position, p], clim[i, position, p]
                if not (np.isfinite(f) and np.isfinite(o) and np.isfinite(c)):
                    continue
                cell = (hour[i, p], day, p)
                values = {
                    "n": 1.0,
                    "se_model": (f - o) ** 2,
                    "e_model": f - o,
                    "sum_o": o,
                    "sum_oo": o * o,
                    "anom_sum_f": f - c,
                    "anom_sum_o": o - c,
                    "anom_sum_ff": (f - c) ** 2,
                    "anom_sum_oo": (o - c) ** 2,
                    "anom_sum_fo": (f - c) * (o - c),
                }
                for reference, cube in references.items():
                    r = float(cube[i, position, p])
                    if np.isfinite(r):
                        values.update(
                            {
                                f"n_{reference}": 1.0,
                                f"se_{reference}": (r - o) ** 2,
                                f"e_{reference}": r - o,
                                f"sum_o_{reference}": o,
                                f"sum_oo_{reference}": o * o,
                            }
                        )
                for name, value in values.items():
                    sums[name][cell] += value
    return sums


def test_diurnal_sums_over_the_months_are_the_period_sums():
    initilised, observed, references = synthetic_cubes()
    per_month = diurnal_sums(initilised, observed, references)
    assert per_month["month"].values.tolist() == [6, 7, 8]
    assert per_month["n"].dims == ("month", "hour", "day", "pixel")
    expected = period_diurnal_sums(initilised, observed, references)
    summed = per_month.sum("month")
    for name, values in expected.items():
        np.testing.assert_allclose(summed[name].values, values, rtol=RTOL, atol=1e-9, err_msg=name)
    assert np.array_equal(summed["n"].values, expected["n"])


@pytest.mark.parametrize("month", [6, 7, 8])
def test_a_month_of_the_sums_is_that_month_alone(month):
    initilised, observed, references = synthetic_cubes()
    per_month = diurnal_sums(initilised, observed, references)
    inits = initilised["init"].dt.month.values == month
    alone = diurnal_sums(
        initilised.isel(init=inits), observed[inits], {name: cube[inits] for name, cube in references.items()}
    )
    for name in per_month.data_vars:
        np.testing.assert_allclose(per_month[name].sel(month=month).values, alone[name].isel(month=0).values, rtol=RTOL)
    amplitude = amplitude_sums(initilised, observed, references)
    amplitude_alone = amplitude_sums(
        initilised.isel(init=inits), observed[inits], {name: cube[inits] for name, cube in references.items()}
    )
    for name in amplitude.data_vars:
        np.testing.assert_allclose(
            amplitude[name].sel(month=month).values, amplitude_alone[name].isel(month=0).values, rtol=RTOL
        )


def test_amplitude_sums_over_the_months_are_the_period_sums():
    initilised, observed, references = synthetic_cubes()
    summed = amplitude_sums(initilised, observed, references).sum("month")
    forecast = initilised["LST"].values
    n_init, n_lead, n_px = forecast.shape
    expected = {name: np.zeros((n_lead // 24, n_px)) for name in AMPLITUDE_MODEL_SUMS}
    for i in range(n_init):
        for day in range(n_lead // 24):
            hours = slice(24 * day, 24 * day + 24)
            for p in range(n_px):
                f, o = forecast[i, hours, p], observed[i, hours, p]
                valid = np.isfinite(f) & np.isfinite(o) & np.isfinite(references["clim"][i, hours, p])
                if valid.sum() < MIN_OBSERVED_HOURS:
                    continue
                amplitude_o = float(o[valid].max() - o[valid].min())
                error = float(f[valid].max() - f[valid].min()) - amplitude_o
                expected["n"][day, p] += 1
                expected["e_model"][day, p] += error
                expected["se_model"][day, p] += error**2
                expected["sum_obs"][day, p] += amplitude_o
    for name, values in expected.items():
        np.testing.assert_allclose(summed[name].values, values, rtol=1e-6, atol=1e-6, err_msg=name)


def diurnal_file(initilised, observed, references, per_month=True):
    """verif/diurnal.nc as verif_diurnal writes it, with or without the month."""
    hourly = diurnal_sums(initilised, observed, references)
    amplitude = amplitude_sums(initilised, observed, references)
    amplitude = amplitude.rename({name: f"amplitude_{name}" for name in amplitude.data_vars})
    out = xr.merge([hourly, amplitude]).assign_coords(kg_class=("pixel", KG_CLASS))
    return out if per_month else out.sum("month")


def test_diurnal_scores_are_those_of_the_period():
    initilised, observed, references = synthetic_cubes()
    groups = ["all", "kg_arid", "kg_tropical"]
    from_months = diurnal_scores(diurnal_file(initilised, observed, references), groups)
    from_period = diurnal_scores(diurnal_file(initilised, observed, references, per_month=False), groups)
    for name in from_period.data_vars:
        np.testing.assert_allclose(from_months[name].values, from_period[name].values, rtol=1e-10, err_msg=name)


def anomaly_inputs():
    initilised, observed, references = synthetic_cubes(seed=1)
    clim = references["clim"]
    anomaly_forecast = initilised["LST"] - clim
    times = INITS[0] + pd.to_timedelta(np.arange(INITS.size * 12 + N_LEADS + 1), "h")
    valid_time = INITS.values[:, None] + np.arange(1, N_LEADS + 1)[None, :] * np.timedelta64(1, "h")
    position = ((valid_time - times.values[0]) / np.timedelta64(1, "h")).astype(int)
    series = np.full((times.size, LON.size), np.nan, dtype=np.float32)
    series[position] = observed - clim  # an obs anomaly per valid time (overlapping inits: the last one)
    anomaly_obs = xr.Dataset({"LST": (("time", "pixel"), series)}, coords={"time": times})
    return initilised, anomaly_forecast, anomaly_obs


def test_anomaly_sums_over_the_inits_are_the_period_sums():
    initilised, anomaly_forecast, anomaly_obs = anomaly_inputs()
    windows = ["all", "day", "night"]
    per_init = anomaly_moments(initilised, anomaly_forecast, anomaly_obs, windows, dims=["pixel"])
    period = anomaly_moments(initilised, anomaly_forecast, anomaly_obs, windows)
    assert per_init["n"].dims == ("window", "init", "lead")
    summed = per_init.sum("init")
    assert np.array_equal(summed["n"].values, period["n"].values)
    for name in ("sum_f", "sum_o", "sum_ff", "sum_oo", "sum_fo"):
        np.testing.assert_allclose(summed[name].values, period[name].values, rtol=RTOL, err_msg=name)
    acc_summed, r2_summed = anomaly_scores(summed, dim="lead")
    acc_period, r2_period = anomaly_scores(period, dim="lead")
    np.testing.assert_allclose(acc_summed.values, acc_period.values, rtol=1e-10)
    np.testing.assert_allclose(r2_summed.values, r2_period.values, rtol=1e-10)


def test_acc_of_a_group_comes_from_its_summed_moments():
    initilised, anomaly_forecast, anomaly_obs = anomaly_inputs()
    per_init = anomaly_moments(initilised, anomaly_forecast, anomaly_obs, ["all"], dims=["pixel"]).sel(window="all")
    month = initilised["init"].dt.month.rename("month")
    acc_by_month, _ = anomaly_scores(per_init, dim=["init", "lead"], group=month)
    acc_all, _ = anomaly_scores(per_init, dim=["init", "lead"])
    # the correlation of the pooled samples, computed directly (the sums take float32
    # products, as they always did: equal to 1e-6)
    f = anomaly_forecast.values
    valid_time = initilised["init"] + initilised["lead"] * np.timedelta64(1, "h")
    o = anomaly_obs["LST"].sel(time=valid_time).values
    both = np.isfinite(f) & np.isfinite(o)
    direct = np.corrcoef(f[both], o[both])[0, 1]
    assert float(acc_all) == pytest.approx(direct, rel=1e-6)
    july = (initilised["init"].dt.month.values == 7)[:, None, None] & both
    assert float(acc_by_month.sel(month=7)) == pytest.approx(np.corrcoef(f[july], o[july])[0, 1], rel=1e-6)
    assert float(acc_all) != pytest.approx(float(acc_by_month.mean()), rel=1e-4)  # never the mean of months


def test_without_the_month_the_sums_are_those_of_the_period():
    initilised, observed, references = synthetic_cubes()
    period = diurnal_sums(initilised, observed, references, by_month=False)
    assert period["n"].dims == ("hour", "day", "pixel")
    summed = diurnal_sums(initilised, observed, references).sum("month")
    for name in period.data_vars:
        np.testing.assert_allclose(period[name].values, summed[name].values, rtol=RTOL, err_msg=name)
    amplitude = amplitude_sums(initilised, observed, references, by_month=False)
    assert amplitude["n"].dims == ("day", "pixel")
    np.testing.assert_allclose(
        amplitude["se_model"].values, amplitude_sums(initilised, observed, references).sum("month")["se_model"].values
    )
