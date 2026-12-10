"""The inputs table of a forecast-forcing variant (deep_lst/preprocessing/forcing_degradation_report.py)."""

import numpy as np
import pytest

from deep_lst.preprocessing.forcing_degradation_report import (
    error_table,
    forecast_error_table,
    init_jump_rows,
    store_sources,
    variant_source,
)

FIRST_HOUR = 403224  # 2016-01-01, on the 3-hour grid
N_CELLS = 2
N_HOURS = 72


def campaign_with(overrides):
    return {"variants": {"three_hourly": {"overrides": overrides}}}


def test_variant_source_takes_only_the_source_entries():
    overrides = [
        {"modality": "era5", "variables": ["sp", "tp"], "mode": "source", "source": "era5_degraded"},
        {"modality": "era5_land", "variables": ["swvl1"], "mode": "persist_init"},
        {"modality": "era5_land", "variables": ["t2m"], "mode": "source", "source": "era5_degraded"},
    ]
    source, requested = variant_source(campaign_with(overrides), "three_hourly")
    assert source == "era5_degraded"
    assert requested == {"era5": ["sp", "tp"], "era5_land": ["t2m"]}

    ifs = [{"modality": "era5", "variables": ["sp"], "mode": "source", "source": "ifs_control"}]
    assert variant_source(campaign_with(ifs), "three_hourly") == ("ifs_control", {"era5": ["sp"]})


@pytest.mark.parametrize(
    "variant, overrides, message",
    [
        ("other", [], "has no variant"),
        ("three_hourly", [{"modality": "era5_land", "variables": ["swvl1"], "mode": "persist_init"}], "exactly one"),
        (
            "three_hourly",
            [
                {"modality": "era5", "variables": ["sp"], "mode": "source", "source": "era5_degraded"},
                {"modality": "era5", "variables": ["tp"], "mode": "source", "source": "ifs_control"},
            ],
            "exactly one",
        ),
    ],
)
def test_variant_source_refuses(variant, overrides, message):
    with pytest.raises(ValueError, match=message):
        variant_source(campaign_with(overrides), variant)


def test_store_sources_loads_only_the_requested_variables_from_their_stores():
    run_sources = {
        "era5": {"stores": {"era5_product": ["sp", "tp", "tcc"], "era5_static_product": ["lsm"]}, "load": {}},
    }
    sources = store_sources(run_sources, {"era5": ["tp", "sp"]})
    assert sources == {"era5": {"stores": {"era5_product": ["tp", "sp"]}, "load": {"data": ["tp", "sp"]}}}


def test_error_table_by_utc_hour_on_the_kept_hours():
    rng = np.random.default_rng(0)
    hourly = rng.normal(size=(N_CELLS, N_HOURS))
    keep = np.zeros(N_HOURS, dtype=bool)
    keep[24:48] = True  # the middle day: a day of margin on each side
    rows = error_table(hourly, "sp", FIRST_HOUR, keep, std=2.0)

    assert [row["utc_hour"] for row in rows] == list(range(24))
    assert all(row["n"] == N_CELLS for row in rows)
    for row in rows:
        if row["utc_hour"] % 3 == 0:  # the stamps keep their value
            assert row["rmse"] == 0.0
        else:
            assert row["rmse"] > 0.0


INIT_00 = 477720  # 2024-07-01T00
INIT_12 = 477732  # 2024-07-01T12


def test_forecast_error_table_by_lead_day_and_valid_hour():
    inits = np.array([INIT_00, INIT_12])
    error = np.zeros((N_CELLS, 2, 48))
    error[:, 0, 0] = 1.0  # init 00 UTC, lead 1 h: day 1, 01 UTC
    error[:, 1, 30] = -2.0  # init 12 UTC, lead 31 h: day 2, 19 UTC
    rows = error_table_by_key(forecast_error_table(error, "sp", inits, std=3.0))

    assert sorted({day for day, _ in rows}) == [1, 2]
    assert all(row["n"] == 2 * N_CELLS for row in rows.values())  # one hour of each init per (day, hour)
    assert rows[(1, 1)]["bias"] == 0.5  # one of the two inits at 01 UTC on day 1 has the error
    assert rows[(2, 19)]["bias"] == -1.0
    assert rows[(1, 2)]["rmse"] == 0.0


def error_table_by_key(rows):
    return {(row["lead_day"], row["utc_hour"]): row for row in rows}


def test_init_jump_rows_compare_the_steps_of_both_arms():
    inits = np.array([INIT_00, INIT_12, INIT_00 + 24])
    stored = np.zeros((N_CELLS, 3, 4))
    stored[:, :, 1] = 1.0  # the stored step from the init to hour 1
    forecast = np.full((N_CELLS, 3, 3), 4.0)  # the forecast at hour 1 is 4 above the stored init
    lead0 = np.full((N_CELLS, 3), 2.0)
    rows = init_jump_rows(lead0, forecast, stored, "t2m", inits, std=2.0)

    assert [row["init_hour"] for row in rows] == [0, 12]
    assert [row["n"] for row in rows] == [2 * N_CELLS, N_CELLS]
    for row in rows:
        assert row["lead0_bias"] == 1.0
        assert row["step_rmse_stored"] == 0.5
        assert row["step_rmse_forecast"] == 2.0

    accumulated = init_jump_rows(None, forecast, stored, "tp", inits, std=2.0)
    assert np.isnan(accumulated[0]["lead0_rmse"])
