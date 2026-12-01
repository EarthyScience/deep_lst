"""The inputs table of a forecast-forcing variant (deep_lst/preprocessing/forcing_degradation_report.py)."""

import numpy as np
import pytest

from deep_lst.preprocessing.forcing_degradation_report import degraded_variables, error_table, store_sources

FIRST_HOUR = 403224  # 2016-01-01, on the 3-hour grid
N_CELLS = 2
N_HOURS = 72


def campaign_with(overrides):
    return {"variants": {"three_hourly": {"overrides": overrides}}}


def test_degraded_variables_takes_only_the_source_entries():
    overrides = [
        {"modality": "era5", "variables": ["sp", "tp"], "mode": "source", "source": "era5_degraded"},
        {"modality": "era5_land", "variables": ["swvl1"], "mode": "persist_init"},
        {"modality": "era5_land", "variables": ["t2m"], "mode": "source", "source": "era5_degraded"},
    ]
    requested = degraded_variables(campaign_with(overrides), "three_hourly")
    assert requested == {"era5": ["sp", "tp"], "era5_land": ["t2m"]}


@pytest.mark.parametrize(
    "variant, overrides, message",
    [
        ("other", [], "has no variant"),
        ("three_hourly", [{"modality": "era5_land", "variables": ["swvl1"], "mode": "persist_init"}], "takes nothing"),
    ],
)
def test_degraded_variables_refuses(variant, overrides, message):
    with pytest.raises(ValueError, match=message):
        degraded_variables(campaign_with(overrides), variant)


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
