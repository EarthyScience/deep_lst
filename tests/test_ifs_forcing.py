"""The IFS forecast as hourly forcing in the units of the stores (deep_lst/preprocessing/ifs_ens/forcing.py)."""

import numpy as np
import pytest

from deep_lst.preprocessing.forcing_disaggregation import shortwave_weights
from deep_lst.preprocessing.ifs_ens.forcing import hourly_forcing, step_totals, to_store_units

INIT_HOUR = 477732  # 2024-07-01T12
N_LEADS = 5  # leads 0, 3, 6, 9, 12 h
N_HOURS = 13


def test_units_of_the_stores():
    assert to_store_units(20.0, "t2m") == pytest.approx(293.15)
    assert to_store_units(-5.0, "stl2") == pytest.approx(268.15)
    assert to_store_units(5.0, "tp") == pytest.approx(0.005)
    assert to_store_units(98000.0, "sp") == 98000.0
    assert to_store_units(3.6e6, "ssrd") == 3.6e6


def test_step_totals_are_the_differences_without_negative_ones():
    run_totals = np.array([[0.0, 3.0, 2.99, 5.0]])
    totals = step_totals(run_totals)
    assert np.isnan(totals[0, 0])
    np.testing.assert_allclose(totals[0, 1:], [3.0, 0.0, 2.01])


def test_instantaneous_hours_are_linear_between_the_leads():
    leads = np.array([[20.0, 23.0, 26.0, 20.0, 17.0]])  # t2m in °C
    hourly = hourly_forcing(leads, "t2m", INIT_HOUR)
    assert hourly.shape == (1, N_HOURS)
    np.testing.assert_allclose(hourly[0, ::3], leads[0] + 273.15)  # the leads are the stamps
    np.testing.assert_allclose(hourly[0, 1:3], [294.15, 295.15])  # from lead 0, the initial state
    np.testing.assert_allclose(hourly[0, 10:13], [292.15, 291.15, 290.15])


def test_accumulated_hours_sum_to_the_3_hour_totals():
    run_totals = np.array([[0.0, 1.5, 1.5, 4.5, 4.4]])  # tp in mm since the init; the last step rounds below
    hourly = hourly_forcing(run_totals, "tp", INIT_HOUR)
    assert np.isnan(hourly[0, 0])  # the init ends no step
    block_sums = [hourly[0, end - 2 : end + 1].sum() for end in (3, 6, 9, 12)]
    np.testing.assert_allclose(block_sums, [0.0015, 0.0, 0.003, 0.0])
    np.testing.assert_allclose(hourly[0, 1:4], [0.0005, 0.0005, 0.0005])  # equal thirds


def test_shortwave_follows_the_sun_and_keeps_its_totals():
    lat, lon = np.array([13.5]), np.array([2.0])
    weights = shortwave_weights(lat, lon, INIT_HOUR, N_HOURS)  # 12 UTC to 00 UTC
    run_totals = np.array([[0.0, 6.0e6, 8.0e6, 8.0e6, 8.0e6]])
    hourly = hourly_forcing(run_totals, "ssrd", INIT_HOUR, weights)
    np.testing.assert_allclose(hourly[0, 1:4].sum(), 6.0e6)
    np.testing.assert_allclose(hourly[0, 4:7].sum(), 2.0e6)
    assert hourly[0, 1] > hourly[0, 3]  # the afternoon sun sinks
    assert np.all(hourly[0, 10:13] == 0.0)  # night


def test_an_init_off_the_grid_and_shortwave_without_weights_are_refused():
    leads = np.zeros((1, N_LEADS))
    with pytest.raises(ValueError, match="3-hour grid"):
        hourly_forcing(leads, "t2m", INIT_HOUR + 1)
    with pytest.raises(ValueError, match="needs weights"):
        hourly_forcing(leads, "ssrd", INIT_HOUR)
