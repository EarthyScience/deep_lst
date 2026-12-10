"""preprocessing.forcing_disaggregation: hourly series on the 3-hourly grid of a forecast and
back. The stamps lie on 00, 03, ... UTC whatever the first hour of the series is; totals are
conserved; a missing value stays inside its own three hours."""

import numpy as np
import pytest

from deep_lst.preprocessing.forcing_disaggregation import (
    ACCUMULATED,
    INSTANTANEOUS,
    aggregate_accumulated,
    aggregate_instantaneous,
    degrade_hourly,
    disaggregate_accumulated,
    disaggregate_instantaneous,
    shortwave_weights,
    stamp_positions,
)
from deep_lst.stores import T1H

MIDNIGHT = T1H.date_to_index("2024-07-10")  # 00 UTC, a stamp


def test_stamps_lie_on_the_utc_grid_whatever_the_first_hour():
    assert MIDNIGHT % 3 == 0
    assert stamp_positions(MIDNIGHT, 8).tolist() == [0, 3, 6]
    assert stamp_positions(MIDNIGHT + 1, 8).tolist() == [2, 5]
    assert stamp_positions(MIDNIGHT + 2, 8).tolist() == [1, 4, 7]
    assert stamp_positions(MIDNIGHT + 12, 4).tolist() == [0, 3]


def test_instantaneous_keeps_the_stamps_and_is_linear_between_them():
    hourly = np.array([[4.0, 9.0, 9.0, 10.0, 0.0, 0.0, 1.0, 7.0]])
    stamps = aggregate_instantaneous(hourly, MIDNIGHT)
    assert stamps.tolist() == [[4.0, 10.0, 1.0]]

    back = disaggregate_instantaneous(stamps, MIDNIGHT, hourly.shape[-1])
    assert np.allclose(back[0, :7], [4.0, 6.0, 8.0, 10.0, 7.0, 4.0, 1.0])
    assert np.isnan(back[0, 7])  # after the last stamp


def test_a_series_that_is_linear_in_time_survives_unchanged():
    hourly = 280.0 + 0.5 * np.arange(13, dtype=np.float64)
    back = degrade_hourly(hourly, "t2m", MIDNIGHT)
    assert np.array_equal(back, hourly)


def test_instantaneous_from_a_first_hour_that_is_no_stamp():
    hourly = np.arange(10, dtype=np.float64) ** 2
    back = degrade_hourly(hourly, "t2m", MIDNIGHT + 1)  # stamps at the positions 2, 5, 8
    assert np.isnan(back[:2]).all()
    assert back[[2, 5, 8]].tolist() == [4.0, 25.0, 64.0]
    assert np.allclose(back[3:5], [11.0, 18.0])
    assert np.isnan(back[9])


def test_accumulated_total_belongs_to_the_stamp_that_ends_its_three_hours():
    # 00 UTC closes the block 22, 23, 00; the hours 01, 02, 03 belong to 03 UTC.
    hourly = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    totals = aggregate_accumulated(hourly, MIDNIGHT)
    assert np.isnan(totals[0])  # 22 and 23 UTC are before the series
    assert totals[1:].tolist() == [9.0, 18.0]


def test_accumulated_in_equal_parts_conserves_the_totals():
    rng = np.random.default_rng(0)
    hourly = rng.uniform(0.0, 5.0, size=(4, 25))
    back = degrade_hourly(hourly, "tp", MIDNIGHT + 1)  # 01 UTC: complete blocks from the start

    assert not np.isnan(back[:, :24]).any()
    assert np.isnan(back[:, 24]).all()  # 01 UTC of the next day: its block ends after the series
    assert np.allclose(back[:, :24].reshape(4, 8, 3).sum(axis=2), hourly[:, :24].reshape(4, 8, 3).sum(axis=2))
    assert np.allclose(back[:, 0], back[:, 2])  # equal parts within a block


def test_accumulated_by_weights_conserves_the_totals_and_follows_the_weights():
    totals = np.array([[np.nan, 12.0, 30.0]])  # stamps at the positions 0, 3, 6
    weights = np.array([[1.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0]])
    hourly = disaggregate_accumulated(totals, MIDNIGHT, 7, weights)

    assert np.isnan(hourly[0, 0])
    assert hourly[0, 1:4].tolist() == [0.0, 4.0, 8.0]
    assert hourly[0, 4:7].tolist() == [10.0, 10.0, 10.0]  # no weight at all: equal parts


def test_a_missing_hour_stays_inside_its_three_hours():
    hourly = np.ones(13)
    hourly[5] = np.nan  # 05 UTC: in the block of 06 UTC, and no stamp

    accumulated = degrade_hourly(hourly, "strd", MIDNIGHT)
    assert np.isnan(accumulated[[4, 5, 6]]).all()
    assert np.allclose(accumulated[[1, 2, 3, 7, 8, 9, 10, 11, 12]], 1.0)

    instantaneous = degrade_hourly(hourly, "sp", MIDNIGHT)
    assert not np.isnan(instantaneous).any()  # a forecast never reports 05 UTC

    hourly[6] = np.nan  # a stamp: the hours up to the stamps before and after it are lost
    instantaneous = degrade_hourly(hourly, "sp", MIDNIGHT)
    assert np.isnan(instantaneous[[4, 5, 6, 7, 8]]).all()
    assert np.allclose(instantaneous[[0, 1, 2, 3, 9, 10, 11, 12]], 1.0)


def test_shortwave_weights_follow_the_sun():
    lat = np.array([14.0, 14.0])
    lon = np.array([0.0, 30.0])  # local noon two hours earlier in the east
    weights = shortwave_weights(lat, lon, MIDNIGHT, 24)

    assert weights.shape == (2, 24)
    assert (weights >= 0.0).all()
    assert weights[0, [0, 1, 2, 3, 22, 23]].tolist() == [0.0] * 6  # night at the Greenwich meridian
    assert weights[0].argmax() in (12, 13)  # the hours that end at 12 and 13 UTC hold the noon
    assert weights[0].argmax() - weights[1].argmax() == 2


def test_shortwave_that_follows_the_sun_is_restored():
    lat = np.array([14.0, -20.0])
    lon = np.array([0.0, 25.0])
    weights = shortwave_weights(lat, lon, MIDNIGHT + 1, 48)
    hourly = 3.0e6 * weights  # clear sky: radiation in proportion to the sun's height

    back = degrade_hourly(hourly, "ssrd", MIDNIGHT + 1, weights)
    assert np.allclose(back, hourly)
    assert (back[0, :3] == 0.0).all()  # night stays dark


def test_every_forcing_variable_has_exactly_one_kind():
    forcing = ["sp", "u10", "v10", "ssrd", "strd", "tp", "tcwv", "tcc", "stl1", "stl2", "swvl1", "swvl2", "t2m", "d2m"]
    assert sorted(INSTANTANEOUS + ACCUMULATED) == sorted(forcing)


def test_unknown_variable_and_missing_weights_are_refused():
    hourly = np.ones(6)
    with pytest.raises(ValueError, match="neither"):
        degrade_hourly(hourly, "LST", MIDNIGHT)
    with pytest.raises(ValueError, match="needs weights"):
        degrade_hourly(hourly, "ssrd", MIDNIGHT)
