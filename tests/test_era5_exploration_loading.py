from types import SimpleNamespace

import numpy as np
import pytest

from deep_lst.exploration.era5 import load_band
from deep_lst.stores.grid import LatLonGrid


@pytest.mark.parametrize("source_step", [1.0, 2.0, 4.0])
def test_single_latitude_matches_the_same_row_of_a_regular_band(source_step):
    grid = LatLonGrid(np.arange(8, -1, -source_step), np.arange(0, 9, source_step), "fixture")
    shape = (24, *grid.shape, 1)
    values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)

    def get_data_box(rows, cols, start, stop, variables):
        return values[start:stop, rows, cols, :].copy()

    opened = {"grid": grid, "reader": SimpleNamespace(get_data_box=get_data_box), "field": "LST"}
    lats = np.array([4.0, 2.0])
    lons = np.array([2.0, 4.0])
    full = load_band(opened, lats, lons, (0, 1), 1, target_lat_step=-2.0)
    for row in range(len(lats)):
        one = load_band(opened, lats[row : row + 1], lons, (0, 1), 1, target_lat_step=-2.0)
        assert one.dtype == full.dtype
        np.testing.assert_array_equal(one, full[row : row + 1])
