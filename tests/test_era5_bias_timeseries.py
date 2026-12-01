import numpy as np
import pandas as pd
import pytest
import xarray as xr
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from deep_lst.exploration.era5 import figure_bias_timeseries


@pytest.fixture
def bias_cubes():
    def cubes(year):
        dates = pd.to_datetime([f"{year}-01-01", f"{year}-12-31"])
        return {
            "hourly": xr.Dataset(
                {"continent_bias": ("time", [1.0, 2.0]), "continent_n_cells": ("time", [3, 4])},
                coords={"time": dates},
            ),
            "daily": xr.Dataset(
                {"continent_bias_mean": ("day", [5.0, 6.0]), "continent_n_cells": ("day", [3, 4])},
                coords={"day": dates},
            ),
            "monthly": xr.Dataset({"continent_bias": ("month", np.arange(12.0))}, attrs={"year": year}),
        }

    return cubes


@pytest.mark.parametrize("year, feb_days", [(2024, 29), (2025, 28), (2028, 29)])
def test_bias_timeseries_uses_saved_year(monkeypatch, tmp_path, bias_cubes, year, feb_days):
    observed = {}
    stairs = Axes.stairs

    def capture_stairs(self, values, edges, **kwargs):
        observed["edges"] = pd.DatetimeIndex(edges)
        np.testing.assert_array_equal(values, np.arange(12.0))
        return stairs(self, values, edges, **kwargs)

    def capture_save(self, path):
        observed["title"] = self._suptitle.get_text()
        np.testing.assert_array_equal(self.axes[0].lines[0].get_ydata(), [1.0, 2.0])
        np.testing.assert_array_equal(self.axes[0].lines[1].get_ydata(), [5.0, 6.0])

    monkeypatch.setattr(Axes, "stairs", capture_stairs)
    monkeypatch.setattr(Figure, "savefig", capture_save)
    figure_bias_timeseries(bias_cubes(year), tmp_path)

    assert observed["title"].endswith(str(year))
    assert len(observed["edges"]) == 13
    assert observed["edges"][0] == pd.Timestamp(year, 1, 1)
    assert observed["edges"][-1] == pd.Timestamp(year + 1, 1, 1)
    assert (observed["edges"][2] - observed["edges"][1]).days == feb_days


def test_bias_timeseries_rejects_mismatched_years(tmp_path, bias_cubes):
    cubes = bias_cubes(2025)
    cubes["monthly"].attrs["year"] = 2024
    with pytest.raises(ValueError, match="bias dates must match"):
        figure_bias_timeseries(cubes, tmp_path)
