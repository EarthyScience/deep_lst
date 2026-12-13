import numpy as np
import pytest
import xarray as xr

from deep_lst.evaluation.stats import select_example_pixel


def pixel_daily(values):
    return xr.Dataset(
        {"rmse_ss": (("window", "baseline", "day", "pixel"), np.asarray(values)[None, None, None, :])},
        coords={"window": ["all"], "baseline": ["clim_smooth"], "day": [10]},
    )


def test_example_pixel_reports_when_all_scores_are_invalid():
    with pytest.raises(ValueError, match="no finite skill for an example pixel on day 10"):
        select_example_pixel(pixel_daily([np.nan, np.inf, -np.inf]), day=10)


def test_example_pixel_keeps_the_existing_nonempty_ranking():
    assert select_example_pixel(pixel_daily([0.3, np.nan, 0.15, 0.6]), day=10) == (0, 0.3)


def test_example_pixel_keeps_invalid_day_visible():
    with pytest.raises(KeyError):
        select_example_pixel(pixel_daily([1.0]), day=3)
