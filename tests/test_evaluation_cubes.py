import dask
import dask.array as da
import numpy as np
import pytest
import xarray as xr

from deep_lst.evaluation import cubes


@pytest.mark.parametrize(("time_name", "pixel"), [("time", 0), ("valid_time", 5), ("time", -1)])
def test_series_at_pixel_reads_only_its_spatial_chunk(time_name, pixel):
    visits = []
    values = np.arange(24, dtype=np.float64).reshape(4, 6)
    values[2, [0, 5]] = np.nan

    @dask.delayed
    def read_block(time_start, pixel_start):
        visits.append((time_start, pixel_start))
        return values[time_start : time_start + 2, pixel_start : pixel_start + 2]

    chunks = da.block(
        [
            [da.from_delayed(read_block(time, column), shape=(2, 2), dtype=values.dtype) for column in (0, 2, 4)]
            for time in (0, 2)
        ]
    )
    epoch = np.datetime64("2023-01-01T00")
    times = epoch + np.arange(4).astype("timedelta64[h]")
    valid_times = epoch + np.array([[-1, 0, 2], [1, 3, 5]]).astype("timedelta64[h]")
    dataset = xr.Dataset({"LST": ((time_name, "sample"), chunks)}, coords={time_name: times})
    expected = np.array([[np.nan, values[0, pixel], np.nan], [values[1, pixel], values[3, pixel], np.nan]])

    with dask.config.set(scheduler="synchronous"):
        result = cubes.series_at_pixel(dataset, valid_times, pixel)

    np.testing.assert_array_equal(result, expected)
    assert result.dtype == np.float32
    assert sorted(visits) == [(time, (pixel % 6) // 2 * 2) for time in (0, 2)]


def test_series_at_pixel_keeps_the_same_result_for_an_eager_array():
    times = np.arange("2023-01-01T00", "2023-01-01T03", dtype="datetime64[h]")
    dataset = xr.Dataset(
        {
            "unused": (("valid_time", "pixel"), np.zeros((3, 2))),
            "skt": (("valid_time", "pixel"), [[10, 11], [12, np.nan], [14, 15]]),
        },
        coords={"valid_time": times},
        attrs={"variable": "skt"},
    )
    result = cubes.series_at_pixel(dataset, times.reshape(1, 3), 1)
    np.testing.assert_array_equal(result, [[11, np.nan, 15]])
    assert result.dtype == np.float32


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int16])
def test_baseline_cube_retains_values_without_copying_float32(monkeypatch, dtype):
    values = np.array([[10, 11], [12, 13], [14, 15]], dtype=dtype)
    times = np.arange("2023-01-01T00", "2023-01-01T03", dtype="datetime64[h]")
    source = xr.Dataset({"skt": (("valid_time", "pixel"), values)}, coords={"valid_time": times})
    initialised = xr.Dataset(coords={"init": times[[0, 2]], "lead": [0, 1]})
    hourly_gather = cubes.hourly_gather

    def gather(times, series, valid_times):
        assert series.dtype == np.float32
        assert np.shares_memory(values, series) == (dtype == np.float32)
        return hourly_gather(times, series, valid_times)

    monkeypatch.setattr(cubes.xr, "open_dataset", lambda path: source)
    monkeypatch.setattr(cubes, "hourly_gather", gather)
    result = cubes.baseline_cube("unused.nc", initialised)
    np.testing.assert_array_equal(result, [[[10, 11], [12, 13]], [[14, 15], [np.nan, np.nan]]])
