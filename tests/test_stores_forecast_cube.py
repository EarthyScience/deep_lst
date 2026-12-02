"""ForecastCubeReader on a synthetic forecast store, and the layout gate of preprocess_ifs_ens.py.

A value of the synthetic store is (field number + 1) * 1000 + init position * 100
+ lead position * 10 + row % 10, so every expected value below can be worked out by hand.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from deep_lst.stores import T1H, IfsEnsControlReader, get_data_reader

zarr = pytest.importorskip("zarr", minversion="3.4.2")
from deep_lst.stores import writer  # noqa: E402  (needs zarr >= 3.4.2)

FIRST_INIT = 476952  # 2024-05-30T00
INIT_SPACING = 12
LEAD_HOURS = [0, 3, 6]
N_LAT, N_LON = 6, 8
SCRIPT = Path(__file__).parents[1] / "scripts" / "preprocessing" / "preprocess_ifs_ens.py"


def synthetic_grid():
    lat = 10.0 - 0.5 * np.arange(N_LAT)
    lon = 20.0 + 0.5 * np.arange(N_LON)
    return lat, lon


@pytest.fixture
def forecast_store(tmp_path):
    """Three initialisations 12 h apart, three leads, two float32 fields; the last longitude is NaN."""
    lat, lon = synthetic_grid()
    dtype = np.dtype([("t2m", "<f4"), ("tp", "<f4")])
    written_steps = FIRST_INIT + INIT_SPACING * np.arange(3)
    values = np.zeros((3, len(LEAD_HOURS), N_LAT, N_LON), dtype=dtype)
    cell_part = np.arange(N_LAT * N_LON).reshape(N_LAT, N_LON) % 10
    for field_number, field in enumerate(dtype.names):
        for init_position in range(3):
            for lead_position in range(len(LEAD_HOURS)):
                part = (field_number + 1) * 1000 + init_position * 100 + lead_position * 10
                values[field][init_position, lead_position] = part + cell_part
    values[..., -1] = np.array((np.nan, np.nan), dtype=dtype)
    path = tmp_path / "ifs_ens_control_2024.zarr"
    writer.write_product_store(
        path,
        "ifs_ens_control_2024",
        T1H,
        lat,
        lon,
        1,
        (N_LAT // 2, N_LON // 2),
        written_steps,
        values,
        (np.nan, np.nan),
        "synthetic",
        lead_hours=LEAD_HOURS,
    )
    return path


def test_the_store_is_read_by_its_registered_reader(forecast_store):
    reader = get_data_reader("ifs_ens_control_2024", forecast_store)
    assert isinstance(reader, IfsEnsControlReader)
    assert reader.variables == ["t2m", "tp"]
    assert reader.lead_hours.tolist() == LEAD_HOURS
    assert reader.data_arr.shape == (len(T1H), 3, N_LAT, N_LON)
    assert reader.available_indices[:, 1].tolist() == [FIRST_INIT, FIRST_INIT + 12, FIRST_INIT + 24]


def test_writer_adds_the_step_dimension(forecast_store):
    data = zarr.open_array(forecast_store / "data", mode="r")
    assert data.metadata.dimension_names == ("time_idx", "step", "lat", "lon")
    assert data.shards == (1, 3, N_LAT, N_LON)
    assert data.chunks == (1, 3, N_LAT // 2, N_LON // 2)
    step = zarr.open_array(forecast_store / "step", mode="r")
    assert step.attrs.asdict() == {"long_name": "lead time", "units": "hours"}


def test_get_data_single_gives_all_leads(forecast_store):
    reader = IfsEnsControlReader(forecast_store)
    row = 2 * N_LON + 3
    values = reader.get_data_single(row, FIRST_INIT + 12)
    assert values.shape == (3, 2)
    assert values.dtype == np.float32
    # second init, row 19: t2m 1000 + 100 + lead * 10 + 9, tp 2000 + 100 + lead * 10 + 9
    assert values[:, 0].tolist() == [1109.0, 1119.0, 1129.0]
    assert values[:, 1].tolist() == [2109.0, 2119.0, 2129.0]
    assert np.all(np.isnan(reader.get_data_single(2 * N_LON + N_LON - 1, FIRST_INIT)))
    assert np.all(np.isnan(reader.get_data_single(row, FIRST_INIT + 6)))  # between two inits


def test_get_data_multi_keeps_the_order_of_the_pairs(forecast_store):
    reader = IfsEnsControlReader(forecast_store)
    pairs = [(19, FIRST_INIT + 24), (3, FIRST_INIT), (40, FIRST_INIT + 12), (3, FIRST_INIT + 1)]
    values = reader.get_data_multi(pairs)
    assert values.shape == (4, 3, 2)
    for position, (row, init) in enumerate(pairs):
        single = reader.get_data_single(row, init)
        assert np.array_equal(values[position], single, equal_nan=True)


def test_get_data_series_equals_get_data_multi(forecast_store):
    reader = IfsEnsControlReader(forecast_store)
    rows = np.array([0, 5, 3 * N_LON + 2, 5 * N_LON + 6, 2 * N_LON + N_LON - 1])
    time_start, time_stop = FIRST_INIT - 1, FIRST_INIT + 25
    series = reader.get_data_series(rows, time_start, time_stop)
    assert series.shape == (5, 26, 3, 2)
    for position, row in enumerate(rows):
        pairs = [(int(row), int(step)) for step in range(time_start, time_stop)]
        assert np.array_equal(series[position], reader.get_data_multi(pairs), equal_nan=True)
    written = [1, 13, 25]  # positions of the three inits in the range
    assert not np.isnan(series[:4, written]).any()
    assert np.all(np.isnan(np.delete(series, written, axis=1)))


def test_get_data_box_and_spatial_chunks(forecast_store):
    reader = IfsEnsControlReader(forecast_store)
    rectangles = reader.spatial_chunks()
    assert rectangles == [
        (slice(0, 3), slice(0, 4)),
        (slice(0, 3), slice(4, 8)),
        (slice(3, 6), slice(0, 4)),
        (slice(3, 6), slice(4, 8)),
    ]
    box = reader.get_data_box(slice(1, 5), slice(2, 8), FIRST_INIT, FIRST_INIT + 13)
    assert box.shape == (13, 3, 4, 6, 2)
    lat_index, lon_index = np.meshgrid(np.arange(1, 5), np.arange(2, 8), indexing="ij")
    rows = reader.spatial_grid.lat_lon_index_to_rows(lat_index.ravel(), lon_index.ravel())
    series = reader.get_data_series(rows, FIRST_INIT, FIRST_INIT + 13)  # (cells, inits, leads, variables)
    expected = series.reshape(4, 6, 13, 3, 2).transpose(2, 3, 0, 1, 4)
    assert np.array_equal(box, expected, equal_nan=True)


def load_preprocess_script():
    spec = importlib.util.spec_from_file_location("preprocess_ifs_ens", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def create_store(path, chunk_cells, lead_hours):
    lat = 90.0 - 0.25 * np.arange(206)
    lon = -180.0 + 0.25 * np.arange(288)
    dtype = np.dtype([("t2m", "<f4")])
    writer.create_product_store(
        path,
        path.stem,
        T1H,
        lat,
        lon,
        1 if lead_hours is not None else 96,
        chunk_cells,
        dtype,
        (np.nan,),
        "ERA5LandGrid_Equiangular",
        lead_hours=lead_hours,
        attributes={"consolidated": True},
    )


def test_layout_gate_accepts_the_step_dimension_only(tmp_path):
    script = load_preprocess_script()
    reference = tmp_path / "era5_product.zarr"
    create_store(reference, (103, 144), None)

    same_layout = tmp_path / "ifs_ens_control_2024.zarr"
    create_store(same_layout, (103, 144), script.LEAD_HOURS)
    assert script.layout_differences(same_layout, reference) == []

    other_chunks = tmp_path / "other_chunks.zarr"
    create_store(other_chunks, (103, 72), script.LEAD_HOURS)
    differences = script.layout_differences(other_chunks, reference)
    assert any("inner chunk" in difference for difference in differences)


def test_empty_fields_names_the_fields_without_values():
    from deep_lst.preprocessing.ifs_ens.extraction import LEAD_HOURS as SOURCE_LEADS
    from deep_lst.preprocessing.ifs_ens.extraction import STORE_DTYPE, empty_fields

    values = np.zeros((SOURCE_LEADS.size, 2, 3), dtype=STORE_DTYPE)
    assert empty_fields(values) == []
    values["tp"][1] = np.nan
    values["skt"][0, 0, 0] = np.nan  # one missing cell is not an empty field
    assert empty_fields(values) == ["tp 3h"]


def test_speed_log_has_one_header_and_one_row_per_init(forecast_store, tmp_path):
    script = load_preprocess_script()
    first_init = np.datetime64(FIRST_INIT, "h")
    assert script.shard_bytes(forecast_store, first_init) > 0  # c.<time_idx>.0.0.0 of the fixture
    values = np.zeros((script.LEAD_HOURS.size, 2, 3), dtype=np.dtype([("t2m", "<f4"), ("tp", "<f4")]))
    read_seconds = {"t2m": 10.0, "tp": 30.0}
    log_path = tmp_path / "speed.csv"
    for init in (first_init, first_init + 12):
        row = script.speed_row(init, 3, "written", values, read_seconds, 1, 2.0, 4_000_000)
        script.append_speed_row(log_path, row)

    lines = log_path.read_text().splitlines()
    assert len(lines) == 3
    header = lines[0].split(",")
    first_row = dict(zip(header, lines[1].split(",")))
    assert first_row["time_idx"] == str(FIRST_INIT)
    assert first_row["n_fields"] == str(2 * script.LEAD_HOURS.size)
    assert first_row["read_s"] == "40.0"
    assert first_row["fields_per_s"] == str(round(2 * script.LEAD_HOURS.size / 40.0, 2))
    assert first_row["write_mb_per_s"] == "2.0"
    assert first_row["read_s_tp"] == "30.0"
