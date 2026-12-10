"""Extract the IFS ENS control forecasts of 2024 into ifs_ens_control_2024.zarr.

The store has the layout of the product stores (era5_product.zarr: same grid, time axis, arrays
and codecs) with one more dimension, the lead time, as the forecast stores of the
WeatherGenerator group have it (deep_lst/stores/writer.py):

    data   (time_idx, step, lat, lon)  time_idx = initialisation on the hourly axis since 1970
    step   (49,)                       lead time in hours, 0 to 144 every 3 h

One shard file holds all leads of one initialisation. The values come from the dynamical.org
catalog (deep_lst/preprocessing/ifs_ens/extraction.py) and are read with IfsEnsControlReader.

The work is split into four calls:

  setup    1. Create the empty store and compare its layout with era5_product.zarr: everything
              but the step dimension and the fields of the data array must be equal.
              Skipped when the store exists; the comparison is repeated.
  inits    2. Read and write the initialisations of one array task: from --first to --last, every
              n_tasks-th one from position --task. A finished initialisation leaves a file in
              the marker folder and is skipped by a later call. Every initialisation adds a row
              to the speed log of the task, scripts/out/ifs_ens_speed_<job>_<task>.csv: read time
              per variable, fields and MB per second, failed reads, write time and shard size.
  indices  3. Register the written initialisations in _indices and list what is missing.
              Run once after all array tasks; repeating it is harmless.
  check    4. Compare random cells of random written initialisations, read with
              IfsEnsControlReader, with a direct read of the source; prints the time the reader
              needs for these cells.

The marker folder is not in the store folder: work_5 has almost no inodes left.

    python scripts/preprocessing/preprocess_ifs_ens.py setup
    sbatch scripts/preprocessing/run_ifs_ens_inits.sh 2024-07-01T00 2024-08-31T12
    python scripts/preprocessing/preprocess_ifs_ens.py indices
    python scripts/preprocessing/preprocess_ifs_ens.py check
"""

import argparse
import csv
import json
import os
import socket
import time
from pathlib import Path

import numpy as np
import pandas as pd
import zarr

from deep_lst.preprocessing.ifs_ens.extraction import (
    CONTROL_MEMBER,
    LEAD_HOURS,
    SOURCE_DATASET,
    STORE_DTYPE,
    STORE_FILL_VALUE,
    VARIABLES,
    check_source_grid,
    empty_fields,
    init_values,
    open_source,
    read_variable_with_retry,
    source_units,
)
from deep_lst.stores import IfsEnsControlReader
from deep_lst.stores.time_axis import T1H
from deep_lst.stores.writer import create_product_store, write_indices

PRODUCT_ROOT = Path("/Net/Groups/BGI/work_5/scratch/WeatherGenerator/data/deep_lst")
LOG_DIR = Path("/Net/Groups/BGI/people/mwessel/deep_lst/scripts/out")
MARKER_DIR = LOG_DIR / "ifs_ens_control_2024_inits"
MODALITY_ID = "ifs_ens_control_2024"
REFERENCE_STORE_NAME = "era5_product.zarr"
FIRST_INIT = "2024-04-01T00"  # the first initialisation of the source
LAST_INIT = "2024-12-31T12"
INIT_SPACING_HOURS = 12
CHUNK_CELLS = (103, 144)  # (lat, lon) size of the inner chunks, as in era5_product.zarr
READ_CONCURRENCY = 32  # parallel chunk requests of zarr; 32 read about 3 fields per second


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["setup", "inits", "indices", "check"])
    parser.add_argument("--first", default=FIRST_INIT, help="first initialisation (step inits)")
    parser.add_argument("--last", default=LAST_INIT, help="last initialisation, inclusive (step inits)")
    parser.add_argument("--task", type=int, default=0, help="number of the array task (step inits)")
    parser.add_argument("--n_tasks", type=int, default=1, help="number of array tasks (step inits)")
    parser.add_argument("--n_inits", type=int, default=3, help="initialisations to compare (step check)")
    parser.add_argument("--product_root", type=Path, default=PRODUCT_ROOT, help="folder of the stores")
    parser.add_argument("--marker_dir", type=Path, default=MARKER_DIR, help="folder of the marker files")
    parser.add_argument("--log_dir", type=Path, default=LOG_DIR, help="folder of the speed logs (step inits)")
    return parser.parse_args()


def init_times(first, last):
    """Initialisations from first to last, inclusive, as datetime64[h]."""
    first_hour = np.datetime64(first, "h")
    last_hour = np.datetime64(last, "h")
    return np.arange(first_hour, last_hour + 1, INIT_SPACING_HOURS)


def time_index(init):
    """Position of an initialisation on the hourly time axis (hours since 1970)."""
    return int(np.datetime64(init, "h").astype(np.int64))


# --- step 1: empty store ------------------------------------------------------------------


def forecast_attributes(source):
    """Description of the forecast in the root attributes, as the WeatherGenerator forecast stores have one."""
    units = source_units(source)
    variables = {}
    for name, source_name in VARIABLES.items():
        variables[name] = {"source_name": source_name, "units": units[name]}
    return {
        "source": SOURCE_DATASET,
        "attribution": source.attrs["attribution"],
        "license": source.attrs["license"],
        "ensemble_member": f"{CONTROL_MEMBER} (control)",
        "time_idx": "initialisation time",
        "step": f"lead time in hours, {LEAD_HOURS[0]} ... {LEAD_HOURS[-1]} every {LEAD_HOURS[1] - LEAD_HOURS[0]}",
        "initialisations": f"{FIRST_INIT} ... {LAST_INIT} every {INIT_SPACING_HOURS} hours",
        "variables": variables,
        "created": pd.Timestamp.now().strftime("%Y-%m-%dT%H:%M:%S"),
    }


def create_store(store_path, reference_path):
    lat = zarr.open_array(reference_path / "lat", mode="r")[:]
    lon = zarr.open_array(reference_path / "lon", mode="r")[:]
    source = open_source()
    check_source_grid(source, lat, lon)
    reference_attributes = zarr.open_group(reference_path, mode="r").attrs
    attributes = {"consolidated": reference_attributes["consolidated"], "forecast": forecast_attributes(source)}
    create_product_store(
        store_path,
        MODALITY_ID,
        T1H,
        lat,
        lon,
        1,
        CHUNK_CELLS,
        STORE_DTYPE,
        STORE_FILL_VALUE,
        reference_attributes["spatial_grid"],
        lead_hours=LEAD_HOURS,
        attributes=attributes,
    )


def read_metadata(array_path):
    with open(Path(array_path) / "zarr.json") as handle:
        return json.load(handle)


def without_typesize(codecs):
    """Codec configurations without the blosc typesize, which is the item size of the dtype."""
    cleaned = json.loads(json.dumps(codecs))
    for codec in cleaned:
        codec.get("configuration", {}).pop("typesize", None)
    return cleaned


def layout_differences(store_path, reference_path):
    """Compare the layout of the store with a product store on the same grid and time axis.

    The step dimension is inserted after the time dimension; apart from it the data array must
    have the shape, shard and inner chunk layout and codecs of the reference. The fields of the
    data array (dtype, fill value, attributes) are expected to differ and are not compared.

    Returns:
        A list of differences as text; empty when the layouts agree.
    """
    differences = []
    n_leads = LEAD_HOURS.size

    data = read_metadata(store_path / "data")
    reference_data = read_metadata(reference_path / "data")
    for key in ("chunk_key_encoding", "zarr_format", "node_type"):
        if data[key] != reference_data[key]:
            differences.append(f"data {key}: {data[key]} != {reference_data[key]}")

    expected_dimensions = ["time_idx", "step"] + reference_data["dimension_names"][1:]
    if data["dimension_names"] != expected_dimensions:
        differences.append(f"data dimension_names: {data['dimension_names']} != {expected_dimensions}")
    expected_shape = [reference_data["shape"][0], n_leads] + reference_data["shape"][1:]
    if data["shape"] != expected_shape:
        differences.append(f"data shape: {data['shape']} != {expected_shape}")

    shard = data["chunk_grid"]["configuration"]["chunk_shape"]
    reference_shard = reference_data["chunk_grid"]["configuration"]["chunk_shape"]
    if shard != [1, n_leads] + reference_shard[1:]:
        differences.append(f"data shard: {shard}, reference {reference_shard}")

    sharding = data["codecs"][0]["configuration"]
    reference_sharding = reference_data["codecs"][0]["configuration"]
    if sharding["chunk_shape"] != [1, n_leads] + reference_sharding["chunk_shape"][1:]:
        differences.append(
            f"data inner chunk: {sharding['chunk_shape']}, reference {reference_sharding['chunk_shape']}"
        )
    for key in ("codecs", "index_codecs", "index_location"):
        value = sharding[key]
        reference_value = reference_sharding[key]
        if key == "codecs":
            value = without_typesize(value)
            reference_value = without_typesize(reference_value)
        if value != reference_value:
            differences.append(f"data {key}: {value} != {reference_value}")

    for name in ("lat", "lon", "time_idx"):
        if read_metadata(store_path / name) != read_metadata(reference_path / name):
            differences.append(f"{name}: metadata differs")
        values = zarr.open_array(store_path / name, mode="r")[:]
        reference_values = zarr.open_array(reference_path / name, mode="r")[:]
        if not np.array_equal(values, reference_values, equal_nan=values.dtype.kind == "f"):
            differences.append(f"{name}: values differ")

    indices = read_metadata(store_path / "_indices")
    reference_indices = read_metadata(reference_path / "_indices")
    indices.pop("shape")
    reference_indices.pop("shape")
    if indices != reference_indices:
        differences.append("_indices: metadata differs")

    attributes = read_metadata(store_path)["attributes"]
    reference_attributes = read_metadata(reference_path)["attributes"]
    for key in ("EOZarr_version", "spatial_grid", "time_grid", "consolidated"):
        if attributes.get(key) != reference_attributes.get(key):
            differences.append(f"root attribute {key}: {attributes.get(key)} != {reference_attributes.get(key)}")
    return differences


def step_setup(store_path, reference_path):
    if store_path.exists():
        print(f"step 1: {store_path} exists, not created again")
    else:
        create_store(store_path, reference_path)
        print(f"step 1: created empty store {store_path}")

    differences = layout_differences(store_path, reference_path)
    if differences:
        raise RuntimeError("layout differs from the reference store:\n" + "\n".join(differences))
    print(f"step 1: layout equals {reference_path.name} with the step dimension added (fields not compared)")
    n_inits = init_times(FIRST_INIT, LAST_INIT).size
    print(f"step 1: {n_inits} initialisations from {FIRST_INIT} to {LAST_INIT}")


# --- step 2: initialisations ----------------------------------------------------------------


def marker_path(marker_dir, init):
    return marker_dir / f"{time_index(init)}.json"


def speed_log_path(log_dir, task):
    """Speed log of one array task; each task writes its own file, so no two tasks append to one."""
    job = os.environ.get("SLURM_ARRAY_JOB_ID", "local")
    return log_dir / f"ifs_ens_speed_{job}_{task}.csv"


def shard_bytes(store_path, init):
    """Size on disk of the shard file of one initialisation."""
    shard_files = (store_path / "data").glob(f"c.{time_index(init)}.*")
    return sum(path.stat().st_size for path in shard_files)


def append_speed_row(log_path, row):
    """Append one row to the speed log; the header is written with the first row."""
    is_new = not log_path.exists()
    with open(log_path, "a", newline="") as handle:
        log_writer = csv.DictWriter(handle, fieldnames=list(row))
        if is_new:
            log_writer.writeheader()
        log_writer.writerow(row)


def speed_row(init, task, status, values, read_seconds, n_failed, write_seconds, written_bytes):
    """Speed of reading and writing one initialisation, as one row of the speed log.

    values_mb is the size of the values as float32: what one initialisation holds, not the bytes
    sent over the network (the source sends compressed GRIB messages).
    """
    total_read_seconds = sum(read_seconds.values())
    n_fields = len(read_seconds) * LEAD_HOURS.size
    values_mb = values.nbytes / 1e6
    shard_mb = written_bytes / 1e6
    row = {
        "init": str(init),
        "time_idx": time_index(init),
        "status": status,
        "host": socket.gethostname().split(".")[0],
        "task": task,
        "finished_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%S"),
        "n_fields": n_fields,
        "values_mb": round(values_mb, 1),
        "read_s": round(total_read_seconds, 1),
        "fields_per_s": round(n_fields / total_read_seconds, 2),
        "read_mb_per_s": round(values_mb / total_read_seconds, 1),
        "n_failed_reads": n_failed,
        "write_s": round(write_seconds, 1),
        "shard_mb": round(shard_mb, 1),
        "write_mb_per_s": round(shard_mb / write_seconds, 1) if write_seconds > 0 else "",
    }
    for name, seconds in read_seconds.items():
        row[f"read_s_{name}"] = round(seconds, 1)
    return row


def step_inits(store_path, marker_dir, log_dir, first, last, task, n_tasks):
    marker_dir.mkdir(parents=True, exist_ok=True)
    log_path = speed_log_path(log_dir, task)
    zarr.config.set({"async.concurrency": READ_CONCURRENCY})
    data = zarr.open_array(store_path / "data", mode="r+")
    source = open_source()
    inits = init_times(first, last)[task::n_tasks]
    print(f"step 2: task {task} of {n_tasks}: {inits.size} initialisations from {first} to {last}", flush=True)
    print(f"step 2: speed log {log_path}", flush=True)

    for init in inits:
        marker = marker_path(marker_dir, init)
        if marker.exists():
            print(f"step 2: {init} has a marker, skipped", flush=True)
            continue

        values, read_seconds, n_failed = init_values(source, str(init))

        empty = empty_fields(values)
        write_seconds = 0.0
        written_bytes = 0
        if empty:
            status = "missing_fields"
        else:
            start_time = time.perf_counter()
            data[time_index(init)] = values
            write_seconds = time.perf_counter() - start_time
            written_bytes = shard_bytes(store_path, init)
            status = "written"

        record = {"init": str(init), "time_idx": time_index(init), "status": status, "empty_fields": empty}
        with open(marker, "w") as handle:
            json.dump(record, handle)
        row = speed_row(init, task, status, values, read_seconds, n_failed, write_seconds, written_bytes)
        append_speed_row(log_path, row)
        print(
            f"step 2: {init} {status}, read in {row['read_s']:.0f} s ({row['fields_per_s']} fields/s, "
            f"{n_failed} failed reads), written in {write_seconds:.0f} s"
            + (f", empty: {', '.join(empty)}" if empty else ""),
            flush=True,
        )


# --- step 3: indices ------------------------------------------------------------------------


def step_indices(store_path, marker_dir):
    records = []
    for path in sorted(marker_dir.glob("*.json")):
        with open(path) as handle:
            records.append(json.load(handle))
    written = sorted(record["time_idx"] for record in records if record["status"] == "written")
    write_indices(store_path, written)
    print(f"step 3: {len(written)} initialisations registered in _indices")

    for record in records:
        if record["status"] != "written":
            print(f"step 3: {record['init']} not written ({record['status']}): {', '.join(record['empty_fields'])}")
    with_marker = {record["time_idx"] for record in records}
    without_marker = [str(init) for init in init_times(FIRST_INIT, LAST_INIT) if time_index(init) not in with_marker]
    print(f"step 3: {len(without_marker)} initialisations of {FIRST_INIT} ... {LAST_INIT} not processed yet")
    if without_marker:
        print("        " + ", ".join(without_marker[:20]) + (" ..." if len(without_marker) > 20 else ""))


# --- step 4: check --------------------------------------------------------------------------


def step_check(store_path, n_inits):
    """Store values, read with the reader, against the source, for random inits, leads, cells."""
    reader = IfsEnsControlReader(store_path)
    written = reader.available_indices[:, 1]
    if written.size == 0:
        raise RuntimeError("no initialisation registered; run the step indices first")
    rng = np.random.default_rng()
    chosen_inits = rng.choice(written, size=min(n_inits, written.size), replace=False)
    n_lat, n_lon = reader.spatial_grid.shape
    rows = rng.integers(0, n_lat * n_lon, size=200)
    lead_positions = rng.choice(LEAD_HOURS.size, size=3, replace=False)
    lat_index, lon_index = reader.spatial_grid.rows_to_lat_lon_index(rows)
    source = open_source()

    n_compared = 0
    for init_index in chosen_inits:
        init = np.datetime64(int(init_index), "h")
        start_time = time.perf_counter()
        stored = reader.get_data_multi([(row, init_index) for row in rows])  # (cells, leads, variables)
        read_back_seconds = time.perf_counter() - start_time
        print(
            f"step 4: {init}: {rows.size} cells x all leads and variables read from the store in {read_back_seconds:.1f} s"
        )
        for channel, name in enumerate(reader.variables):
            direct, _ = read_variable_with_retry(source, VARIABLES[name], str(init))  # (leads, lat, lon)
            for position in lead_positions:
                expected = direct[position][lat_index, lon_index].astype(np.float32)
                got = stored[:, position, channel]
                if not np.array_equal(got, expected, equal_nan=True):
                    raise RuntimeError(f"{init} {name} lead {LEAD_HOURS[position]} h: store differs from the source")
                n_compared += got.size
        print(
            f"step 4: {init}: {len(reader.variables)} variables x {lead_positions.size} leads x {rows.size} cells equal",
            flush=True,
        )
    print(f"step 4: {n_compared} values equal to the source (float32)")


def main():
    args = parse_arguments()
    store_path = args.product_root / f"{MODALITY_ID}.zarr"
    reference_path = args.product_root / REFERENCE_STORE_NAME

    if args.step == "setup":
        step_setup(store_path, reference_path)
    elif args.step == "inits":
        step_inits(store_path, args.marker_dir, args.log_dir, args.first, args.last, args.task, args.n_tasks)
    elif args.step == "indices":
        step_indices(store_path, args.marker_dir)
    elif args.step == "check":
        step_check(store_path, args.n_inits)


if __name__ == "__main__":
    main()
