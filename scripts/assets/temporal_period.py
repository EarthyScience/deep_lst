"""A temporal index file for a period inside an existing split: every hour from --start up to
--end (exclusive) that the parent split holds, so a period of the test year follows the hours
(and any bad-date rule) of time_indices_test.npz. The consumer thins the hours to its init
hours (splits.<split>.init_hours). Writes time_indices_<name>.npz (key time_indices, hours
since 2016-01-01, the layout of every index file) and time_indices_<name>_meta.json.

    python scripts/assets/temporal_period.py --name test_jul_aug --start 2024-07-01 --end 2024-09-01
"""

import argparse
import json
from pathlib import Path

import numpy as np

from deep_lst.dataset.preload import PRELOAD_START_DAY
from deep_lst.stores import T1H
from deep_lst.utils.io import ExperimentPaths

INDEX_EPOCH_HOUR = PRELOAD_START_DAY * 24  # hour 0 of the index files, 2016-01-01 00 UTC, on the store axis


def period_indices(parent_indices, start, end):
    """The hours of `parent_indices` from `start` up to `end` (exclusive dates, YYYY-MM-DD)."""
    first = T1H.date_to_index(start) - INDEX_EPOCH_HOUR
    stop = T1H.date_to_index(end) - INDEX_EPOCH_HOUR
    inside = (parent_indices >= first) & (parent_indices < stop)
    return parent_indices[inside].astype(np.int64)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="Name of the split: time_indices_<name>.npz.")
    parser.add_argument("--start", required=True, help="First day of the period, YYYY-MM-DD.")
    parser.add_argument("--end", required=True, help="Day after the period, YYYY-MM-DD.")
    parser.add_argument("--parent", default="test", help="Split the period is taken from (default: test).")
    parser.add_argument(
        "--out_dir", default=None, help="Folder of the files (default: assets/temporal of the repository)."
    )
    args = parser.parse_args()

    paths = ExperimentPaths()
    parent_path = paths.temporal_indices_path(args.parent)
    parent_indices = np.load(parent_path)["time_indices"]
    indices = period_indices(parent_indices, args.start, args.end)
    if len(indices) == 0:
        raise ValueError(f"no hour of {parent_path} lies in {args.start} to {args.end}")

    out_dir = Path(args.out_dir) if args.out_dir else parent_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / f"time_indices_{args.name}.npz", time_indices=indices)
    meta = {
        "generator": "deep_lst/scripts/assets/temporal_period.py",
        "parent_split": args.parent,
        "period": [args.start, args.end],
        "end_exclusive": True,
        "hours": int(len(indices)),
        "first_index": int(indices[0]),
        "last_index": int(indices[-1]),
    }
    meta_path = out_dir / f"time_indices_{args.name}_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{args.name}: {meta['hours']} hours ({indices[0]} to {indices[-1]}) -> {out_dir}")


if __name__ == "__main__":
    main()
