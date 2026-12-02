"""A spatial selection without the sites whose hourly forcing is missing at every hour.

Some sites of a selection lie on cells that a forcing store holds no value for, at any hour:
water and coast cells of ERA5 or ERA5-Land. Training tolerates their missing inputs, but a
forcing source does not (deep_lst/dataset/overrides.py: a value that is not finite raises), so
the IFS fine-tuning (docs/ROADMAP.md, S9) trains on a selection without them, the same for
every arm.

The inputs are those of a run (its saved config): every variable of the hourly leaf `data` of
the modalities named. A site is left out when one of these variables has no finite value at
any hour of the preload axis (2016 to 2025). Writes indices_<name>.npz with every array of the
parent selection for the sites kept, and indices_<name>_meta.json with the sites left out.

    python scripts/assets/selection_without_missing_inputs.py --parent mtg_new --name mtg_new_ft \\
        --run v19_mlp_rollout_smoothl1_h24_full_notcc

Run from the repository root; the preload of the parent selection needs about 30 GB.
"""

import argparse
import json
import time

import numpy as np

from deep_lst.dataset.dataset import MultimodalDataset
from deep_lst.launch import VERSION, load_yaml
from deep_lst.utils.config import migrate_config, split_views
from deep_lst.utils.io import ExperimentPaths

HOURS_PER_BLOCK = 8760  # the preload axis is scanned a year at a time


def never_finite(column):
    """For every cell: whether a variable has no finite value at any hour.

    Args:
        column: Preloaded values, (n_cells, n_hours, n_variables).

    Returns:
        Bool (n_cells, n_variables).
    """
    finite_somewhere = np.zeros((column.shape[0], column.shape[2]), dtype=bool)
    for start in range(0, column.shape[1], HOURS_PER_BLOCK):
        block = column[:, start : start + HOURS_PER_BLOCK]
        finite_somewhere |= np.isfinite(block).any(axis=1)
    return ~finite_somewhere


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parent", required=True, help="selection to start from")
    parser.add_argument("--name", required=True, help="name of the new selection")
    parser.add_argument("--run", required=True, help="run whose inputs are checked (its saved config)")
    parser.add_argument("--modalities", nargs="+", default=["era5", "era5_land"])
    args = parser.parse_args()

    paths = ExperimentPaths()
    config = migrate_config(load_yaml(paths.experiment_dir(args.run) / VERSION / "config.yml"))
    view = split_views(config)["train"]
    view["spatial"] = args.parent
    view["overrides"] = []
    start_time = time.perf_counter()
    shared = MultimodalDataset.preload_shared(config["modality_ids"], paths=paths, **view)
    print(f"preload of {args.parent}: {time.perf_counter() - start_time:.0f} s")

    anchor_ids = np.asarray(shared["anchor_ids"])  # sorted src_indices of the parent
    left_out = {}
    for modality in args.modalities:
        names = shared["var_names"][modality]["data"]
        column = shared["columns"][modality]["data"].numpy()
        missing = never_finite(column)  # (cells, variables)
        anchor_rows = shared["inverse"][modality]
        missing_at_anchor = missing[anchor_rows]  # (anchors, variables)
        anchor_lonlat = shared["cell_lonlat"][modality][anchor_rows]
        affected = np.flatnonzero(missing_at_anchor.any(axis=1))
        for position in affected:
            anchor = int(anchor_ids[position])
            lonlat = [round(float(value), 3) for value in anchor_lonlat[position]]
            entry = left_out.setdefault(anchor, {})
            entry[f"{modality}_cell_lon_lat"] = lonlat
            entry[modality] = [name for name, gone in zip(names, missing_at_anchor[position]) if gone]
        print(f"{modality}: {affected.size} sites with an input that is never finite, of {names}")

    parent_path = paths.spatial_indices_path(args.parent)
    parent = np.load(parent_path)
    keep = ~np.isin(parent["src_indices"], list(left_out))
    arrays = {key: parent[key][keep] for key in parent.files}
    out_path = paths.spatial_indices_path(args.name)
    np.savez(out_path, **arrays)
    meta = {
        "generator": "deep_lst/scripts/assets/selection_without_missing_inputs.py",
        "parent": args.parent,
        "run": args.run,
        "modalities": args.modalities,
        "rule": "left out: a site with an hourly input of these modalities that has no finite value at any hour",
        "n_sites": int(keep.sum()),
        "left_out": {str(anchor): entry for anchor, entry in sorted(left_out.items())},
    }
    with open(out_path.with_name(f"indices_{args.name}_meta.json"), "w") as handle:
        json.dump(meta, handle, indent=2)
    print(f"{args.name}: {int(keep.sum())} of {keep.size} sites -> {out_path}")


if __name__ == "__main__":
    main()
