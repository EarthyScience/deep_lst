"""The inference of a trained run: test dataset, rollout, forecast store."""

from pathlib import Path

import numpy as np
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from deep_lst.dataset.collator import Collator
from deep_lst.dataset.dataset import MultimodalDataset
from deep_lst.inference.forecast import Forecast
from deep_lst.inference.run_config import load_run_config
from deep_lst.utils import ExperimentPaths
from deep_lst.utils.config import get_keys_from_config, get_packing_keys, load_model, split_views


def run_inference(cfg: DictConfig, output_path: Path | None = None) -> Path:
    """Roll the run of cfg out over its test split and write the forecast store.

    cfg is the config of conf/infer.yaml. output_path replaces the store of the eval set,
    experiments/<experiment>/<version>/results/<eval_name>/forecast.zarr; an analysis that
    changes the inference (deep_lst/analyses) passes a path in its own folder.
    Returns the path of the store."""
    paths = ExperimentPaths.from_config(cfg.get("paths"))
    config = load_run_config(cfg, paths)
    test_view = split_views(config)["test"]
    td_keys = get_keys_from_config(test_view)
    # init_fill: as trained unless overridden. The nowcast source follows the model (the analysis
    # head exists when it was trained with init_fill gated or always); a deviating init_fill
    # writes forecast_<init_fill>.zarr next to the canonical store.
    trained_fill = config["objective"]["init_fill"]
    init_fill = cfg.init_fill if cfg.init_fill is not None else trained_fill
    nowcast = "analysis" if trained_fill != "none" else "history"
    if init_fill == "always" and nowcast != "analysis":
        raise ValueError(
            "init_fill=always needs a model trained with objective.init_fill gated or always (the analysis head)"
        )
    suffix = "" if init_fill == trained_fill else f"_{init_fill}"

    lit_module, device = load_model(
        config, td_keys, experiment=cfg.experiment, version=cfg.version, prefer_best=cfg.best
    )

    modality_ids = config["modality_ids"]
    shared = MultimodalDataset.preload_shared(modality_ids, paths=paths, **test_view)
    dataset = MultimodalDataset.from_modalities(modality_ids, shared, paths=paths, **test_view)
    print(f"Experiment : {cfg.experiment} / {cfg.version}")
    print(f"Eval       : {cfg.eval_name}")
    print(f"init_fill  : {init_fill} (trained {trained_fill}, nowcast {nowcast})")
    print(f"Dataset    : {len(dataset.spatial_idx)} pixels × {len(dataset.time_idx)} init times")

    # The streaming zarr write assumes time-major iteration in sorted pixel and time order
    # (Forecast scatters by sorted-unique spatial_idx; init_time slots advance sequentially).
    n_spatial = len(dataset.spatial_idx)
    if not np.array_equal(dataset.indices[:n_spatial, 0], dataset.spatial_idx):
        raise RuntimeError(
            "Dataset pixel order differs from sorted spatial_idx — the forecast.zarr scatter "
            "would assign predictions to wrong pixels. Check the sampled zarr's spatial_idx ordering."
        )
    if not np.array_equal(dataset.indices[::n_spatial, 1], dataset.time_idx):
        raise RuntimeError(
            "Dataset init_time order differs from sorted time_idx — the forecast.zarr init_time "
            "slots would be mislabeled. Check the temporal indices npz ordering."
        )

    loader = DataLoader(
        dataset,
        batch_size=config["analysis"]["batch_size"],
        num_workers=config["analysis"]["num_workers"],
        shuffle=False,
        drop_last=False,
        collate_fn=Collator(config["model"]["name"], get_packing_keys(test_view)),
        pin_memory=config["analysis"].get("pin_memory", False),
        persistent_workers=config["analysis"]["num_workers"] > 0,
        prefetch_factor=config["analysis"].get("prefetch_factor", 2),
    )

    forecast = Forecast(
        model=lit_module,
        device=device,
        loader=loader,
        td_keys=td_keys,
        config=test_view,
        spatial_indices=dataset.spatial_idx,
        pixel_lonlat=dataset.pixel_lonlat(),
        non_land=dataset.non_land_mask(),
        prediction_mode=config["objective"]["kind"],
        apply_lw_mask=cfg.land_water_mask,
        init_fill=init_fill,
        nowcast=nowcast,
    )

    if output_path is None:
        output_path = paths.forecast_path(cfg.experiment, cfg.version, cfg.eval_name, suffix)
    forecast.predict_and_save(output_path, dataset.time_idx)
    Forecast.rechunk_store(output_path)
    return output_path
