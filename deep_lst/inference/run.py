"""The inference of a trained run: test dataset, rollout, forecast store."""

from pathlib import Path

import numpy as np
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from deep_lst.dataset.collator import Collator
from deep_lst.dataset.dataset import MultimodalDataset
from deep_lst.dataset.overrides import STATE_MODES, check_overrides, state_override_keys
from deep_lst.inference.forecast import Forecast
from deep_lst.inference.run_config import load_run_config
from deep_lst.utils import ExperimentPaths
from deep_lst.utils.config import get_keys_from_config, get_packing_keys, load_model, split_views
from deep_lst.utils.io import writing_forecast


def run_inference(cfg: DictConfig, output_path: Path | None = None) -> Path:
    """Roll the run of cfg out over its test split and write the forecast store.

    cfg is the config of conf/infer.yaml. The store of the eval set is
    experiments/<experiment>/<version>/results/<eval_name>/forecast.zarr.

    A variant (cfg.variant) is the inference with inputs overridden relative to the init time
    (cfg.overrides, deep_lst/dataset/overrides.py) or with another init fill than the trained
    one (cfg.init_fill). It writes into its own folder,
    results/analyses/<variant>/<eval_name>/, and saves its resolved config next to the store.

    output_path replaces both places; an analysis that changes the inference
    (deep_lst/analyses) passes a path in its own folder.
    Returns the path of the store."""
    paths = ExperimentPaths.from_config(cfg.get("paths"))
    config = load_run_config(cfg, paths)
    check_overrides(config)
    test_view = split_views(config)["test"]
    td_keys = get_keys_from_config(test_view)
    # init_fill: as trained unless overridden. The nowcast source follows the model (the analysis
    # head exists when it was trained with init_fill gated or always).
    trained_fill = config["objective"]["init_fill"]
    init_fill = cfg.init_fill if cfg.init_fill is not None else trained_fill
    nowcast = "analysis" if trained_fill != "none" else "history"
    if init_fill == "always" and nowcast != "analysis":
        raise ValueError(
            "init_fill=always needs a model trained with objective.init_fill gated or always (the analysis head)"
        )
    # Provisional (S5, open with Marieke): a state mode sets the start state itself, so it is not
    # combined with an init fill; lift this check here and in deep_lst/launch.py together.
    if init_fill != "none" and state_override_keys(config.get("overrides")):
        raise ValueError(f"a state mode ({list(STATE_MODES)}) needs init_fill none, got {init_fill}")

    variant = cfg.get("variant")
    overrides = config.get("overrides") or []
    changed = bool(overrides) or init_fill != trained_fill
    if output_path is None:
        if changed and variant is None:
            raise ValueError(
                "an inference with overrides, or with another init fill than the trained one, is a "
                "variant and gets its own folder: name it with variant=<name>"
            )
        if variant is not None and not changed:
            raise ValueError(f"variant {variant}: no overrides and the trained init fill, this is the plain forecast")

    lit_module, device = load_model(
        config, td_keys, experiment=cfg.experiment, version=cfg.version, prefer_best=cfg.best, paths=paths
    )

    modality_ids = config["modality_ids"]
    shared = MultimodalDataset.preload_shared(modality_ids, paths=paths, **test_view)
    dataset = MultimodalDataset.from_modalities(modality_ids, shared, paths=paths, **test_view)
    print(f"Experiment : {cfg.experiment} / {cfg.version}")
    print(f"Eval       : {cfg.eval_name}")
    print(f"init_fill  : {init_fill} (trained {trained_fill}, nowcast {nowcast})")
    if variant is not None:
        print(f"Variant    : {variant}")
    for entry in overrides:
        print(f"Override   : {entry['modality']} {entry['variables']} {entry['mode']}")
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

    save_variant = output_path is None and variant is not None
    if output_path is None:
        output_path = paths.forecast_path(cfg.experiment, cfg.version, cfg.eval_name, variant)
    with writing_forecast(output_path):
        if save_variant:
            OmegaConf.save(cfg, output_path.parent / "config.yml", resolve=True)
        forecast.predict_and_save(output_path, dataset.time_idx)
        Forecast.rechunk_store(output_path)
    return output_path
