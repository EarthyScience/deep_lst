"""Finetune a pre-trained model on a new config (e.g. another horizon, or other forcing).

Loads weights from a pre-trained checkpoint and continues training with a new
Hydra-composed config — typically a longer horizon, forcing overrides
(deep_lst/dataset/overrides.py) and/or lower lr. Architecture (hidden_sizes, use_residual) is
taken from the source checkpoint's saved config.yml automatically; any CLI overrides on those
fields are ignored to keep the state_dict loadable. The weights are loaded strictly.

The fine-tuned run gets its own folder, so its name (choices and tag) must differ from that of
its source. The best checkpoint is chosen on the validation split; there is no test step, the
scoring is done by inference and evaluation (deep_lst/launch.py).

Usage, with an experiment file that names from_run (deep_lst/launch.py, stage finetune):
    python deep_lst/finetune.py +experiments=<run>

or on the command line:
    python deep_lst/finetune.py \\
        model=mlp objective=rollout loss=smoothl1 horizon=h72 tag=<tag> \\
        from_run=v18_mlp_rollout_smoothl1_h24_full/version_0

Override any single value on the CLI:
    python deep_lst/finetune.py ... training.max_epochs=40 checkpoint=last
"""

import json
import os
import subprocess
import time
from pathlib import Path

import hydra
import pytorch_lightning as pl
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import loggers as lgrs
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

from deep_lst.dataset.data_module import LitDataModule
from deep_lst.lit_module import LitModelModule
from deep_lst.utils import ExperimentPaths
from deep_lst.utils.config import (
    build_model,
    experiment_name,
    get_keys_from_config,
    migrate_config,
    split_views,
    validate_config,
)
from deep_lst.utils.io import check_stats_transform, load_inc_variances, stats_spatial

print("SLURM_NODELIST:", os.environ.get("SLURM_NODELIST"))
print("SLURM_JOB_GPUS:", os.environ.get("SLURM_JOB_GPUS"))


def _git_hash() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
        )
    except Exception:
        return "unknown"


@hydra.main(config_path="../conf", config_name="finetune", version_base="1.3")
def main(cfg: DictConfig) -> None:
    config = OmegaConf.to_container(cfg, resolve=True)
    choices = HydraConfig.get().runtime.choices
    validate_config(config)
    pl.seed_everything(config["seed"], workers=True)

    smoke = config.pop("smoke", False)
    tag = config.pop("tag", None)
    from_run = config.pop("from_run")
    checkpoint_choice = config.pop("checkpoint", "best")
    config.pop("launch", None)  # the launch block of an experiment file, read by deep_lst/launch.py

    name = experiment_name(config, choices)
    if tag:
        name = f"{name}_{tag}"

    if smoke:
        print(">>> SMOKE MODE: overriding training limits.")
        config["training"]["max_epochs"] = 1
        config["training"]["limit_train_batches"] = 3
        config["training"]["limit_val_batches"] = 3
        config["training"]["limit_test_batches"] = 3
        config["training"]["overfit_batches"] = 0.0
        config["wandb_logger"] = False
        name = f"{name}_smoke"
    config["name"] = name

    paths = ExperimentPaths.from_config(config.get("paths"))
    from_parts = from_run.split("/")
    if len(from_parts) != 2:
        raise ValueError(f"from_run must be EXPERIMENT/VERSION, got: {from_run!r}")
    from_experiment, from_version = from_parts
    if name == from_experiment:
        raise ValueError(f"the fine-tuned run would be named {name}, as its source: give it another tag")

    if checkpoint_choice == "best":
        ckpt_path = paths.best_checkpoint(from_experiment, from_version)
    else:
        ckpt_path = paths.checkpoint_dir(from_experiment, from_version) / "last.ckpt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"last.ckpt not found at {ckpt_path}")

    print(f"Loading weights from: {ckpt_path}")

    # Force the architecture to match the source checkpoint. state_dict loading
    # will fail otherwise; safer to take these from the saved config than to
    # rely on the user passing them on the CLI.
    saved_config_path = paths.experiment_dir(from_experiment) / from_version / "config.yml"
    if saved_config_path.exists():
        saved = migrate_config(OmegaConf.to_container(OmegaConf.load(saved_config_path), resolve=True))
        for k in ("hidden_sizes", "use_residual"):
            if k in saved.get("model", {}):
                if config["model"].get(k) != saved["model"][k]:
                    print(
                        f"  model.{k}: overriding {config['model'].get(k)} -> {saved['model'][k]} (from source checkpoint)"
                    )
                config["model"][k] = saved["model"][k]
    else:
        print(
            f"  WARNING: source config.yml not found at {saved_config_path}; architecture must match the checkpoint manually."
        )

    loggers = []
    if config["csv_logger"]:
        csv_logger = lgrs.CSVLogger(save_dir="./experiments", name=config["name"])
        loggers.append(csv_logger)
    if config["wandb_logger"]:
        wandb_logger = lgrs.WandbLogger(project="deep_lst", name=config["name"])
        loggers.append(wandb_logger)

    if config["csv_logger"]:
        run_dir = Path(csv_logger.log_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(OmegaConf.create(config), run_dir / "config.yml")
        metadata = {
            "name": name,
            "config": choices["model"],
            "smoke": smoke,
            "tag": tag,
            "from_run": from_run,
            "from_checkpoint": str(ckpt_path),
            "git_hash": _git_hash(),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "node": os.environ.get("SLURM_NODELIST"),
        }
        with open(run_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

    torch.set_float32_matmul_precision("medium")

    callbacks = []
    if not smoke and config["csv_logger"]:
        monitor = config["objective"]["checkpoint_monitor"]
        ckpt_dir = run_dir / "checkpoints"
        callbacks = [
            ModelCheckpoint(
                dirpath=ckpt_dir,
                filename="best",
                monitor=monitor,
                mode="min",
                save_top_k=1,
                save_last=True,
                verbose=True,
            ),
        ]
    if config["early_stopping"]:
        callbacks.append(
            EarlyStopping(
                monitor=config["objective"]["checkpoint_monitor"],
                mode="min",
                patience=7,
                min_delta=5e-4,
                verbose=True,
            )
        )

    views = split_views(config)
    train_view = views["train"]
    stats_tag = stats_spatial(train_view)
    for modality in config["modality_ids"]:
        transform = config["sources"][modality].get("transform")
        check_stats_transform(paths.stats_zarr_path(modality, stats_tag), transform)

    # No test split: its forcing overrides may not cover the test period (an IFS source has the
    # inits of its store only), and the scoring is done by inference and evaluation.
    data_module = LitDataModule(
        experiment_paths=paths, **config, train_dataset=train_view, val_dataset=views["val"], test_dataset=None
    )
    data_module.setup()

    # NOTE: the anomaly mode (predict_anomaly + ClimatologyLookup) was stripped — it did not
    # survive the packed-RolloutLoss migration (no loss consumed the climatology). Re-implement
    # inside losses/rollout.py if anomaly training returns.

    td_keys = get_keys_from_config(train_view)
    lookback = config["window"]["lookback"]

    inc_variances: dict[str, float] = {}
    for modality in config["modality_ids"]:
        inc_variances.update(load_inc_variances(paths.stats_zarr_path(modality, stats_tag)))

    model = build_model(config, train_view, lookback, paths)
    lit_module = LitModelModule(model, config, **td_keys, inc_variances=inc_variances)

    state = torch.load(ckpt_path, map_location="cpu")
    lit_module.load_state_dict(state["state_dict"], strict=True)
    print(f"Weights loaded. Starting finetuning as: {config['name']}")

    ngpu = torch.cuda.device_count()
    accelerator = "gpu" if ngpu > 0 else "cpu"
    devices = ngpu if ngpu > 0 else 1

    trainer = pl.Trainer(
        max_epochs=config["training"]["max_epochs"],
        logger=loggers,
        callbacks=callbacks if callbacks else None,
        accelerator=accelerator,
        devices=devices,
        num_nodes=1,
        strategy="ddp",
        overfit_batches=config["training"]["overfit_batches"],
        limit_train_batches=config["training"]["limit_train_batches"],
        limit_val_batches=config["training"]["limit_val_batches"],
        limit_test_batches=config["training"]["limit_test_batches"],
        precision="bf16-mixed",
        gradient_clip_val=1.0,
        gradient_clip_algorithm="norm",
        log_every_n_steps=5,
    )

    start = time.time()
    trainer.fit(lit_module, datamodule=data_module)
    print(f"Finetuning completed in {(time.time() - start) / 60:.1f} minutes.")


if __name__ == "__main__":
    main()
