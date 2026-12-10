"""Run model inference for a trained experiment.

Builds the test dataset, creates the forecast.zarr sized to the dataset's actual
time axis, fills it with predictions in one process, and rechunks at the end.

Usage
-----
uv run deep_lst/infer.py \\
    experiment=mlp_rollout_L_KG_mse_h3_v1 version=version_0 eval=gobabeb \\
    inference_horizon=200
"""

import hydra
from omegaconf import DictConfig

from deep_lst.inference.run import run_inference


@hydra.main(config_path="../conf", config_name="infer", version_base="1.3")
def main(cfg: DictConfig) -> None:
    run_inference(cfg)


if __name__ == "__main__":
    main()
