"""Tests for ExperimentPaths path resolution.

All path-structure tests use a custom root via tmp_path so they are
hermetic — nothing depends on the real on-disk layout.
"""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

from deep_lst.utils.io import ExperimentPaths

CONF_DIR = Path(__file__).resolve().parents[1] / "conf"


ENTRYPOINTS = [
    ("train", []),
    ("finetune", []),
    ("infer", []),
    ("statistics", []),
    ("analyse", ["analyses=sensitivity"]),
]


@pytest.mark.parametrize("entrypoint, required", ENTRYPOINTS)
def test_entrypoints_use_the_shared_paths_file(entrypoint, required):
    store_root = "+paths.store_roots.seviri_product_hourly_lst=local-seviri"
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base="1.3"):
        default = compose(config_name=entrypoint, overrides=required)
        cfg = compose(config_name=entrypoint, overrides=[*required, store_root])
    assert ExperimentPaths.from_config(default.paths) == ExperimentPaths()
    paths = ExperimentPaths.from_config(cfg.paths)
    assert paths.store_roots == {"seviri_product_hourly_lst": "local-seviri"}
    assert paths.product_root == ExperimentPaths().product_root


@pytest.mark.parametrize("entrypoint, required", ENTRYPOINTS)
def test_local_paths_profile_uses_a_separate_cache(entrypoint, required):
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base="1.3"):
        cfg = compose(
            config_name=entrypoint,
            overrides=[*required, "paths=local", "+paths.store_roots.seviri_product_hourly_lst=local-lst"],
        )
    paths = ExperimentPaths.from_config(cfg.paths)
    assert paths.product_root == Path("data")
    assert paths.preload_cache_root == Path("cache/local")
    assert paths.store_roots == {"seviri_product_hourly_lst": "local-lst"}


@pytest.fixture
def paths(tmp_path):
    return ExperimentPaths(
        experiment_root=tmp_path / "experiments",
        config_root=tmp_path / "configs",
        assets_root=tmp_path / "assets",
    )


def test_cache_root_uses_the_configured_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DEEP_LST_CACHE_ROOT", str(tmp_path / "old-env-cache"))
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base="1.3"):
        cfg = compose(config_name="train", overrides=["paths.preload_cache_root=chosen-cache"])
    assert ExperimentPaths().preload_cache_root == Path("cache")
    paths = ExperimentPaths.from_config(cfg.paths)
    assert paths.preload_cache_path("fingerprint").resolve() == tmp_path / "chosen-cache/preload_fingerprint.pt"
    assert not (tmp_path / "old-env-cache").exists()


def test_legacy_cache_parent_uses_the_yaml_default():
    paths = ExperimentPaths.from_config({"preload_cache_root": None, "preload_cache_parent": "/old/scratch"})
    assert paths.preload_cache_root == Path("cache")


@pytest.mark.parametrize("root_kind", ["default", "null", "string", "path", "relative"])
def test_store_root_overrides_the_product_root_for_one_store(tmp_path, monkeypatch, root_kind):
    monkeypatch.chdir(tmp_path)
    paths = ExperimentPaths(product_root=tmp_path / "shared")
    own_roots = {"null": None, "string": str(tmp_path / "other"), "path": tmp_path / "other", "relative": "other"}
    if root_kind != "default":
        paths.store_roots["tiny"] = own_roots[root_kind]
    uses_the_product_root = root_kind in ("default", "null")
    expected_root = tmp_path / "shared" if uses_the_product_root else Path(own_roots[root_kind])
    assert paths.product_store_path("tiny") == expected_root / "tiny.zarr"
    assert paths.product_store_path("another") == tmp_path / "shared" / "another.zarr"
    assert paths.product_root == tmp_path / "shared"


def test_product_store_path_is_a_zarr_folder_under_the_product_root(tmp_path):
    paths = ExperimentPaths(product_root=tmp_path / "products")
    assert paths.product_store_path("tiny_product") == tmp_path / "products" / "tiny_product.zarr"


def test_product_root_comes_from_the_paths_file_and_can_be_overridden():
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base="1.3"):
        default = compose(config_name="train")
        overridden = compose(config_name="train", overrides=["paths.product_root=local-products"])
    assert ExperimentPaths.from_config(default.paths).product_root == ExperimentPaths().product_root
    assert ExperimentPaths.from_config(overridden.paths).product_root == Path("local-products")
    old_run = ExperimentPaths.from_config({"eozarr_root": "old-data"})
    assert old_run.product_root == ExperimentPaths().product_root


# ── directory resolution ──────────────────────────────────────────────────────


def test_experiment_dir(paths, tmp_path):
    assert paths.experiment_dir("run_01") == tmp_path / "experiments" / "run_01"


def test_checkpoint_dir(paths, tmp_path):
    assert paths.checkpoint_dir("run_01", "v0") == (tmp_path / "experiments" / "run_01" / "v0" / "checkpoints")


def test_results_lie_in_the_run_folder(paths, tmp_path):
    run_results = tmp_path / "experiments" / "run_01" / "v0" / "results"
    assert paths.results_dir("run_01", "v0", "gobabeb") == run_results / "gobabeb"
    assert paths.forecast_path("run_01", "v0", "gobabeb") == run_results / "gobabeb" / "forecast.zarr"
    assert paths.verification_dir("run_01", "v0", "gobabeb", "verif") == run_results / "gobabeb" / "verif"


def test_variant_has_the_folder_of_an_analysis_laid_out_like_an_eval_folder(paths, tmp_path):
    variant_results = tmp_path / "experiments" / "run_01" / "v0" / "results" / "analyses" / "soil_persist" / "gobabeb"
    assert paths.results_dir("run_01", "v0", "gobabeb", "soil_persist") == variant_results
    assert paths.results_dir("run_01", "v0", "gobabeb", "soil_persist") == paths.analysis_dir(
        "run_01", "v0", "soil_persist", "gobabeb"
    )
    assert paths.forecast_path("run_01", "v0", "gobabeb", "soil_persist") == variant_results / "forecast.zarr"
    assert paths.verification_dir("run_01", "v0", "gobabeb", "verif", "soil_persist") == variant_results / "verif"


# ── file resolution ───────────────────────────────────────────────────────────


def test_config_path(paths, tmp_path):
    assert paths.config_path("mlp_diag") == (tmp_path / "configs" / "mlp_diag" / "config.yml")


def test_statistics_path(paths, tmp_path):
    assert paths.statistics_path("era5", "global") == (
        tmp_path / "assets" / "era5" / "statistics" / "statistics_global.npz"
    )


def test_spatial_indices_path(paths, tmp_path):
    assert paths.spatial_indices_path("mtg") == (tmp_path / "assets" / "spatial" / "indices_mtg.npz")


def test_temporal_indices_path(paths, tmp_path):
    assert paths.temporal_indices_path("train") == (tmp_path / "assets" / "temporal" / "time_indices_train.npz")


# ── latest_checkpoint ─────────────────────────────────────────────────────────


def test_latest_checkpoint_returns_last_alphabetically(paths):
    ckpt_dir = paths.checkpoint_dir("run_01", "v0")
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "epoch=00.ckpt").touch()
    (ckpt_dir / "epoch=01.ckpt").touch()
    (ckpt_dir / "epoch=02.ckpt").touch()

    assert paths.latest_checkpoint("run_01", "v0").name == "epoch=02.ckpt"


def test_latest_checkpoint_single_file(paths):
    ckpt_dir = paths.checkpoint_dir("run_01", "v0")
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "best.ckpt").touch()

    assert paths.latest_checkpoint("run_01", "v0").name == "best.ckpt"


def test_latest_checkpoint_empty_dir_raises(paths):
    ckpt_dir = paths.checkpoint_dir("run_01", "v0")
    ckpt_dir.mkdir(parents=True)

    with pytest.raises(FileNotFoundError):
        paths.latest_checkpoint("run_01", "v0")


def test_latest_checkpoint_missing_dir_raises(paths):
    with pytest.raises(FileNotFoundError):
        paths.latest_checkpoint("nonexistent", "v0")
