import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from omegaconf import OmegaConf

CONF_DIR = Path(__file__).resolve().parents[2] / "conf"


def check_forecast(path: Path, *, allow_missing=False) -> bool:
    """Only reuse a completed store. A failed rechunk can leave even the directory missing."""
    if path.with_name(path.name + ".incomplete").exists():
        raise RuntimeError(f"{path} is being written or was interrupted. Check the writer before retrying.")
    if not path.exists():
        if allow_missing:
            return False
        raise FileNotFoundError(f"Missing forecast: {path}")
    if not (path / "_SUCCESS").is_file() or not (path / "zarr.json").is_file():
        raise RuntimeError(f"Cannot confirm completion of {path}. Check the original run before reusing it.")
    return True


@contextmanager
def writing_forecast(path: Path):
    """Keep the unfinished marker outside the store while rechunking replaces the directory."""
    check_forecast(path, allow_missing=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + ".incomplete")
    pending.touch(exist_ok=False)
    (path / "_SUCCESS").unlink(missing_ok=True)
    yield
    (path / "_SUCCESS").touch()
    pending.unlink()


@cache
def _default_paths() -> dict:
    return OmegaConf.to_container(OmegaConf.load(CONF_DIR / "paths.yaml"), resolve=True)


def eval_set_config(eval_name: str) -> dict | None:
    """The eval set conf/eval/<eval_name>.yaml as a dict; None when there is no such file."""
    path = CONF_DIR / "eval" / f"{eval_name}.yaml"
    if not path.exists():
        return None
    return OmegaConf.to_container(OmegaConf.load(path), resolve=True)


@cache
def default_sources() -> dict:
    """The sources config of the product stores (conf/sources/product.yaml), {modality: block}."""
    return OmegaConf.to_container(OmegaConf.load(CONF_DIR / "sources" / "product.yaml"), resolve=True)


@dataclass
class ExperimentPaths:
    """Centralised path resolution for experiment artifacts."""

    experiment_root: Path = field(default_factory=lambda: Path("./experiments"))
    config_root: Path = field(default_factory=lambda: Path("./configs"))
    assets_root: Path = field(default_factory=lambda: Path("./assets"))
    preload_cache_root: Path = field(default_factory=lambda: Path(_default_paths()["preload_cache_root"]))
    product_root: Path = field(default_factory=lambda: Path(_default_paths()["product_root"]))
    store_roots: dict[str, str | None] = field(
        default_factory=lambda: dict(_default_paths()["store_roots"]), kw_only=True
    )

    @classmethod
    def from_config(cls, config) -> "ExperimentPaths":
        settings = {**_default_paths(), **{key: value for key, value in (config or {}).items() if value is not None}}
        settings.pop("eozarr_root", None)  # root of the .eozarr stores, in configs saved before the product stores
        settings.pop("preload_cache_parent", None)  # old saved configs
        store_roots = dict(settings.pop("store_roots"))
        return cls(store_roots=store_roots, **{key: Path(value) for key, value in settings.items()})

    def experiment_dir(self, experiment: str) -> Path:
        return self.experiment_root / experiment

    def checkpoint_dir(self, experiment: str, version: str) -> Path:
        return self.experiment_root / experiment / version / "checkpoints"

    def latest_checkpoint(self, experiment: str, version: str) -> Path:
        """Return the most recent .ckpt file by alphabetical sort (last.ckpt wins)."""
        ckpt_dir = self.checkpoint_dir(experiment, version)
        ckpts = sorted(ckpt_dir.glob("*.ckpt"))
        if not ckpts:
            raise FileNotFoundError(f"No checkpoints found in {ckpt_dir}")
        return ckpts[-1]

    def best_checkpoint(self, experiment: str, version: str) -> Path:
        """Return best.ckpt if it exists, otherwise fall back to latest_checkpoint."""
        best = self.checkpoint_dir(experiment, version) / "best.ckpt"
        if best.exists():
            return best
        return self.latest_checkpoint(experiment, version)

    def config_path(self, experiment: str) -> Path:
        return self.config_root / experiment / "config.yml"

    def statistics_path(self, modality, name) -> Path:
        return self.assets_root / modality / "statistics" / f"statistics_{name}.npz"

    def product_store_path(self, store_name: str) -> Path:
        """Folder of a product store from its name.

        The store is looked up under product_root, or under its own entry in store_roots."""
        store_root = self.store_roots.get(store_name)
        root = self.product_root if store_root is None else Path(store_root)
        return root / f"{store_name}.zarr"

    def stats_zarr_path(self, modality: str, spatial: str) -> Path:
        """Statistics file of *modality* (layout: deep_lst/utils/statistics.py), computed on the
        *spatial* pixel selection (indices_<spatial>.npz)."""
        return self.assets_root / "statistics" / f"{modality}_stats_{spatial}.zarr"

    def preload_cache_path(self, fingerprint: str, spatial: str | None = None) -> Path:
        """On-disk cache of the preloaded shared columns, keyed by a data-config fingerprint.

        The optional spatial name is a human-readable prefix (e.g. eval_passage, mtg); the
        fingerprint alone still guarantees correctness, the prefix is only for legibility.
        """
        self.preload_cache_root.mkdir(parents=True, exist_ok=True)
        name = f"preload_{spatial}_{fingerprint}.pt" if spatial else f"preload_{fingerprint}.pt"
        return self.preload_cache_root / name

    def spatial_indices_path(self, name: str) -> Path:
        """Anchor-id index file for a spatial selection. The ids are anchor-grid cell
        ids (MTG for training, seviri pixels for eval regions); every modality maps
        them to its own full-store rows at preload, so there is one file per selection."""
        return self.assets_root / "spatial" / f"indices_{name}.npz"

    @staticmethod
    def baseline_spatial(eval_name: str) -> str:
        """Spatial-selection name (indices_<name>.npz) whose baselines, classes and init states
        an eval name refers to: the selection of the eval set (splits.test.spatial of
        conf/eval/<eval_name>.yaml), so that eval sets on one selection share its baselines.
        A trailing init-stride token (_s3, _s7) names a thinned rerun of the same set.
        An eval name without an eval file (results of other branches) keeps the rule by name:
        train_<sel> -> <sel>; bare region labels -> eval_<region>; eval_* passes through."""
        eval_name = re.sub(r"_s\d+$", "", eval_name)
        eval_set = eval_set_config(eval_name)
        if eval_set is not None:
            return eval_set["splits"]["test"]["spatial"]
        if eval_name.startswith("train_"):
            return eval_name.removeprefix("train_")
        return eval_name if eval_name.startswith("eval_") else f"eval_{eval_name}"

    def persistence_path(self, spatial: str) -> Path:
        return self.assets_root / "baselines" / "persistence" / f"{spatial}.nc"

    def modality_baseline_path(self, modality: str, spatial: str) -> Path:
        """Cross-modality reference baseline (e.g. era5_land skt) under its own modality folder."""
        return self.assets_root / "baselines" / modality / f"{spatial}.nc"

    def climatology_path(self, spatial: str, variant: str) -> Path:
        """variant : "hourly" | "smoothed_hourly" """
        return self.assets_root / "baselines" / f"climatology_{variant}" / f"{spatial}.nc"

    def temporal_indices_path(self, split: str) -> Path:
        """Resolve the pre-computed temporal block index file for *split*.

        Expected location: assets/splits/time_indices_{split}.npz
        Key inside the file: ``time_indices`` (int64 T1H positions).
        """
        return self.assets_root / "temporal" / f"time_indices_{split}.npz"

    # --- results paths ---
    # A run's results lie in its own folder, keyed by eval name:
    # experiments/<experiment>/<version>/results/<eval_name>/. A variant of the inference
    # (other inputs, another init fill; deep_lst/launch.py) has a folder of the same layout,
    # results/analyses/<variant>/<eval_name>/. results_root holds the output that belongs to
    # no single run (exploration, analyses across runs).

    results_root: Path = field(default_factory=lambda: Path("./results"))

    def results_dir(self, experiment: str, version: str, eval_name: str, variant: str | None = None) -> Path:
        """Results of a run on one eval set: forecast.zarr, verif, scores, tables, plots. With a
        variant, the folder of that variant of the inference on the eval set."""
        if variant is not None:
            return self.analysis_dir(experiment, version, variant, eval_name)
        return self.experiment_root / experiment / version / "results" / eval_name

    def forecast_path(self, experiment: str, version: str, eval_name: str, variant: str | None = None) -> Path:
        path = self.results_dir(experiment, version, eval_name, variant) / "forecast.zarr"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def results_plots_dir(self, experiment: str, version: str, eval_name: str) -> Path:
        d = self.results_dir(experiment, version, eval_name) / "plots"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def analysis_dir(self, experiment: str, version: str, analysis: str, eval_name: str) -> Path:
        """Folder of one analysis of a run on one eval set (deep_lst/analyses/<analysis>): its own
        forecast stores, products and figures. A variant of the inference lies in the same place
        under its own name (results_dir). Not created here."""
        return self.experiment_root / experiment / version / "results" / "analyses" / analysis / eval_name

    def verification_dir(
        self, experiment: str, version: str, eval_name: str, kind: str, variant: str | None = None
    ) -> Path:
        """Climpred-verification artifacts next to the forecast store.
        kind: verif (raw mse+counts from the slurm scripts) | scores (derived ncs) | tables."""
        d = self.results_dir(experiment, version, eval_name, variant) / kind
        d.mkdir(parents=True, exist_ok=True)
        return d

    def campaign_dir(self, campaign: str, eval_name: str) -> Path:
        """Folder of the stage compare of a campaign on one eval set: the comparison of its arms,
        and in arms/<arm>/verif the verification of every arm but the reference on the samples
        of the reference (deep_lst/evaluation/compare.py). Not created here."""
        return self.results_root / "campaigns" / campaign / eval_name

    def arm_dir(self, campaign: str, eval_name: str, arm: str) -> Path:
        """Folder of one arm of a campaign (arm_name) in its comparison. Not created here."""
        return self.campaign_dir(campaign, eval_name) / "arms" / arm


def arm_name(run: str, variant: str | None = None) -> str:
    """An arm of a campaign: the plain forecast of a run, <run>, or a variant, <run>/<variant>."""
    return run if variant is None else f"{run}/{variant}"


def split_arm(arm: str) -> tuple[str, str | None]:
    """(run, variant) of an arm name; variant None for the plain forecast."""
    run, _, variant = arm.partition("/")
    return run, variant or None


def stats_spatial(dataset_cfg: dict) -> str:
    """Spatial tag of the statistics a dataset normalizes with.

    This is the TRAINING pixel selection the stats zarrs were computed on. Eval regions
    override `spatial` per region but keep normalizing with the training statistics, so
    the tag lives in its own `stats_spatial` key (pinned to `${_spatial}` in train.yaml).
    Experiment configs saved before the key existed were all trained on mtg_new stats.
    """
    return dataset_cfg.get("stats_spatial", "mtg_new")


def check_stats_transform(stats_zarr: Path, transform: str | None) -> None:
    """Raise unless the statistics were computed under the transform the run applies.

    compute_statistics.py records the modality's value transform in the zarr attrs (absent =
    raw values). Statistics of raw values normalising transformed values, or the reverse, give
    inputs on the wrong scale without any error further down.
    """
    import zarr

    recorded = zarr.open_group(str(stats_zarr), mode="r").attrs.get("transform")
    if recorded != transform:
        raise ValueError(
            f"{stats_zarr}: statistics computed with transform={recorded!r}, the run applies "
            f"transform={transform!r} (sources.<modality>.transform). Recompute the statistics "
            "or fix the transform."
        )


def load_inc_variances(stats_zarr: Path) -> dict[str, float]:
    """Return {var: sigma_inc_norm^2} from a statistics zarr's `increments` group.

    The group stores the raw increment statistics (mean/std/min/max) for the prognostic
    variables, plus attrs `variables` (their names) and `channels` (their indices in the
    `data` leaf). The normalised increment variance is derived as
    (std_increment / std_var)^2 — the increment variance in z-score space, used to
    reweight per-variable loss contributions.

    Returns an empty dict if the zarr or the group is absent (modalities without
    prognostics fall through gracefully).
    """
    import zarr

    try:
        root = zarr.open_group(str(stats_zarr), mode="r")
        increments = root["increments"]
        data_std = root["data"]["std"][:]
    except (KeyError, FileNotFoundError):
        return {}
    increment_std = increments["std"][:]
    variables = increments.attrs["variables"]
    channels = increments.attrs["channels"]
    return {
        var: float((increment_std[i] / data_std[channel]) ** 2)
        for i, (var, channel) in enumerate(zip(variables, channels))
        if data_std[channel] > 0
    }


def load_computed_stats(stats_zarr: Path) -> dict[str, tuple[float, float]]:
    """Return {var: (mean, std)} from a statistics zarr's `computed` group.

    Statistics of the on-the-fly features (solar_zenith), written by
    compute_statistics.py over the statistics pixel/timestep selection.
    Returns an empty dict if the zarr or the group is absent.
    """
    import zarr

    try:
        group = zarr.open_group(str(stats_zarr), mode="r")["computed"]
    except (KeyError, FileNotFoundError):
        return {}
    means, stds = group["mean"][:], group["std"][:]
    variables = group.attrs["variables"]
    return {var: (float(means[i]), float(stds[i])) for i, var in enumerate(variables)}
