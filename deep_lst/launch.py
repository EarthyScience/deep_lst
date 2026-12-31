"""Submit the training, inference, evaluation and analyses of an experiment to SLURM.

An experiment is one file conf/experiments/<run>.yaml: a training run, named by its choices,
and a launch block that says what is done with it:

    launch:
      stages: [train, infer, evaluate]   # any subset, in this order; finetune in place of train
      evals: [<eval>, ...]               # eval sets (conf/eval/), for infer and evaluate
      seeds: [42, 7, 23]                 # optional: replicates <run>_s<seed>
      slurm: {train: <profile>, infer: <profile>}   # optional, conf/slurm/
      evaluate: {months: [1, 2, 3, 4]}   # optional: month windows on top of the eval set's
      analyses: [<analysis>, ...]        # analyses (conf/analyses/), for analyse
      variants:                          # optional: the same run with other inputs, see below
        <variant>: {overrides: [...], init_fill: gated}

    python -m deep_lst.launch <run> --dry-run
    python -m deep_lst.launch <run>
    python -m deep_lst.launch <run> --stages evaluate --overwrite

The stages:

    train     deep_lst/train.py +experiments=<run>
    finetune  deep_lst/finetune.py +experiments=<run>, for an experiment file that names the run
              it starts from (from_run: <run>/<version>, composed against conf/finetune.yaml)
    infer     deep_lst/infer.py, one job per eval set
    evaluate  per eval set: the verify passes (verif_init, verif_pixel, verif_anom,
              verif_diurnal), then deep_lst/evaluate.py
    analyse   per analysis: deep_lst/analyse.py, one job per step of the analysis
              (deep_lst/analyses/<analysis>), on the eval set the analysis names
    compare   per eval set: every arm but the reference verified again on the samples of the
              reference (verif_init, verif_anom, verif_diurnal with --campaign and --mask),
              then deep_lst/evaluation/compare.py; out: results/campaigns/<name>/<eval>/

chained with afterok: the inference waits for the training (or the fine-tuning), the verify passes for the
inference, evaluate for the verify passes; the steps of an analysis wait for the inference on
its eval set and for each other; the verify passes of an arm in compare wait for the
inference of the arm and for that of the reference, compare for them and for the verify passes
of the reference. A stage whose output exists is skipped: the run folder (train, finetune),
forecast.zarr (infer), tables/scores.csv (evaluate), the output of a step (analyse), the
verification of an arm (compare). The compare job itself runs at every launch with the stage
compare and rewrites the campaign's tables and figures.
--dry-run prints every sbatch line and the number of jobs, and submits nothing.

A variant is the inference of the same checkpoint with something changed: inputs overridden
relative to the init time (`overrides`, deep_lst/dataset/overrides.py), or another init fill
than the trained one (`init_fill`), or both. infer and evaluate run for the plain forecast and
for every variant, on every eval set. A variant has the folder of an analysis, laid out like
an eval folder, with the config of its inference next to the store:

    experiments/<run>/version_0/results/analyses/<variant>/<eval>/
        config.yml  forecast.zarr  verif/  scores/  tables/  plots/

    variants:
      soil_persist:
        overrides:
          - {modality: era5_land, variables: [stl1, stl2, swvl1, swvl2], mode: persist_init}
      gated:
        init_fill: gated

A campaign, conf/campaign/<name>.yaml, is for stages on runs that exist already, with or
without an experiment file, or on several runs at once. It has the keys of a launch block and
the runs:

    stages: [infer, evaluate, analyse]
    runs: [<run>, ...]                 # run names (folders under experiments/)
    evals: [<eval>, ...]
    analyses: [<analysis>, ...]
    compare:                           # optional, for the stage compare; every key optional
      reference: <run>[/<variant>]     # default: the plain forecast of the first run
      metrics: [rmse, bias, skill, acc, r2]
      windows: [all, day, night, kg_arid, kg_tropical, kg_temperate]
      days: [1, 3, 6]                  # forecast days of the table
      group_by: [init_hour, init_month, solar_hour]
      labels: {<arm>: <label>}         # only these arms, in this order, under these names

An arm of a campaign is the plain forecast of a run, <run>, or a variant, <run>/<variant>.

    python -m deep_lst.launch <name> --dry-run

Resources come from the profiles conf/slurm/<profile>.yaml (training: gpu_<model> unless
another is named; inference: gpu_infer; a step of an analysis: the profile its package names);
the windows and the memory of the verify passes from the verification block of
conf/eval/<eval>.yaml. Run from the repository root.

Jobs that read the same pixel selection share one preload cache. When that cache does not
exist yet, launch one run first and the others once its cache is written.
"""

import argparse
import copy
import importlib
import re
import shlex
import subprocess
from dataclasses import dataclass, field

import yaml
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from deep_lst.dataset.overrides import STATE_MODES, state_override_keys
from deep_lst.evaluation.masks import MASKS, WINDOW_SETS
from deep_lst.utils.config import RUN_NAME_GROUPS, experiment_name, migrate_config, validate_config
from deep_lst.utils.io import CONF_DIR, ExperimentPaths, arm_name, check_forecast, split_arm

REPO_ROOT = CONF_DIR.parent
JOB_SCRIPT = "scripts/job.sh"
LOG_DIR = "scripts/out"
VERSION = "version_0"  # a launched run is the first version of its folder
STAGES = ("train", "finetune", "infer", "evaluate", "analyse", "compare")
TRAINING_STAGES = ("train", "finetune")  # the stages that make a run folder
CAMPAIGN_KEYS = ("stages", "runs", "evals", "seeds", "slurm", "evaluate", "analyses", "variants", "compare")
COMPARE_KEYS = ("reference", "metrics", "windows", "days", "group_by", "labels")  # the compare block of a campaign
VARIANT_KEYS = ("overrides", "init_fill")  # what a variant may change in the inference
INIT_FILLS = ("none", "gated", "always")
INFER_PROFILE = "gpu_infer"
# job name prefix -> module of the climpred verify passes, which share windows and memory
VERIFY_PASSES = {"vinit": "verif_init", "vpix": "verif_pixel", "vanom": "verif_anom"}
# job name prefix -> verify pass of an arm on the samples of the reference (stage compare)
MASKED_PASSES = {"cinit": "verif_init", "canom": "verif_anom", "cdiur": "verif_diurnal"}
COMPARED_FILES = ("by_init.nc", "anom.nc", "diurnal.nc")  # what compare reads of every arm
COMPARE_PROFILE = "evaluate"


@dataclass
class Job:
    name: str  # SLURM job name, also the name of the log file in scripts/out
    stage: str
    profile: str  # conf/slurm/<profile>.yaml
    command: list
    after: list = field(default_factory=list)  # names of the jobs this one waits for
    memory: str | None = None  # replaces the memory of the profile


@dataclass
class Run:
    name: str  # folder under experiments/
    experiment: str | None = None  # its experiment file; None for a run without one
    overrides: list = field(default_factory=list)  # seed and tag of a replicate
    config: dict | None = None  # the composed training config, with an experiment file
    model: str | None = None  # the model option, with an experiment file


def load_yaml(path):
    with open(path) as handle:
        return yaml.safe_load(handle)


# --- campaign and experiment files ---


def read_launch(name):
    """What is launched under a name: an experiment with its launch block, or a campaign.

    An experiment launches its own run: its launch block is a campaign without `runs`.
    """
    campaign_path = CONF_DIR / "campaign" / f"{name}.yaml"
    is_campaign = campaign_path.exists()
    is_experiment = experiment_path(name).exists()
    if is_campaign and is_experiment:
        raise ValueError(f"{name} is an experiment and a campaign: rename the campaign")
    if is_campaign:
        campaign = load_yaml(campaign_path)
        check_campaign(campaign, campaign_path)
        return campaign
    if not is_experiment:
        raise FileNotFoundError(f"no experiment {experiment_path(name)} and no campaign {campaign_path}")

    launch_block = load_yaml(experiment_path(name)).get("launch")
    if launch_block is None:
        raise ValueError(f"{experiment_path(name)} has no launch block (stages, evals)")
    if "runs" in launch_block:
        raise ValueError(f"{experiment_path(name)}: the launch block names no runs, it launches its own")
    campaign = dict(launch_block)
    campaign["runs"] = [name]
    check_campaign(campaign, experiment_path(name))
    return campaign


def check_campaign(campaign, source="the campaign"):
    unknown = [key for key in campaign if key not in CAMPAIGN_KEYS]
    if unknown:
        raise ValueError(f"{source}: unknown keys {unknown}; known are {list(CAMPAIGN_KEYS)}")
    stages = campaign.get("stages", [])
    if not stages or [stage for stage in stages if stage not in STAGES]:
        raise ValueError(f"{source}: stages must be taken from {list(STAGES)}")
    if not campaign.get("runs"):
        raise ValueError(f"{source}: no runs")
    needs_evals = "infer" in stages or "evaluate" in stages or "compare" in stages
    if needs_evals and not campaign.get("evals"):
        raise ValueError(f"{source}: infer, evaluate and compare need evals")
    for eval_name in campaign.get("evals", []):
        if not (CONF_DIR / "eval" / f"{eval_name}.yaml").exists():
            raise ValueError(f"{source}: no eval set conf/eval/{eval_name}.yaml")
    if "analyse" in stages and not campaign.get("analyses"):
        raise ValueError(f"{source}: analyse needs analyses")
    for analysis in campaign.get("analyses", []):
        if not (CONF_DIR / "analyses" / f"{analysis}.yaml").exists():
            raise ValueError(f"{source}: no analysis conf/analyses/{analysis}.yaml")
    check_variants(campaign.get("variants") or {}, source)
    check_compare(campaign.get("compare") or {}, source)


def check_variants(variants, source="the campaign"):
    """The form of the variants block; what a run can serve is checked per run (check_variant)."""
    for name, settings in variants.items():
        where = f"{source}: variant {name}"
        if not re.fullmatch(r"[a-z0-9_]+", str(name)):
            raise ValueError(f"{where}: a variant is named in lower case letters, digits and underscores")
        if (CONF_DIR / "analyses" / f"{name}.yaml").exists():
            raise ValueError(f"{where}: this is the name of an analysis, whose folder the variant would share")
        if not isinstance(settings, dict) or not settings:
            raise ValueError(f"{where}: a variant names what it changes, one or more of {list(VARIANT_KEYS)}")
        unknown = [key for key in settings if key not in VARIANT_KEYS]
        if unknown:
            raise ValueError(f"{where}: unknown keys {unknown}; known are {list(VARIANT_KEYS)}")
        if "init_fill" in settings and settings["init_fill"] not in INIT_FILLS:
            raise ValueError(f"{where}: init_fill must be one of {list(INIT_FILLS)}")
        overrides = settings.get("overrides", [])
        if not isinstance(overrides, list) or [entry for entry in overrides if not isinstance(entry, dict)]:
            raise ValueError(f"{where}: overrides is a list of mappings (deep_lst/dataset/overrides.py)")


def check_compare(block, source="the campaign"):
    """The form of the compare block; its arms are checked against the runs when it is planned."""
    if not block:
        return
    from deep_lst.evaluation.compare import GROUPINGS, METRICS  # matplotlib: only for a compare block

    unknown = [key for key in block if key not in COMPARE_KEYS]
    if unknown:
        raise ValueError(f"{source}: unknown keys {unknown} of compare; known are {list(COMPARE_KEYS)}")
    choices = {"metrics": METRICS, "group_by": GROUPINGS, "windows": list(MASKS)}
    for key, known in choices.items():
        wrong = [value for value in block.get(key, []) if value not in known]
        if wrong:
            raise ValueError(f"{source}: compare.{key} {wrong} unknown; known are {list(known)}")
    if not isinstance(block.get("labels", {}), dict):
        raise ValueError(f"{source}: compare.labels must map an arm to its label")


def experiment_path(name):
    return CONF_DIR / "experiments" / f"{name}.yaml"


def check_experiment_file(name):
    """An experiment file names every group of the run name and the version itself, so that
    no part of the name is taken from the defaults of conf/train.yaml."""
    path = experiment_path(name)
    experiment = load_yaml(path)
    named_groups = []
    for entry in experiment.get("defaults", []):
        for key in entry:
            named_groups.append(key.removeprefix("override /"))
    missing = [group for group in RUN_NAME_GROUPS if group not in named_groups]
    if "_version" not in experiment:
        missing.append("_version")
    if missing:
        raise ValueError(f"{path} does not name {missing}")


def is_finetune(name):
    """Whether an experiment file is a fine-tuning: it names the run it starts from."""
    return "from_run" in load_yaml(experiment_path(name))


def compose_experiment(name, overrides=()):
    """An experiment as the training composes it: the config, the run name, the model option.
    A fine-tuning is composed as deep_lst/finetune.py composes it, against conf/finetune.yaml."""
    config_name = "finetune" if is_finetune(name) else "train"
    overrides = [f"+experiments={name}", *overrides]
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base="1.3"):
        composed = compose(config_name=config_name, overrides=overrides)
        with_hydra = compose(config_name=config_name, overrides=overrides, return_hydra_config=True)
    choices = with_hydra.hydra.runtime.choices
    config = OmegaConf.to_container(composed, resolve=True)
    validate_config(config)
    run_name = experiment_name(config, choices)
    if config["tag"]:
        run_name = f"{run_name}_{config['tag']}"
    if config_name == "finetune" and run_name == config["from_run"].split("/")[0]:
        raise ValueError(f"{experiment_path(name)} composes the run {run_name}, its own from_run: give it another tag")
    return config, run_name, choices["model"]


def seed_overrides(config, seed):
    """Overrides of a seed replicate: the seed, and a tag that carries it into the run name."""
    if seed == config["seed"]:
        return []
    tag = f"s{seed}"
    if config["tag"]:
        tag = f"{config['tag']}_s{seed}"
    return [f"seed={seed}", f"tag={tag}"]


def campaign_runs(campaign):
    """The runs of a campaign, seed replicates included."""
    seeds = campaign.get("seeds")
    runs = []
    for name in campaign["runs"]:
        if not experiment_path(name).exists():
            if seeds:
                raise ValueError(f"{name} has no experiment file: list its seed replicates by name")
            runs.append(Run(name))
            continue

        check_experiment_file(name)
        config, run_name, model = compose_experiment(name)
        if run_name != name:
            raise ValueError(
                f"conf/experiments/{name}.yaml composes the run {run_name}: rename the file to "
                f"{run_name}.yaml, or change its choices or its tag"
            )
        run_seeds = seeds
        if run_seeds is None:
            run_seeds = [config["seed"]]
        for seed in run_seeds:
            overrides = seed_overrides(config, seed)
            replicate = name
            if overrides:
                replicate = compose_experiment(name, overrides)[1]
            runs.append(Run(replicate, name, overrides, config, model))
    return runs


def run_config(run, paths):
    """The training config of a run: from its experiment file, else its saved config."""
    if run.config is not None:
        return run.config
    saved = load_yaml(paths.experiment_dir(run.name) / VERSION / "config.yml")
    return migrate_config(saved)


def check_variant(name, settings, config):
    """Fail on a variant the run cannot serve: its overrides and its init fill against the
    inputs and the objective of the run."""
    trained_fill = config["objective"]["init_fill"]
    init_fill = settings.get("init_fill", trained_fill)
    if init_fill == "always" and trained_fill == "none":
        raise ValueError(
            f"variant {name}: init_fill=always needs a run trained with objective.init_fill gated or always"
        )
    # Provisional (S5, open with Marieke): a state mode sets the start state itself, so it is not
    # combined with an init fill; lift this check here and in deep_lst/inference/run.py together.
    if init_fill != "none" and state_override_keys(settings.get("overrides")):
        raise ValueError(f"variant {name}: a state mode ({list(STATE_MODES)}) needs init_fill none, got {init_fill}")
    as_inferred = copy.deepcopy(config)
    as_inferred["overrides"] = settings.get("overrides", [])
    as_inferred["objective"]["init_fill"] = init_fill
    try:
        validate_config(as_inferred)
    except ValueError as error:
        raise ValueError(f"variant {name}: {error}") from error


def changes_the_forecast(settings, config):
    """Whether a variant differs from the plain forecast of a run: it does not when all it
    names is the init fill the run is trained with."""
    if settings.get("overrides"):
        return True
    trained_fill = config["objective"]["init_fill"]
    return settings.get("init_fill", trained_fill) != trained_fill


def hydra_value(value):
    """A value of a yaml file in the grammar of a Hydra override: {key:value}, [a,b], scalars."""
    if isinstance(value, dict):
        items = []
        for key, item in value.items():
            items.append(f"{hydra_value(key)}:{hydra_value(item)}")
        return "{" + ",".join(items) + "}"
    if isinstance(value, list):
        items = []
        for item in value:
            items.append(hydra_value(item))
        return "[" + ",".join(items) + "]"
    if value is None:
        return "null"
    if isinstance(value, bool):
        return str(value).lower()
    text = str(value)
    if not re.fullmatch(r"[A-Za-z0-9_.+-]+", text):
        raise ValueError(f"{text!r} cannot be passed to the inference on a command line")
    return text


def variant_arguments(name, settings):
    """What deep_lst/infer.py gets for a variant: its name and what it changes."""
    arguments = [f"variant={name}"]
    if settings.get("overrides"):
        arguments.append(f"overrides={hydra_value(settings['overrides'])}")
    if "init_fill" in settings:
        arguments.append(f"init_fill={settings['init_fill']}")
    return arguments


def read_verification(eval_name):
    """Verification block of an eval set, its window sets expanded to window names."""
    path = CONF_DIR / "eval" / f"{eval_name}.yaml"
    eval_config = load_yaml(path)
    if "verification" not in eval_config:
        raise ValueError(f"{path} has no verification block (windows, memory)")
    block = eval_config["verification"]
    windows = []
    for entry in block["windows"]:
        if entry in WINDOW_SETS:
            windows.extend(WINDOW_SETS[entry])
        elif entry in MASKS:
            windows.append(entry)
        else:
            raise ValueError(f"{path}: {entry!r} is neither a window set nor a window")
    return {
        "windows": windows,
        "memory": block["memory"],
        "monthly_maps": block.get("monthly_maps", False),
    }


# --- the jobs of a campaign ---


def evaluation_jobs(run_name, eval_name, infer_job, variant, months):
    """The verify passes of one run on one eval set, and the evaluate job that waits for them.

    variant: set for a variant of the inference; the passes and evaluate then read its store
    and write next to it.
    """
    verification = read_verification(eval_name)
    after = []
    if infer_job is not None:
        after = [infer_job.name]
    target = ["--experiment", run_name, "--eval_name", eval_name]
    label = f"{run_name}_{eval_name}"
    if variant is not None:
        target += ["--variant", variant]
        label = f"{label}_{variant}"
    month_args = []
    if months:
        month_args = ["--months", *[str(month) for month in months]]

    jobs = []
    for prefix, module in VERIFY_PASSES.items():
        command = ["python3", "-m", f"deep_lst.evaluation.{module}", *target]
        command += ["--windows", *verification["windows"], *month_args]
        jobs.append(Job(f"{prefix}_{label}", "evaluate", "verif", command, after, verification["memory"]))
    command = ["python3", "-m", "deep_lst.evaluation.verif_diurnal", *target]
    jobs.append(Job(f"vdiur_{label}", "evaluate", "verif_diurnal", command, after))
    if verification["monthly_maps"]:
        command = ["python3", "-m", "deep_lst.evaluation.verif_pixel", *target]
        command += ["--windows", "all", "--monthly"]
        jobs.append(Job(f"vpixm_{label}", "evaluate", "verif", command, after, verification["memory"]))

    verify_names = [job.name for job in jobs]
    command = ["python3", "-m", "deep_lst.evaluate", *target, *month_args]
    jobs.append(Job(f"eval_{label}", "evaluate", "evaluate", command, verify_names))
    return jobs


def plan_eval(run, eval_name, campaign, stages, overwrite, paths, train_job):
    """Inference and evaluation jobs of one run on one eval set, and what is skipped: for the
    plain forecast and for every variant of the campaign."""
    has_run = train_job is not None or paths.experiment_dir(run.name).exists()
    if not has_run:
        return [], [f"{run.name} on {eval_name}: no trained run"]

    jobs = []
    skipped = []
    for variant in [None, *(campaign.get("variants") or {})]:
        forecast_jobs, forecast_skipped = plan_forecast(
            run, eval_name, variant, campaign, stages, overwrite, paths, train_job
        )
        jobs.extend(forecast_jobs)
        skipped.extend(forecast_skipped)
    return jobs, skipped


def plan_forecast(run, eval_name, variant, campaign, stages, overwrite, paths, train_job):
    """Inference and evaluation jobs of one forecast of a run on an eval set: the plain one
    (variant None) or a variant, which has its own folder."""
    jobs = []
    skipped = []
    what = f"{run.name} on {eval_name}"
    label = f"{run.name}_{eval_name}"
    variant_settings = []
    if variant is not None:
        settings = campaign["variants"][variant]
        config = run_config(run, paths)
        check_variant(variant, settings, config)
        what = f"{what}, variant {variant}"
        label = f"{label}_{variant}"
        if not changes_the_forecast(settings, config):
            skipped.append(f"{what}: the same as the plain forecast")
            return jobs, skipped
        variant_settings = variant_arguments(variant, settings)
    results_dir = paths.results_dir(run.name, VERSION, eval_name, variant)
    has_forecast = check_forecast(results_dir / "forecast.zarr", allow_missing=True)

    infer_job = None
    if "infer" in stages:
        if has_forecast and not overwrite:
            skipped.append(f"infer {what}: forecast.zarr exists")
        else:
            command = ["srun", "python3", "deep_lst/infer.py", f"eval={eval_name}", f"experiment={run.name}"]
            command += variant_settings
            after = []
            if train_job is not None:
                after = [train_job.name]
            profile = campaign.get("slurm", {}).get("infer", INFER_PROFILE)
            infer_job = Job(f"infer_{label}", "infer", profile, command, after)
            jobs.append(infer_job)

    if "evaluate" in stages:
        done_marker = results_dir / "tables" / "scores.csv"
        if infer_job is None and not has_forecast:
            skipped.append(f"evaluate {what}: no forecast.zarr")
        elif done_marker.exists() and not overwrite:
            skipped.append(f"evaluate {what}: {done_marker.parent.name}/{done_marker.name} exists")
        else:
            months = campaign.get("evaluate", {}).get("months")
            jobs.extend(evaluation_jobs(run.name, eval_name, infer_job, variant, months))
    return jobs, skipped


def compose_analysis(name, run_name):
    """The config of an analysis as deep_lst/analyse.py composes it for a run."""
    overrides = [f"analyses={name}", f"experiment={run_name}", "step=none"]
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base="1.3"):
        composed = compose(config_name="analyse", overrides=overrides)
    return OmegaConf.to_container(composed, resolve=True)


def plan_analysis(run, name, overwrite, paths, planned):
    """The jobs of one analysis of one run, a job per step, and what is skipped.

    planned: names of the jobs this launch submits before. The first step waits for the
    inference on the eval set of the analysis when that is among them, every other step for
    the step before it. The steps, their profiles and their outputs come from the package
    of the analysis (deep_lst/analyses/<name>).
    """
    package = importlib.import_module(f"deep_lst.analyses.{name}")
    config = compose_analysis(name, run.name)
    eval_name = config["eval_name"]
    what = f"analyse {name} of {run.name} on {eval_name}"

    has_run = trained_in_launch(run.name, planned) or paths.experiment_dir(run.name).exists()
    if not has_run:
        return [], [f"{what}: no trained run"]
    infer_name = f"infer_{run.name}_{eval_name}"
    has_forecast = (paths.results_dir(run.name, VERSION, eval_name) / "forecast.zarr").exists()
    if infer_name not in planned and not has_forecast:
        return [], [f"{what}: no forecast.zarr"]

    folder = paths.analysis_dir(run.name, VERSION, name, eval_name)
    outputs = package.step_outputs(folder, config[name], eval_name)
    jobs = []
    skipped = []
    after = []
    if infer_name in planned:
        after = [infer_name]
    for step, profile in package.STEPS.items():
        step_done = all(path.exists() for path in outputs[step])
        if step_done and not overwrite:
            skipped.append(f"{what}, step {step}: {outputs[step][-1].name} exists")
            continue
        command = ["srun", "python3", "deep_lst/analyse.py"]
        command += [f"analyses={name}", f"experiment={run.name}", f"step={step}"]
        job = Job(f"{name}_{step}_{run.name}_{eval_name}", "analyse", profile, command, after)
        jobs.append(job)
        after = [job.name]
    return jobs, skipped


def trained_in_launch(run_name, planned):
    """Whether this launch trains or fine-tunes a run; planned: names of the jobs planned so far."""
    return f"train_{run_name}" in planned or f"finetune_{run_name}" in planned


def forecast_label(run_name, eval_name, variant=None):
    """The part of a job name that names one forecast: <run>_<eval>[_<variant>]."""
    label = f"{run_name}_{eval_name}"
    if variant is not None:
        label = f"{label}_{variant}"
    return label


def campaign_arms(campaign, runs, paths, planned):
    """The arms of a campaign, arm_name: the plain forecast of every run that exists or is trained
    in this launch, and each variant of it that changes the forecast."""
    arms = []
    for run in runs:
        if not trained_in_launch(run.name, planned) and not paths.experiment_dir(run.name).exists():
            continue
        arms.append(arm_name(run.name))
        for variant, settings in (campaign.get("variants") or {}).items():
            config = run_config(run, paths)
            check_variant(variant, settings, config)
            if changes_the_forecast(settings, config):
                arms.append(arm_name(run.name, variant))
    return arms


def plan_compare(name, campaign, eval_name, runs, planned, overwrite, paths):
    """The jobs of the stage compare on one eval set, and what is skipped.

    Every arm but the reference is verified once more, on the samples where the reference has a
    forecast (MASKED_PASSES with --campaign and --mask), into the campaign's folder; each of
    these passes waits for the inference of its arm and for that of the reference when this
    launch submits them. The compare job waits for those passes and for the reference's own
    verify passes (stage evaluate) when this launch submits them; otherwise the reference's
    verification has to exist.

    With labels, only the labelled arms are compared, in the order of the labels (the reference
    first); the reference must be one of them.
    """
    block = campaign.get("compare") or {}
    what = f"compare {name} on {eval_name}"
    planned_names = [job.name for job in planned]
    arms = campaign_arms(campaign, runs, paths, planned_names)
    reference = block.get("reference", arms[0] if arms else None)
    if reference is not None and reference not in arms:
        raise ValueError(f"{what}: the reference {reference} is no arm of the campaign; the arms are {arms}")
    labels = block.get("labels", {})
    unknown_labels = [arm for arm in labels if arm not in arms]
    if unknown_labels:
        raise ValueError(f"{what}: compare.labels names {unknown_labels}, no arms of the campaign; the arms are {arms}")
    skipped = []
    if labels:
        if reference not in labels:
            raise ValueError(f"{what}: compare.labels selects the arms and must label the reference {reference}")
        for arm in arms:
            if arm not in labels:
                skipped.append(f"{what}: {arm} has no label, left out")
        arms = list(labels)
    if len(arms) < 2:
        return [], skipped + [f"{what}: fewer than two arms ({arms})"]

    reference_run, reference_variant = split_arm(reference)
    reference_label = forecast_label(reference_run, eval_name, reference_variant)
    reference_infer = f"infer_{reference_label}"
    reference_verify = []
    for prefix in ("vinit", "vanom", "vdiur"):
        if f"{prefix}_{reference_label}" in planned_names:
            reference_verify.append(f"{prefix}_{reference_label}")
    reference_verif = paths.results_dir(reference_run, VERSION, eval_name, reference_variant) / "verif"
    reference_verified = all((reference_verif / file).exists() for file in COMPARED_FILES)
    if not reference_verify and not reference_verified:
        return [], [f"{what}: the reference {reference} has no {list(COMPARED_FILES)} (stage evaluate)"]

    verification = read_verification(eval_name)
    month_args = []
    months = campaign.get("evaluate", {}).get("months")
    if months:
        month_args = ["--months", *[str(month) for month in months]]
    jobs = []
    compared = [reference]
    for arm in arms:
        if arm == reference:
            continue
        run_name, variant = split_arm(arm)
        label = forecast_label(run_name, eval_name, variant)
        arm_infer = f"infer_{label}"
        store = paths.results_dir(run_name, VERSION, eval_name, variant) / "forecast.zarr"
        if arm_infer not in planned_names and not store.exists():
            skipped.append(f"{what}: {arm} has no forecast.zarr, left out")
            continue
        compared.append(arm)
        verif_dir = paths.arm_dir(name, eval_name, arm) / "verif"
        if all((verif_dir / file).exists() for file in COMPARED_FILES) and not overwrite:
            skipped.append(f"{what}: {arm} is verified on the reference's samples")
            continue
        after = []
        for inference in (arm_infer, reference_infer):  # both forecasts must exist: the arm and its mask
            if inference in planned_names:
                after.append(inference)
        target = ["--experiment", run_name, "--eval_name", eval_name]
        if variant is not None:
            target += ["--variant", variant]
        target += ["--campaign", name, "--mask", reference]
        for prefix, module in MASKED_PASSES.items():
            command = ["python3", "-m", f"deep_lst.evaluation.{module}", *target]
            if module == "verif_diurnal":
                jobs.append(Job(f"{prefix}_{name}_{label}", "compare", "verif_diurnal", command, after))
                continue
            command += ["--windows", *verification["windows"], *month_args]
            jobs.append(Job(f"{prefix}_{name}_{label}", "compare", "verif", command, after, verification["memory"]))

    # compare itself always runs: it takes minutes, and its tables and figures follow the
    # campaign file and the code of the day
    command = ["python3", "-m", "deep_lst.evaluation.compare", "--campaign", name, "--eval_name", eval_name]
    command += ["--arms", *compared]
    for key in ("metrics", "windows", "group_by", "days"):
        if key in block:
            command += [f"--{key}", *[str(value) for value in block[key]]]
    if labels:
        command += ["--labels", *[f"{arm}={label}" for arm, label in labels.items()]]
    after = reference_verify + [job.name for job in jobs]
    jobs.append(Job(f"compare_{name}_{eval_name}", "compare", COMPARE_PROFILE, command, after))
    return jobs, skipped


def plan_training(run, stages, campaign, paths):
    """The job of the stage train or finetune of one run, or what is skipped.

    A run whose experiment file names from_run is fine-tuned, every other one trained; the
    launch must have the stage that fits the run. A fine-tuning starts from a run folder that
    must exist.
    """
    wanted = [stage for stage in TRAINING_STAGES if stage in stages]
    if not wanted:
        return None, []
    if run.experiment is None:
        raise ValueError(f"{run.name} cannot be trained: no experiment file {experiment_path(run.name)}")
    from_run = run.config.get("from_run")
    stage = "train" if from_run is None else "finetune"
    if stage not in wanted:
        raise ValueError(f"{run.name} needs the stage {stage}, this launch has {wanted}")
    if paths.experiment_dir(run.name).exists():
        return None, [f"{stage} {run.name}: the run folder exists"]
    if from_run is not None:
        source_experiment, source_version = from_run.split("/")
        if not (paths.experiment_dir(source_experiment) / source_version).exists():
            raise ValueError(f"{run.name} starts from {from_run}, which does not exist")

    script = {"train": "deep_lst/train.py", "finetune": "deep_lst/finetune.py"}[stage]
    command = ["srun", "python3", script, f"+experiments={run.experiment}"]
    command += run.overrides
    profile = campaign.get("slurm", {}).get(stage, f"gpu_{run.model}")
    return Job(f"{stage}_{run.name}", stage, profile, command), []


def plan_campaign(campaign, stages, overwrite, paths, name=None):
    """All jobs of a campaign, in the order of their submission, and what is skipped. `name`
    names the campaign's folder of the stage compare."""
    check_campaign(campaign)
    if "compare" in stages and name is None:
        raise ValueError("the stage compare needs the name of the campaign")
    jobs = []
    skipped = []
    runs = campaign_runs(campaign)
    for run in runs:
        train_job, train_skipped = plan_training(run, stages, campaign, paths)
        if train_job is not None:
            jobs.append(train_job)
        skipped.extend(train_skipped)

        if "infer" in stages or "evaluate" in stages:
            for eval_name in campaign["evals"]:
                eval_jobs, eval_skipped = plan_eval(run, eval_name, campaign, stages, overwrite, paths, train_job)
                jobs.extend(eval_jobs)
                skipped.extend(eval_skipped)

        if "analyse" in stages:
            for analysis in campaign["analyses"]:
                planned = [job.name for job in jobs]
                analysis_jobs, analysis_skipped = plan_analysis(run, analysis, overwrite, paths, planned)
                jobs.extend(analysis_jobs)
                skipped.extend(analysis_skipped)

    if "compare" in stages:
        for eval_name in campaign["evals"]:
            compare_jobs, compare_skipped = plan_compare(name, campaign, eval_name, runs, jobs, overwrite, paths)
            jobs.extend(compare_jobs)
            skipped.extend(compare_skipped)
    return jobs, skipped


# --- submission ---


def sbatch_command(job, job_ids):
    """The sbatch line of a job; job_ids maps the names of submitted jobs to their ids."""
    profile = load_yaml(CONF_DIR / "slurm" / f"{job.profile}.yaml")
    options = dict(profile["sbatch"])
    if job.memory:
        options["mem"] = job.memory

    command = ["sbatch", "--parsable", f"--job-name={job.name}"]
    command += [f"--output={LOG_DIR}/{job.name}.%j", f"--chdir={REPO_ROOT}"]
    for option, value in options.items():
        command.append(f"--{option}={value}")
    if job.after:
        ids = ":".join(job_ids[name] for name in job.after)
        command += [f"--dependency=afterok:{ids}", "--kill-on-invalid-dep=yes"]
    environment = profile.get("env", {})
    if environment:
        exports = ",".join(f"{key}={value}" for key, value in environment.items())
        command.append(f"--export=ALL,{exports}")
    command += [JOB_SCRIPT, *job.command]
    return command


def submit(jobs, dry_run):
    job_ids = {}
    if not dry_run:
        (REPO_ROOT / LOG_DIR).mkdir(exist_ok=True)
    for job in jobs:
        command = sbatch_command(job, job_ids)
        if dry_run:
            job_ids[job.name] = f"<{job.name}>"
            print(shlex.join(command))
            continue
        done = subprocess.run(command, cwd=REPO_ROOT, check=True, capture_output=True, text=True)
        job_ids[job.name] = done.stdout.strip().split(";")[0]
        print(f"job {job_ids[job.name]}: {job.name}")


def main():
    parser = argparse.ArgumentParser(description="Submit the stages of an experiment or a campaign to SLURM.")
    parser.add_argument("name", help="An experiment (conf/experiments/) or a campaign (conf/campaign/).")
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=STAGES,
        default=None,
        help="Restrict this launch to some of the campaign's stages.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Submit inference, evaluation and analyses also where their output exists. "
        "Training and fine-tuning are never repeated.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print the sbatch lines, submit nothing.")
    args = parser.parse_args()

    campaign = read_launch(args.name)
    stages = campaign["stages"]
    if args.stages is not None:
        outside = [stage for stage in args.stages if stage not in stages]
        if outside:
            parser.error(f"{args.name} has no stages {outside}")
        stages = args.stages

    jobs, skipped = plan_campaign(campaign, stages, args.overwrite, ExperimentPaths(), args.name)
    for line in skipped:
        print(f"skip {line}")
    submit(jobs, args.dry_run)
    counts = []
    for stage in STAGES:
        count = len([job for job in jobs if job.stage == stage])
        counts.append(f"{count} {stage}")
    verb = "would submit" if args.dry_run else "submitted"
    print(f"{verb} {len(jobs)} jobs: {', '.join(counts)}")


if __name__ == "__main__":
    main()
