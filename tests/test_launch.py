"""The SLURM launcher (deep_lst/launch.py) and the files it reads.

Covered:
  - every conf/experiments/<name>.yaml composes, is named after the run it composes, and
    launches that run on eval sets the launcher can use
  - every conf/campaign/<name>.yaml is well formed and names runs and eval sets the launcher
    can use
  - the jobs of a campaign on a new run, and their dependencies
  - a fine-tuning: composed against conf/finetune.yaml, its job behind no other, the inference
    behind it; its source must exist, the stage must fit the run, its name must differ
  - inference and evaluation of an existing run without an experiment file
  - stages whose output exists are skipped
  - seed replicates and month windows
  - variants: their own inference and evaluation jobs and folder, what reaches infer.py, a
    variant that changes nothing, variants a run cannot serve, the form of the block
  - every conf/analyses/<name>.yaml has a package the launcher can use, and the jobs of the
    stage analyse: one per step, behind the inference on the eval set of the analysis
"""

import importlib
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from deep_lst import launch
from deep_lst.evaluation.masks import MASKS
from deep_lst.utils.io import CONF_DIR, ExperimentPaths

FIXTURE_DIR = Path(__file__).parent / "fixtures"
EXPERIMENTS = sorted(path.stem for path in (CONF_DIR / "experiments").glob("*.yaml"))
CAMPAIGNS = sorted(path.stem for path in (CONF_DIR / "campaign").glob("*.yaml"))
ANALYSES = sorted(path.stem for path in (CONF_DIR / "analyses").glob("*.yaml"))
EXAMPLE = "v18_mlp_rollout_smoothl1_h24_full"
HOLDOUT = "eval_mtg_new_val"
ALL_STAGES = ("train", "infer", "evaluate")


@pytest.fixture
def paths(tmp_path):
    return ExperimentPaths(experiment_root=tmp_path / "experiments")


def configured_memory(eval_name):
    """The memory of one verify pass, read from the eval file and not through the launcher."""
    eval_config = OmegaConf.load(CONF_DIR / "eval" / f"{eval_name}.yaml")
    return eval_config.verification.memory


def new_run_campaign():
    return {"stages": list(ALL_STAGES), "runs": [EXAMPLE], "evals": [HOLDOUT, "train_mtg_new"]}


def finished_forecast(results_dir):
    store = results_dir / "forecast.zarr"
    store.mkdir(parents=True)
    (store / "zarr.json").touch()
    (store / "_SUCCESS").touch()


def existing_run(paths, name, fixture="config_v1_default.yml"):
    """A trained run without an experiment file: its folder with a saved config."""
    version_dir = paths.experiment_dir(name) / launch.VERSION
    version_dir.mkdir(parents=True)
    saved_config = (FIXTURE_DIR / fixture).read_text()
    (version_dir / "config.yml").write_text(saved_config)
    finished_forecast(paths.results_dir(name, launch.VERSION, HOLDOUT))


# ── the tracked files ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_experiment_file_is_named_after_its_run(name):
    launch.check_experiment_file(name)
    run_name = launch.compose_experiment(name)[1]
    assert run_name == name

    campaign = launch.read_launch(name)
    assert campaign["runs"] == [name]
    for eval_name in campaign.get("evals", []):
        verification = launch.read_verification(eval_name)
        assert set(verification["windows"]) <= set(MASKS)


@pytest.mark.parametrize("name", CAMPAIGNS)
def test_campaign_file_names_what_the_launcher_can_use(name):
    campaign = launch.read_launch(name)

    if "train" in campaign["stages"]:
        for run_name in campaign["runs"]:
            assert launch.experiment_path(run_name).exists(), run_name
    for eval_name in campaign.get("evals", []):
        verification = launch.read_verification(eval_name)
        assert set(verification["windows"]) <= set(MASKS)
    for profile in campaign.get("slurm", {}).values():
        assert (CONF_DIR / "slurm" / f"{profile}.yaml").exists()
    for analysis in campaign.get("analyses", []):
        assert analysis in ANALYSES
    # a variant is checked against every run of the campaign that has an experiment file
    for run_name in campaign["runs"]:
        if not launch.experiment_path(run_name).exists():
            continue
        config = launch.compose_experiment(run_name)[0]
        for variant, settings in campaign.get("variants", {}).items():
            launch.check_variant(variant, settings, config)


@pytest.mark.parametrize("name", ANALYSES)
def test_analysis_file_has_a_package_the_launcher_can_use(name, paths):
    package = importlib.import_module(f"deep_lst.analyses.{name}")
    run_module = importlib.import_module(f"deep_lst.analyses.{name}.run")
    config = launch.compose_analysis(name, "some_run")

    assert (CONF_DIR / "eval" / f"{config['eval_name']}.yaml").exists()
    folder = paths.analysis_dir("some_run", launch.VERSION, name, config["eval_name"])
    outputs = package.step_outputs(folder, config[name], config["eval_name"])
    assert list(outputs) == list(package.STEPS)
    for step, profile in package.STEPS.items():
        assert callable(getattr(run_module, step))
        assert (CONF_DIR / "slurm" / f"{profile}.yaml").exists()
        assert outputs[step]


def test_unknown_campaign_key_is_refused():
    campaign = new_run_campaign()
    campaign["eval"] = [HOLDOUT]

    with pytest.raises(ValueError, match="unknown keys"):
        launch.check_campaign(campaign)


def conf_copy(tmp_path):
    """A conf folder that links every part of the tracked one but its experiments and campaigns."""
    conf_dir = tmp_path / "conf"
    (conf_dir / "experiments").mkdir(parents=True)
    (conf_dir / "campaign").mkdir()
    for entry in CONF_DIR.iterdir():
        if entry.name not in ("experiments", "campaign"):
            (conf_dir / entry.name).symlink_to(entry)
    return conf_dir


def test_experiment_launches_its_own_run():
    campaign = launch.read_launch(EXAMPLE)

    assert campaign == {**new_run_campaign(), "runs": [EXAMPLE]}


def test_campaign_file_is_read_under_its_name(monkeypatch, tmp_path):
    conf_dir = conf_copy(tmp_path)
    campaign_text = "stages: [infer, evaluate]\nruns: [old_run]\nevals: [eval_mtg_new_val]\n"
    (conf_dir / "campaign" / "old_runs.yaml").write_text(campaign_text)
    monkeypatch.setattr(launch, "CONF_DIR", conf_dir)

    campaign = launch.read_launch("old_runs")

    assert campaign == {"stages": ["infer", "evaluate"], "runs": ["old_run"], "evals": [HOLDOUT]}
    with pytest.raises(FileNotFoundError):
        launch.read_launch("neither_experiment_nor_campaign")


# ── a new run ─────────────────────────────────────────────────────────────────


def test_jobs_of_a_new_run(paths):
    jobs, skipped = launch.plan_campaign(new_run_campaign(), ALL_STAGES, False, paths)
    assert skipped == []
    names = [job.name for job in jobs]
    assert len(names) == len(set(names))

    by_name = {job.name: job for job in jobs}
    train = by_name[f"train_{EXAMPLE}"]
    assert train.command == ["srun", "python3", "deep_lst/train.py", f"+experiments={EXAMPLE}"]
    assert train.profile == "gpu_mlp"
    assert train.after == []

    infer = by_name[f"infer_{EXAMPLE}_{HOLDOUT}"]
    assert infer.command[-2:] == [f"eval={HOLDOUT}", f"experiment={EXAMPLE}"]
    assert infer.after == [train.name]

    verify_init = by_name[f"vinit_{EXAMPLE}_{HOLDOUT}"]
    assert verify_init.after == [infer.name]
    assert verify_init.memory == configured_memory(HOLDOUT)

    evaluate = by_name[f"eval_{EXAMPLE}_{HOLDOUT}"]
    assert evaluate.command == ["python3", "-m", "deep_lst.evaluate", "--experiment", EXAMPLE, "--eval_name", HOLDOUT]
    verify_names = [f"{prefix}_{EXAMPLE}_{HOLDOUT}" for prefix in ("vinit", "vpix", "vanom", "vdiur")]
    assert evaluate.after == verify_names

    # train_mtg_new has one more verify pass, for the month maps
    assert f"vpixm_{EXAMPLE}_train_mtg_new" in by_name
    assert f"vpixm_{EXAMPLE}_{HOLDOUT}" not in by_name


def test_sbatch_line_carries_profile_memory_and_dependency(paths):
    jobs, _ = launch.plan_campaign(new_run_campaign(), ALL_STAGES, False, paths)
    by_name = {job.name: job for job in jobs}
    verify_init = by_name[f"vinit_{EXAMPLE}_{HOLDOUT}"]

    command = launch.sbatch_command(verify_init, {f"infer_{EXAMPLE}_{HOLDOUT}": "123"})

    assert "--partition=big" in command
    assert f"--mem={configured_memory(HOLDOUT)}" in command
    assert "--dependency=afterok:123" in command
    job_script = command.index(launch.JOB_SCRIPT)
    assert command[job_script + 1 : job_script + 4] == ["python3", "-m", "deep_lst.evaluation.verif_init"]


def test_finished_stages_are_skipped(paths):
    results_dir = paths.results_dir(EXAMPLE, launch.VERSION, HOLDOUT)
    finished_forecast(results_dir)
    (results_dir / "tables").mkdir()
    (results_dir / "tables" / "scores.csv").touch()

    jobs, skipped = launch.plan_campaign(new_run_campaign(), ALL_STAGES, False, paths)

    names = [job.name for job in jobs]
    assert f"train_{EXAMPLE}" not in names
    assert not [name for name in names if name.endswith(HOLDOUT)]
    assert f"infer_{EXAMPLE}_train_mtg_new" in names
    assert len(skipped) == 3

    jobs, _ = launch.plan_campaign(new_run_campaign(), ("infer", "evaluate"), True, paths)
    names = [job.name for job in jobs]
    assert f"infer_{EXAMPLE}_{HOLDOUT}" in names
    assert f"eval_{EXAMPLE}_{HOLDOUT}" in names


def test_seed_replicates_are_named_by_their_seed(paths):
    campaign = new_run_campaign()
    campaign["seeds"] = [42, 7]

    jobs, _ = launch.plan_campaign(campaign, ("train",), False, paths)

    assert [job.name for job in jobs] == [f"train_{EXAMPLE}", f"train_{EXAMPLE}_s7"]
    assert jobs[1].command[-3:] == [f"+experiments={EXAMPLE}", "seed=7", "tag=s7"]


def test_experiment_file_with_another_name_is_refused(monkeypatch, tmp_path, paths):
    conf_dir = conf_copy(tmp_path)
    source = CONF_DIR / "experiments" / f"{EXAMPLE}.yaml"
    (conf_dir / "experiments" / "my_run.yaml").write_text(source.read_text())
    monkeypatch.setattr(launch, "CONF_DIR", conf_dir)
    campaign = {"stages": ["train"], "runs": ["my_run"]}

    with pytest.raises(ValueError, match=f"rename the file to {EXAMPLE}.yaml"):
        launch.plan_campaign(campaign, ("train",), False, paths)


# ── a fine-tuning ─────────────────────────────────────────────────────────────

FINETUNE = "v19_mlp_rollout_smoothl1_h24_full_notcc_ft_ifs_control"
FINETUNE_SOURCE = "v19_mlp_rollout_smoothl1_h24_full_notcc"


def test_finetune_starts_from_its_source_and_the_inference_waits_for_it(paths):
    existing_run(paths, FINETUNE_SOURCE)
    campaign = {"stages": ["finetune", "infer"], "runs": [FINETUNE], "evals": [HOLDOUT]}

    jobs, skipped = launch.plan_campaign(campaign, ("finetune", "infer"), False, paths)

    assert skipped == []
    by_name = {job.name: job for job in jobs}
    finetune = by_name[f"finetune_{FINETUNE}"]
    assert finetune.stage == "finetune"
    assert finetune.command == ["srun", "python3", "deep_lst/finetune.py", f"+experiments={FINETUNE}"]
    assert finetune.profile == "gpu_mlp"
    assert by_name[f"infer_{FINETUNE}_{HOLDOUT}"].after == [finetune.name]


def test_finetune_is_composed_against_the_finetune_config():
    config, run_name, model = launch.compose_experiment(FINETUNE)

    assert run_name == FINETUNE
    assert config["from_run"] == f"{FINETUNE_SOURCE}/version_0"
    assert config["optim"]["learning_rate"] == 5e-5  # conf/finetune.yaml
    assert config["splits"]["train"]["init_hours"] == [0, 12]
    assert [entry["source"] for entry in config["overrides"]] == ["ifs_control", "ifs_control"]


def test_finetune_needs_an_existing_source(paths):
    campaign = {"stages": ["finetune"], "runs": [FINETUNE]}

    with pytest.raises(ValueError, match="which does not exist"):
        launch.plan_campaign(campaign, ("finetune",), False, paths)


@pytest.mark.parametrize(
    "run, stages, message",
    [
        (FINETUNE, ("train",), "needs the stage finetune"),
        (EXAMPLE, ("finetune",), "needs the stage train"),
    ],
)
def test_the_training_stage_must_fit_the_run(paths, run, stages, message):
    existing_run(paths, FINETUNE_SOURCE)
    campaign = {"stages": list(stages), "runs": [run]}

    with pytest.raises(ValueError, match=message):
        launch.plan_campaign(campaign, stages, False, paths)


def test_finetune_named_as_its_source_is_refused(monkeypatch, tmp_path):
    conf_dir = conf_copy(tmp_path)
    source = CONF_DIR / "experiments" / f"{FINETUNE}.yaml"
    same_name = source.read_text().replace("tag: notcc_ft_ifs_control", "tag: notcc")
    (conf_dir / "experiments" / f"{FINETUNE_SOURCE}.yaml").write_text(same_name)
    monkeypatch.setattr(launch, "CONF_DIR", conf_dir)

    with pytest.raises(ValueError, match="its own from_run"):
        launch.compose_experiment(FINETUNE_SOURCE)


# ── a campaign on an existing run, without an experiment file ─────────────────


def test_existing_run_needs_no_experiment_file(paths):
    existing_run(paths, "old_run")
    campaign = {"stages": ["infer", "evaluate"], "runs": ["old_run"], "evals": [HOLDOUT, "train_mtg_new"]}

    jobs, skipped = launch.plan_campaign(campaign, ("infer", "evaluate"), False, paths)

    names = [job.name for job in jobs]
    assert skipped == [f"infer old_run on {HOLDOUT}: forecast.zarr exists"]
    assert f"eval_old_run_{HOLDOUT}" in names
    by_name = {job.name: job for job in jobs}
    assert by_name[f"vinit_old_run_{HOLDOUT}"].after == []
    assert by_name["infer_old_run_train_mtg_new"].after == []
    assert by_name["vinit_old_run_train_mtg_new"].after == ["infer_old_run_train_mtg_new"]


def test_run_without_experiment_file_cannot_be_trained(paths):
    campaign = {"stages": ["train"], "runs": ["old_run"]}

    with pytest.raises(ValueError, match="cannot be trained"):
        launch.plan_campaign(campaign, ("train",), False, paths)


def test_untrained_run_is_skipped(paths):
    campaign = {"stages": ["infer", "evaluate"], "runs": ["old_run"], "evals": [HOLDOUT]}

    jobs, skipped = launch.plan_campaign(campaign, ("infer", "evaluate"), False, paths)

    assert jobs == []
    assert skipped == [f"old_run on {HOLDOUT}: no trained run"]


def test_months_reach_the_climpred_passes_and_evaluate(paths):
    existing_run(paths, "old_run")
    campaign = {"stages": ["evaluate"], "runs": ["old_run"], "evals": [HOLDOUT]}
    campaign["evaluate"] = {"months": [1, 2, 3, 4]}

    jobs, _ = launch.plan_campaign(campaign, ("evaluate",), False, paths)

    by_name = {job.name: job for job in jobs}
    month_args = ["--months", "1", "2", "3", "4"]
    assert by_name[f"vinit_old_run_{HOLDOUT}"].command[-5:] == month_args
    assert by_name[f"eval_old_run_{HOLDOUT}"].command[-5:] == month_args
    assert "--months" not in by_name[f"vdiur_old_run_{HOLDOUT}"].command


# ── variants ──────────────────────────────────────────────────────────────────

SOIL_OVERRIDES = [{"modality": "era5_land", "variables": ["stl1", "stl2", "swvl1", "swvl2"], "mode": "persist_init"}]


def variant_campaign(variants):
    return {"stages": ["infer", "evaluate"], "runs": ["old_run"], "evals": [HOLDOUT], "variants": variants}


def test_variant_gets_its_own_inference_and_evaluation(paths):
    existing_run(paths, "old_run")  # with the plain forecast on the holdout
    campaign = variant_campaign({"soil_persist": {"overrides": SOIL_OVERRIDES}})

    jobs, skipped = launch.plan_campaign(campaign, ("infer", "evaluate"), False, paths)

    assert skipped == [f"infer old_run on {HOLDOUT}: forecast.zarr exists"]
    by_name = {job.name: job for job in jobs}
    label = f"old_run_{HOLDOUT}_soil_persist"
    infer = by_name[f"infer_{label}"]
    assert infer.after == []
    assert infer.command == [
        "srun",
        "python3",
        "deep_lst/infer.py",
        f"eval={HOLDOUT}",
        "experiment=old_run",
        "variant=soil_persist",
        "overrides=[{modality:era5_land,variables:[stl1,stl2,swvl1,swvl2],mode:persist_init}]",
    ]
    verify_init = by_name[f"vinit_{label}"]
    assert verify_init.after == [infer.name]
    assert verify_init.command[3:9] == ["--experiment", "old_run", "--eval_name", HOLDOUT, "--variant", "soil_persist"]
    evaluate = by_name[f"eval_{label}"]
    assert evaluate.command[-2:] == ["--variant", "soil_persist"]
    assert evaluate.after == [f"{prefix}_{label}" for prefix in ("vinit", "vpix", "vanom", "vdiur")]
    # the plain forecast is evaluated next to it, as without variants
    assert "--variant" not in by_name[f"eval_old_run_{HOLDOUT}"].command


def test_what_the_launcher_passes_is_what_the_inference_composes():
    variants = {"soil_persist": {"overrides": SOIL_OVERRIDES, "init_fill": "gated"}}
    arguments = launch.variant_arguments("soil_persist", variants["soil_persist"])

    with initialize_config_dir(config_dir=str(CONF_DIR), version_base="1.3"):
        cfg = compose(config_name="infer", overrides=[f"eval={HOLDOUT}", "experiment=old_run", *arguments])

    assert cfg.variant == "soil_persist"
    assert OmegaConf.to_container(cfg.overrides) == SOIL_OVERRIDES
    assert cfg.init_fill == "gated"
    with pytest.raises(ValueError, match="command line"):
        launch.hydra_value([{"modality": "era5 land"}])


@pytest.mark.parametrize("variant", [None, "soil_persist"])
def test_unconfirmed_forecasts_stop_planning_before_submission(paths, variant):
    existing_run(paths, "old_run")
    campaign = variant_campaign({"soil_persist": {"overrides": SOIL_OVERRIDES}})
    folder = paths.results_dir("old_run", launch.VERSION, HOLDOUT, variant)
    store = folder / "forecast.zarr"
    if variant:
        finished_forecast(folder)
    (store / "_SUCCESS").unlink()
    with pytest.raises(RuntimeError, match="Cannot confirm completion"):
        launch.plan_campaign(campaign, ("infer", "evaluate"), False, paths)
    assert not (store / "_SUCCESS").exists()

    (store / "_SUCCESS").touch()
    (folder / "forecast.zarr.incomplete").touch()
    with pytest.raises(RuntimeError, match="interrupted"):
        launch.plan_campaign(campaign, ("evaluate",), True, paths)
    with pytest.raises(RuntimeError, match="interrupted"):
        launch.plan_campaign(campaign, ("infer", "evaluate"), True, paths)


def test_finished_variant_is_skipped_in_its_own_folder(paths):
    existing_run(paths, "old_run")
    variant_dir = paths.results_dir("old_run", launch.VERSION, HOLDOUT, "soil_persist")
    assert variant_dir == paths.analysis_dir("old_run", launch.VERSION, "soil_persist", HOLDOUT)
    finished_forecast(variant_dir)
    campaign = variant_campaign({"soil_persist": {"overrides": SOIL_OVERRIDES}})

    jobs, skipped = launch.plan_campaign(campaign, ("infer", "evaluate"), False, paths)

    names = [job.name for job in jobs]
    assert f"infer_old_run_{HOLDOUT}_soil_persist" not in names
    assert f"infer old_run on {HOLDOUT}, variant soil_persist: forecast.zarr exists" in skipped
    assert f"eval_old_run_{HOLDOUT}_soil_persist" in names

    (variant_dir / "tables").mkdir()
    (variant_dir / "tables" / "scores.csv").touch()
    jobs, skipped = launch.plan_campaign(campaign, ("infer", "evaluate"), False, paths)
    assert not [job.name for job in jobs if job.name.endswith("soil_persist")]
    assert f"evaluate old_run on {HOLDOUT}, variant soil_persist: tables/scores.csv exists" in skipped


def test_another_init_fill_is_a_variant(paths):
    existing_run(paths, "old_run", "config_v1_mlp_gated.yml")  # trained with init_fill gated
    campaign = variant_campaign({"unfilled": {"init_fill": "none"}, "as_trained": {"init_fill": "gated"}})

    jobs, skipped = launch.plan_campaign(campaign, ("infer", "evaluate"), False, paths)

    by_name = {job.name: job for job in jobs}
    infer = by_name[f"infer_old_run_{HOLDOUT}_unfilled"]
    assert infer.command[-2:] == ["variant=unfilled", "init_fill=none"]
    assert f"eval_old_run_{HOLDOUT}_unfilled" in by_name
    # the trained fill is the plain forecast: no second store of it
    assert f"old_run on {HOLDOUT}, variant as_trained: the same as the plain forecast" in skipped
    assert not [name for name in by_name if name.endswith("as_trained")]


STATE_CLIMATOLOGY = [{"modality": "seviri", "variables": ["LST"], "mode": "climatology"}]


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"init_fill": "gated"}, "needs a diagnostic copy"),  # the run has no diagnostic copy of LST
        ({"init_fill": "always"}, "needs a run trained with"),
        ({"overrides": [{"modality": "seviri", "variables": ["LST"], "mode": "persist_init"}]}, "state of the model"),
        ({"overrides": [{"modality": "era5", "variables": ["skt"], "mode": "persist_init"}]}, "not read from a store"),
        ({"overrides": [{"modality": "era5", "variables": ["tp"], "mode": "climatology"}]}, "not a state of the model"),
        ({"overrides": STATE_CLIMATOLOGY, "init_fill": "gated"}, "needs init_fill none"),
    ],
)
def test_variant_the_run_cannot_serve_is_refused(paths, settings, message):
    existing_run(paths, "old_run")  # trained with init_fill none, LST prognostic only
    campaign = variant_campaign({"changed": settings})

    with pytest.raises(ValueError, match=f"variant changed: .*{message}"):
        launch.plan_campaign(campaign, ("infer", "evaluate"), False, paths)


def test_a_state_mode_on_a_run_trained_with_an_init_fill_needs_init_fill_none(paths):
    existing_run(paths, "old_run", "config_v1_mlp_gated.yml")  # trained with init_fill gated
    refused = variant_campaign({"changed": {"overrides": STATE_CLIMATOLOGY}})
    accepted = variant_campaign({"changed": {"overrides": STATE_CLIMATOLOGY, "init_fill": "none"}})

    with pytest.raises(ValueError, match="variant changed: .*needs init_fill none, got gated"):
        launch.plan_campaign(refused, ("infer", "evaluate"), False, paths)
    jobs, _ = launch.plan_campaign(accepted, ("infer", "evaluate"), False, paths)
    infer = {job.name: job for job in jobs}[f"infer_old_run_{HOLDOUT}_changed"]
    assert "init_fill=none" in infer.command


@pytest.mark.parametrize(
    "variants, message",
    [
        ({"drought": {"init_fill": "gated"}}, "name of an analysis"),
        ({"Soil-Persist": {"init_fill": "gated"}}, "lower case"),
        ({"soil_persist": {}}, "names what it changes"),
        ({"soil_persist": SOIL_OVERRIDES}, "names what it changes"),
        ({"soil_persist": {"horizon": 144}}, "unknown keys"),
        ({"soil_persist": {"init_fill": "sometimes"}}, "init_fill must be one of"),
        ({"soil_persist": {"overrides": {"modality": "era5_land"}}}, "list of mappings"),
    ],
)
def test_malformed_variants_block_is_refused(variants, message):
    with pytest.raises(ValueError, match=message):
        launch.check_campaign(variant_campaign(variants))


def test_init_fill_is_no_key_of_the_inference_any_more():
    campaign = variant_campaign({})
    campaign["infer"] = {"init_fill": "gated"}

    with pytest.raises(ValueError, match="unknown keys"):
        launch.check_campaign(campaign)


# ── the stage analyse ─────────────────────────────────────────────────────────


def test_analysis_steps_are_chained(paths):
    existing_run(paths, "old_run")  # with a forecast on the eval set of the sensitivity analysis
    campaign = {"stages": ["analyse"], "runs": ["old_run"], "analyses": ["sensitivity"]}

    jobs, skipped = launch.plan_campaign(campaign, ("analyse",), False, paths)

    assert skipped == []
    forecast, figures = jobs
    assert forecast.name == f"sensitivity_forecast_old_run_{HOLDOUT}"
    assert forecast.stage == "analyse"
    assert forecast.profile == "cpu_infer"
    assert forecast.after == []
    step_command = ["srun", "python3", "deep_lst/analyse.py", "analyses=sensitivity", "experiment=old_run"]
    assert forecast.command == [*step_command, "step=forecast"]
    assert figures.command == [*step_command, "step=figures"]
    assert figures.profile == "analyse"
    assert figures.after == [forecast.name]


def test_analysis_waits_for_the_inference_on_its_eval_set(paths):
    existing_run(paths, "old_run")  # no forecast on zambia, the eval set of the drought study
    campaign = {"stages": ["infer", "analyse"], "runs": ["old_run"], "evals": ["zambia"], "analyses": ["drought"]}

    jobs, _ = launch.plan_campaign(campaign, ("infer", "analyse"), False, paths)

    by_name = {job.name: job for job in jobs}
    assert by_name["drought_forecast_old_run_zambia"].after == ["infer_old_run_zambia"]
    assert by_name["drought_index_old_run_zambia"].after == ["drought_forecast_old_run_zambia"]
    assert by_name["drought_figures_old_run_zambia"].after == ["drought_index_old_run_zambia"]

    jobs, skipped = launch.plan_campaign(campaign, ("analyse",), False, paths)
    assert jobs == []
    assert skipped == ["analyse drought of old_run on zambia: no forecast.zarr"]


def test_finished_analysis_steps_are_skipped(paths):
    existing_run(paths, "old_run")
    (paths.results_dir("old_run", launch.VERSION, "zambia") / "forecast.zarr").mkdir(parents=True)
    folder = paths.analysis_dir("old_run", launch.VERSION, "drought", "zambia")
    (folder / "forecast_seasonal.zarr").mkdir(parents=True)
    campaign = {"stages": ["analyse"], "runs": ["old_run"], "analyses": ["drought"]}

    jobs, skipped = launch.plan_campaign(campaign, ("analyse",), False, paths)

    assert [job.name for job in jobs] == ["drought_index_old_run_zambia", "drought_figures_old_run_zambia"]
    assert jobs[0].after == []
    assert skipped == ["analyse drought of old_run on zambia, step forecast: forecast_seasonal.zarr exists"]

    jobs, skipped = launch.plan_campaign(campaign, ("analyse",), True, paths)
    assert len(jobs) == 3
    assert skipped == []


def test_analyse_needs_analyses_that_exist():
    campaign = {"stages": ["analyse"], "runs": ["old_run"]}
    with pytest.raises(ValueError, match="analyse needs analyses"):
        launch.check_campaign(campaign)

    campaign["analyses"] = ["no_such_analysis"]
    with pytest.raises(ValueError, match="no analysis"):
        launch.check_campaign(campaign)


# ── stage compare ─────────────────────────────────────────────────────────────

JUL_AUG = "eval_mtg_new_val_jul_aug"


@pytest.fixture
def compare_paths(tmp_path):
    return ExperimentPaths(experiment_root=tmp_path / "experiments", results_root=tmp_path / "results")


def compare_campaign(**compare):
    campaign = {
        "stages": ["infer", "evaluate", "compare"],
        "runs": ["old_run"],
        "evals": [JUL_AUG],
        "variants": {"soil_persist": {"overrides": SOIL_OVERRIDES}},
    }
    if compare:
        campaign["compare"] = compare
    return campaign


def test_arm_is_verified_on_the_reference_after_both_inferences(compare_paths):
    existing_run(compare_paths, "old_run")  # no forecast on the July-August set yet

    jobs, _ = launch.plan_campaign(compare_campaign(), ("infer", "evaluate", "compare"), False, compare_paths, "dev")

    by_name = {job.name: job for job in jobs}
    plain, variant = f"old_run_{JUL_AUG}", f"old_run_{JUL_AUG}_soil_persist"
    for prefix in launch.MASKED_PASSES:
        masked = by_name[f"{prefix}_dev_{variant}"]
        assert masked.stage == "compare"
        assert masked.after == [f"infer_{variant}", f"infer_{plain}"]  # the arm and its mask
        assert masked.command[masked.command.index("--campaign") + 1] == "dev"
        assert masked.command[masked.command.index("--mask") + 1] == "old_run"
    compare = by_name[f"compare_dev_{JUL_AUG}"]
    assert compare.after == [f"{prefix}_{plain}" for prefix in ("vinit", "vanom", "vdiur")] + [
        f"{prefix}_dev_{variant}" for prefix in launch.MASKED_PASSES
    ]
    arms = compare.command[compare.command.index("--arms") + 1 :]
    assert arms == ["old_run", "old_run/soil_persist"]
    masked_names = [job.name for job in jobs if job.stage == "compare" and job is not compare]
    assert masked_names == [f"{prefix}_dev_{variant}" for prefix in launch.MASKED_PASSES]  # none for the reference


def test_compare_passes_its_block_and_its_reference(compare_paths):
    existing_run(compare_paths, "old_run")
    campaign = compare_campaign(reference="old_run/soil_persist", metrics=["rmse", "acc"], days=[1, 6])

    jobs, _ = launch.plan_campaign(campaign, ("infer", "evaluate", "compare"), False, compare_paths, "dev")

    compare = jobs[-1]
    assert compare.command[compare.command.index("--arms") + 1 :][:2] == ["old_run/soil_persist", "old_run"]
    assert compare.command[compare.command.index("--metrics") + 1 : compare.command.index("--metrics") + 3] == [
        "rmse",
        "acc",
    ]
    masked = [job for job in jobs if job.name.startswith("cinit_")]
    assert [job.name for job in masked] == [f"cinit_dev_old_run_{JUL_AUG}"]  # the plain forecast is the arm now


def test_compare_passes_the_labels_of_the_arms(compare_paths):
    existing_run(compare_paths, "old_run")
    labels = {"old_run": "A", "old_run/soil_persist": "soil held"}
    campaign = compare_campaign(labels=labels)

    jobs, _ = launch.plan_campaign(campaign, ("infer", "evaluate", "compare"), False, compare_paths, "dev")

    compare = jobs[-1]
    passed = compare.command[compare.command.index("--labels") + 1 :]
    assert passed == ["old_run=A", "old_run/soil_persist=soil held"]


def test_compare_runs_again_on_the_verified_arms(compare_paths):
    existing_run(compare_paths, "old_run")
    for variant in (None, "soil_persist"):
        results_dir = compare_paths.results_dir("old_run", launch.VERSION, JUL_AUG, variant)
        (results_dir / "forecast.zarr").mkdir(parents=True)
        (results_dir / "verif").mkdir()
        for file in launch.COMPARED_FILES:
            (results_dir / "verif" / file).touch()
    arm_verif = compare_paths.arm_dir("dev", JUL_AUG, "old_run/soil_persist") / "verif"
    arm_verif.mkdir(parents=True)
    for file in launch.COMPARED_FILES:
        (arm_verif / file).touch()
    (compare_paths.campaign_dir("dev", JUL_AUG) / "compare.csv").touch()

    jobs, skipped = launch.plan_campaign(compare_campaign(), ("compare",), False, compare_paths, "dev")

    assert [job.name for job in jobs] == [f"compare_dev_{JUL_AUG}"]  # no arm verified again
    assert jobs[0].after == []
    assert any("is verified on the reference's samples" in line for line in skipped)


def test_labels_select_and_order_the_arms(compare_paths):
    existing_run(compare_paths, "old_run")
    existing_run(compare_paths, "other_run")
    campaign = compare_campaign(labels={"old_run": "A", "other_run/soil_persist": "B", "old_run/soil_persist": "C"})
    campaign["runs"] = ["old_run", "other_run"]

    jobs, skipped = launch.plan_campaign(campaign, ("infer", "evaluate", "compare"), False, compare_paths, "dev")

    compare = jobs[-1]
    arms = compare.command[compare.command.index("--arms") + 1 : compare.command.index("--labels")]
    assert arms == ["old_run", "other_run/soil_persist", "old_run/soil_persist"]
    assert f"compare dev on {JUL_AUG}: other_run has no label, left out" in skipped
    masked = [job.name for job in jobs if job.name.startswith("cinit_")]
    assert masked == [f"cinit_dev_other_run_{JUL_AUG}_soil_persist", f"cinit_dev_old_run_{JUL_AUG}_soil_persist"]


def test_compare_needs_a_verified_reference_and_two_arms(compare_paths):
    existing_run(compare_paths, "old_run")
    jobs, skipped = launch.plan_campaign(compare_campaign(), ("compare",), False, compare_paths, "dev")
    assert jobs == []
    assert "has no" in skipped[-1]

    campaign = compare_campaign()
    del campaign["variants"]
    jobs, skipped = launch.plan_campaign(campaign, ("infer", "evaluate", "compare"), False, compare_paths, "dev")
    assert "fewer than two arms" in skipped[-1]


@pytest.mark.parametrize(
    "compare, message",
    [
        ({"reference": "old_run/no_such_variant"}, "no arm"),
        ({"metrics": ["crps"]}, "compare.metrics"),
        ({"group_by": ["valid_month"]}, "compare.group_by"),
        ({"order": ["old_run"]}, "unknown keys"),
        ({"labels": ["plain"]}, "compare.labels must map"),
        ({"labels": {"old_run/no_such_variant": "x"}}, "no arms of the campaign"),
        ({"labels": {"old_run/soil_persist": "x"}}, "must label the reference"),
    ],
)
def test_malformed_compare_block_is_refused(compare_paths, compare, message):
    existing_run(compare_paths, "old_run")
    with pytest.raises(ValueError, match=message):
        launch.plan_campaign(compare_campaign(**compare), ("infer", "compare"), False, compare_paths, "dev")


def test_compare_needs_the_campaign_name(compare_paths):
    with pytest.raises(ValueError, match="name of the campaign"):
        launch.plan_campaign(compare_campaign(), ("compare",), False, compare_paths)
