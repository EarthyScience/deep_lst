"""The SLURM launcher (deep_lst/launch.py) and the files it reads.

Covered:
  - every conf/experiments/<name>.yaml composes, is named after the run it composes, and
    launches that run on eval sets the launcher can use
  - every conf/campaign/<name>.yaml is well formed and names runs and eval sets the launcher
    can use
  - the jobs of a campaign on a new run, and their dependencies
  - inference and evaluation of an existing run without an experiment file
  - stages whose output exists are skipped
  - seed replicates, month windows and an init fill that deviates from the trained one
  - every conf/analyses/<name>.yaml has a package the launcher can use, and the jobs of the
    stage analyse: one per step, behind the inference on the eval set of the analysis
"""

import importlib
from pathlib import Path

import pytest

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


def new_run_campaign():
    return {"stages": list(ALL_STAGES), "runs": [EXAMPLE], "evals": [HOLDOUT, "train_mtg_new"]}


def existing_run(paths, name):
    """A trained run without an experiment file: its folder with a saved config."""
    version_dir = paths.experiment_dir(name) / launch.VERSION
    version_dir.mkdir(parents=True)
    saved_config = (FIXTURE_DIR / "config_v1_default.yml").read_text()
    (version_dir / "config.yml").write_text(saved_config)
    (paths.results_dir(name, launch.VERSION, HOLDOUT) / "forecast.zarr").mkdir(parents=True)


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
    assert verify_init.memory == "320G"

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
    assert "--mem=320G" in command
    assert "--dependency=afterok:123" in command
    job_script = command.index(launch.JOB_SCRIPT)
    assert command[job_script + 1 : job_script + 4] == ["python3", "-m", "deep_lst.evaluation.verif_init"]


def test_finished_stages_are_skipped(paths):
    results_dir = paths.results_dir(EXAMPLE, launch.VERSION, HOLDOUT)
    (results_dir / "forecast.zarr").mkdir(parents=True)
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


def test_deviating_init_fill_gets_its_own_store_and_no_evaluate(paths):
    existing_run(paths, "old_run")  # trained with init_fill none
    campaign = {"stages": ["infer", "evaluate"], "runs": ["old_run"], "evals": [HOLDOUT]}
    campaign["infer"] = {"init_fill": "gated"}

    jobs, skipped = launch.plan_campaign(campaign, ("infer", "evaluate"), False, paths)

    names = [job.name for job in jobs]
    infer = jobs[0]
    assert infer.name == f"infer_old_run_{HOLDOUT}_gated"
    assert infer.command[-1] == "init_fill=gated"
    verify_init = jobs[1]
    assert verify_init.name == f"vinit_old_run_{HOLDOUT}_gated"
    assert verify_init.command[7:9] == ["--init_fill", "gated"]
    assert not [name for name in names if name.startswith("eval_")]
    assert len(skipped) == 1

    campaign["infer"] = {"init_fill": "none"}  # the trained fill: the canonical store
    jobs, skipped = launch.plan_campaign(campaign, ("infer", "evaluate"), False, paths)
    assert skipped == [f"infer old_run on {HOLDOUT}: forecast.zarr exists"]
    assert f"eval_old_run_{HOLDOUT}" in [job.name for job in jobs]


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
