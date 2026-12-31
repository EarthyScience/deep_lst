"""Stage compare (deep_lst/evaluation/compare.py) and the verification of an arm on the samples
of the reference (--campaign, --mask in deep_lst/evaluation/common.py).

Covered, on synthetic verification files:
  - the scores of a group pool the sums of its inits and the leads of a day first: the RMSE of
    all inits is evaluate's (derive.pooled_mean), that of an init hour the one of its inits alone
  - ACC and R2 come from the summed moments
  - an arm with the reference's files differs from it by exactly 0, its coverage is 1
  - compare writes its table, csv and figures; an arm without files is left out
  - the score card and its tables are written when the card's windows are verified, with the
    labels of the campaign, and the card by solar hour; by forecast day a box runs from the
    first day below its limit, by solar hour each hour below it has its own; boxes only in the
    ACC rows (ACC_LIMIT) and the skill rows (SKILL_LIMIT)
  - the mask: an arm keeps its forecast only where the reference has one
"""

import argparse
import csv
import sys

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from deep_lst.evaluation import compare
from deep_lst.evaluation.common import forecast_path, mask_to_arm
from deep_lst.evaluation.derive import MOMENT_NAMES, anomaly_scores, day_labels, pooled_mean
from deep_lst.evaluation.scorecard import (
    ACC_LIMIT,
    CARD_WINDOWS,
    REGIONS,
    SKILL_LIMIT,
    card_rows,
    day_blocks,
    hour_blocks,
    spans_below,
)
from deep_lst.utils.io import ExperimentPaths

INITS = pd.date_range("2024-07-25", periods=16, freq="12h")  # two months, 00 and 12 UTC
LEADS = np.arange(1, 49)
WINDOWS = ["all", "day", "night", "kg_arid", "kg_tropical", "kg_temperate", *CARD_WINDOWS]
BASELINES = ["clim_smooth", "persistence"]
EVAL = "eval_mtg_new_val_jul_aug"
REFERENCE = "ref_run"


def verif_files(seed):
    """by_init.nc, anom.nc and diurnal.nc of one arm, with the layouts the verify passes write."""
    rng = np.random.default_rng(seed)
    shape = (len(WINDOWS), INITS.size, LEADS.size)
    coords = {"window": WINDOWS, "init": INITS, "lead": LEADS}
    n = rng.integers(20, 60, shape).astype(float)
    by_init = xr.Dataset(
        {
            "mse_model": (("window", "init", "lead"), rng.uniform(1.0, 4.0, shape)),
            "bias_model": (("window", "init", "lead"), rng.normal(0.0, 0.5, shape)),
            "mse_baseline": (
                ("baseline", "window", "init", "lead"),
                rng.uniform(4.0, 9.0, (len(BASELINES),) + shape),
            ),
            "n": (("window", "init", "lead"), n),
        },
        coords=coords | {"baseline": BASELINES},
    )
    mean_f, mean_o = rng.normal(0.0, 1.0, shape), rng.normal(0.0, 1.0, shape)
    anom = xr.Dataset(
        {
            "n": (("window", "init", "lead"), n),
            "sum_f": (("window", "init", "lead"), n * mean_f),
            "sum_o": (("window", "init", "lead"), n * mean_o),
            "sum_ff": (("window", "init", "lead"), n * (2.0 + mean_f**2)),
            "sum_oo": (("window", "init", "lead"), n * (2.0 + mean_o**2)),
            "sum_fo": (("window", "init", "lead"), n * (1.0 + mean_f * mean_o)),
        },
        coords=coords,
    )
    cells = (2, 24, 2, 4)  # month, hour, day, pixel
    counts = rng.integers(5, 30, cells).astype(float)
    diurnal = {"n": counts, "se_model": counts * 2.0, "e_model": counts * 0.1}
    for name in ("sum_f", "sum_o"):
        diurnal[f"anom_{name}"] = counts * rng.uniform(-1.0, 1.0, cells)  # mean^2 < 3: a positive variance
    diurnal["anom_sum_ff"] = counts * 3.0
    diurnal["anom_sum_oo"] = counts * 3.0
    diurnal["anom_sum_fo"] = counts * 1.5
    for name in ("clim", "persistence"):
        diurnal[f"n_{name}"] = counts
        diurnal[f"se_{name}"] = counts * 5.0
    diurnal = xr.Dataset(
        {name: (("month", "hour", "day", "pixel"), values) for name, values in diurnal.items()},
        coords={"month": [7, 8], "hour": np.arange(24), "day": [1, 2], "kg_class": ("pixel", [2, 5, 9, 5])},
    )
    return by_init, anom, diurnal


def write_verif(folder, seed):
    folder.mkdir(parents=True)
    by_init, anom, diurnal = verif_files(seed)
    by_init.to_netcdf(folder / "by_init.nc")
    anom.to_netcdf(folder / "anom.nc")
    diurnal.to_netcdf(folder / "diurnal.nc")
    return by_init, anom


def test_scores_pool_the_sums_of_a_group_before_the_score(tmp_path):
    by_init, anom = write_verif(tmp_path / "verif", seed=0)
    hourly, daily, _ = compare.arm_scores(tmp_path / "verif", WINDOWS, ["init_hour", "solar_hour"], BASELINES)

    day = day_labels(by_init["lead"])
    expected = np.sqrt(pooled_mean(by_init["mse_model"], by_init["n"], dim=["init", "lead"], group=day))
    rmse = daily["rmse"].sel(group="all").transpose(*expected.dims)
    np.testing.assert_allclose(rmse.values, expected.values, rtol=1e-12)

    noon = by_init.isel(init=INITS.hour == 12)
    expected_noon = np.sqrt(pooled_mean(noon["mse_model"], noon["n"], dim="init"))
    np.testing.assert_allclose(
        hourly["rmse"].sel(group="init_hour_12").transpose(*expected_noon.dims).values,
        expected_noon.values,
        rtol=1e-12,
    )
    acc, r2 = anomaly_scores(anom[MOMENT_NAMES], dim=["init", "lead"], group=day)
    np.testing.assert_allclose(daily["acc"].sel(group="all").transpose(*acc.dims).values, acc.values, rtol=1e-12)
    np.testing.assert_allclose(daily["r2"].sel(group="all").transpose(*r2.dims).values, r2.values, rtol=1e-12)
    assert "solar_hour_13" in daily["group"].values
    assert list(daily["window"].values) == WINDOWS  # in the order asked


def compare_args(arms, **settings):
    argv = ["compare", "--campaign", "dev", "--eval_name", EVAL, "--arms", *arms]
    for key, values in settings.items():
        argv += [f"--{key}", *[str(value) for value in values]]
    return argv


def test_compare_writes_the_table_and_the_figures(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    paths = ExperimentPaths()
    write_verif(paths.results_dir(REFERENCE, "version_0", EVAL) / "verif", seed=0)
    write_verif(paths.arm_dir("dev", EVAL, f"{REFERENCE}/same") / "verif", seed=0)  # the reference's sums
    write_verif(paths.arm_dir("dev", EVAL, f"{REFERENCE}/other") / "verif", seed=1)
    arms = [REFERENCE, f"{REFERENCE}/same", f"{REFERENCE}/other", f"{REFERENCE}/missing"]
    monkeypatch.setattr(sys, "argv", compare_args(arms, group_by=["init_hour", "solar_hour"], days=[1, 2]))

    compare.main()

    out = paths.campaign_dir("dev", EVAL)
    for name in ("compare.nc", "compare.csv", "compare.pdf", "compare_init_hour.pdf", "compare_solar_hour.pdf"):
        assert (out / name).exists(), name
    assert (out / "compare_rmse.tex").exists() and (out / "compare_skill_persistence.tex").exists()
    with open(out / "compare.csv") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["arm"] for row in rows} == set(arms[:3])  # the arm without files is left out
    same = [row for row in rows if row["arm"] == f"{REFERENCE}/same"]
    deltas = [float(row[name]) for row in same for name in row if name.endswith("_delta")]
    assert deltas and all(delta == 0.0 for delta in deltas)
    assert all(float(row["coverage"]) == 1.0 for row in same)
    other = [row for row in rows if row["arm"] == f"{REFERENCE}/other" and row["group"] == "all"]
    assert any(float(row["rmse_delta"]) != 0.0 for row in other)


def test_compare_draws_the_score_card_with_the_labels(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    paths = ExperimentPaths()
    write_verif(paths.results_dir(REFERENCE, "version_0", EVAL) / "verif", seed=0)
    write_verif(paths.arm_dir("dev", EVAL, f"{REFERENCE}/other") / "verif", seed=1)
    arms = [REFERENCE, f"{REFERENCE}/other"]
    argv = compare_args(arms) + ["--labels", f"{REFERENCE}/other=arm B"]
    monkeypatch.setattr(sys, "argv", argv)

    compare.main()

    out = paths.campaign_dir("dev", EVAL)
    assert (out / "compare_scorecard.pdf").exists()
    assert (out / "compare_scorecard_solar.pdf").exists()
    table = (out / "compare_scorecard_rmse.tex").read_text()
    assert "Arid, day" in table and "Temperate, night" in table
    assert "arm B" in table and "other" not in table  # the label replaces the variant
    assert "arm B" in (out / "compare_rmse.tex").read_text()  # in the plain tables too


def test_box_runs_from_the_first_day_below_the_limit():
    days = [1, 2, 3]
    acc = np.full((len(CARD_WINDOWS), len(days)), ACC_LIMIT + 0.1)
    acc[0, 1] = ACC_LIMIT - 0.1  # first window: below from day 2 on
    acc[0, 2] = ACC_LIMIT + 0.2  # a later recovery does not end the box
    acc[3, 2] = ACC_LIMIT - 0.01  # fourth window: day 3 only
    field = xr.DataArray(acc, dims=("window", "day"), coords={"window": list(CARD_WINDOWS), "day": days})

    spans = spans_below(field, day_blocks(days), ACC_LIMIT, to_block_end=True)

    assert spans == [(1, 3), (3 * len(days) + 2, 4 * len(days))]


def test_box_by_solar_hour_marks_each_hour_below_the_limit():
    days, hours = [1, 2, 10], list(range(24))
    regions = [region for region, _ in REGIONS]
    skill = np.full((len(hours), len(regions), len(days)), 0.2)
    skill[3, 0, 0] = SKILL_LIMIT - 0.1  # first region, day 1: hours 3 and 5, not 4
    skill[5, 0, 0] = SKILL_LIMIT - 0.1
    skill[7, 0, 1] = SKILL_LIMIT - 0.1  # day 2 is not on the card
    skill[0, 2, 2] = SKILL_LIMIT - 0.1  # last region, day 10, hour 0
    groups = [f"solar_hour_{hour:02d}" for hour in hours]
    field = xr.DataArray(
        skill, dims=("group", "window", "day"), coords={"group": groups, "window": regions, "day": days}
    )

    spans = spans_below(field, hour_blocks(days, hours), SKILL_LIMIT, to_block_end=False)

    assert spans == [(3, 4), (5, 6), (5 * 24, 5 * 24 + 1)]


def test_boxes_only_in_the_acc_and_skill_rows():
    days = [1, 2]
    arms = ["ref", "b"]
    shape = (len(arms), len(CARD_WINDOWS), len(days))
    coords = {"arm": arms, "window": list(CARD_WINDOWS), "day": days}
    dims = ("arm", "window", "day")
    acc = np.full(shape, ACC_LIMIT - 0.1)  # every arm below the ACC limit from day 1 on
    skill = np.full((len(BASELINES),) + shape, 0.2)
    skill[0, 1, 0, 1] = SKILL_LIMIT - 0.1  # arm b against the first baseline: below on day 2
    daily = xr.Dataset(
        {
            "rmse": (dims, np.ones(shape)),
            "bias": (dims, np.zeros(shape)),
            "acc": (dims, acc),
            "skill": (("baseline",) + dims, skill),
        },
        coords=coords | {"baseline": BASELINES},
    )
    labels = {"ref": "Ref", "b": "B"}

    card = card_rows(daily, "ref", arms, labels, BASELINES, day_blocks(days), to_block_end=True)

    spans = {}
    for _, groups in card:
        for group_title, _, rows in groups:
            for label, _, row_spans in rows:
                spans[(group_title, label)] = row_spans
    assert spans[("RMSE reduction [%]", "B")] == []
    assert spans[("|Bias| reduction [K]", "B")] == []
    assert spans[("ACC gain", "B")] == [(0, 2), (2, 4), (4, 6), (6, 8), (8, 10), (10, 12)]
    skill_rows = [key for key in spans if key[0].startswith("Skill")]
    first_baseline = skill_rows[0][0]
    assert spans[(first_baseline, "B")] == [(1, 2)]
    assert spans[(first_baseline, "Ref")] == []


def test_unverified_window_is_refused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_verif(ExperimentPaths().results_dir(REFERENCE, "version_0", EVAL) / "verif", seed=0)
    monkeypatch.setattr(sys, "argv", compare_args([REFERENCE], windows=["fvc_d1"]))
    with pytest.raises(ValueError, match="not verified"):
        compare.main()


def forecast_store(path, values):
    inits = pd.date_range("2024-07-01", periods=values.shape[0], freq="12h")
    store = xr.Dataset(
        {"LST_pred": (("init_time", "lead_time", "pixel"), values)},
        coords={"init_time": inits, "lead_time": pd.to_timedelta(np.arange(values.shape[1]), "h")},
    )
    store.to_zarr(path)
    (path / "_SUCCESS").touch()
    return store


def test_verification_rechecks_both_stores_at_read_time(tmp_path):
    paths = ExperimentPaths(experiment_root=tmp_path)
    args = argparse.Namespace(
        paths=paths, experiment="arm", variant="test", version="version_0", eval_name=EVAL, mask=REFERENCE
    )
    with pytest.raises(FileNotFoundError, match="Missing forecast"):
        forecast_path(args)
    assert not paths.experiment_dir("arm").exists()
    store = paths.forecast_path("arm", args.version, EVAL, "test")
    forecast_store(store, np.ones((3, 4, 2)))
    assert forecast_path(args) == store
    (store / "_SUCCESS").unlink()
    with pytest.raises(RuntimeError, match="Cannot confirm completion"):
        forecast_path(args)

    reference = paths.forecast_path(REFERENCE, args.version, EVAL)
    forecast_store(reference, np.ones((3, 4, 2)))
    (reference.parent / "forecast.zarr.incomplete").touch()
    with pytest.raises(RuntimeError, match="interrupted"):
        mask_to_arm(args, None)


def test_an_arm_keeps_its_forecast_where_the_reference_has_one(tmp_path):
    paths = ExperimentPaths(experiment_root=tmp_path)
    reference = np.ones((3, 4, 2), dtype=np.float32)
    reference[1, 2, 0] = np.nan  # no forecast at one reference sample
    forecast_store(paths.results_dir(REFERENCE, "version_0", EVAL) / "forecast.zarr", reference)
    arm = forecast_store(tmp_path / "arm.zarr", np.full((3, 4, 2), 2.0, dtype=np.float32))
    args = argparse.Namespace(mask=REFERENCE, paths=paths, version="version_0", eval_name=EVAL)

    initilised = compare_prepared(arm)
    masked = mask_to_arm(args, initilised)

    assert int(np.isnan(masked["LST"].values).sum()) == 1
    assert np.isnan(masked["LST"].values[1, 1, 0])  # lead 2 of the store is lead position 1
    assert np.isfinite(initilised["LST"].values).all()  # the arm's own cube is untouched
    with pytest.raises(ValueError, match="other init"):
        mask_to_arm(args, initilised.isel(init=slice(0, 2)))


def compare_prepared(store):
    from deep_lst.evaluation.cubes import prepare_initialised

    return prepare_initialised(store)
