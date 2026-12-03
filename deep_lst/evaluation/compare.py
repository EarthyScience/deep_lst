"""Stage compare of a campaign: the arms of a campaign on one eval set, in one table and one
figure, every arm on the samples of the reference arm.

An arm is the plain forecast of a run, <run>, or a variant of it, <run>/<variant>. The reference
is scored by its own verification (results/<eval>/verif next to its store). Every other arm is
verified on the samples where the reference has a forecast (the verify passes with --campaign
and --mask, deep_lst/launch.py), into results/campaigns/<campaign>/<eval>/arms/<arm>/verif.
Where an arm has no forecast at a sample of the reference it is scored on the overlap; its
coverage, its count over the reference's, is in the table.

Per arm it reads the sums the verify passes write: by_init.nc (RMSE, bias and the skill against
each baseline, per window, init and lead), anom.nc (the anomaly moments per window, init and
lead: ACC and R2) and diurnal.nc (the same by local solar hour and forecast day). The sums are
pooled over the inits of a group (all inits, one init hour, one init month) and over the leads of
a forecast day before any score is formed; no score is averaged.

Writes to results/campaigns/<campaign>/<eval_name>/:
    compare.nc                 scores by lead hour: (arm, group, window, lead[, baseline])
    compare.csv                scores by forecast day of every arm, group and window, each with
                               its difference to the reference, the count and the coverage
    compare_<metric>.tex       per metric: arms by window and forecast day, group "all"
    compare.pdf                rows metrics, columns windows, x lead hour, a line per arm
    compare_<grouping>.pdf     the same per init hour or init month (window "all"); by solar hour
                               the x axis is the local solar hour, one column per forecast day
    compare_scorecard.pdf      the score card (deep_lst/evaluation/scorecard.py): Koeppen-Geiger
                               group by day and by night, forecast day; written when the
                               reference is verified on the windows kg_<group>_<day|night>
    compare_scorecard_<metric>.tex  its numbers: the arms by these windows and forecast day
    compare_scorecard_solar.pdf  the score card by local solar hour: Koeppen-Geiger group on the
                               first and the last forecast day, from diurnal.nc (always written)

Run: python -m deep_lst.evaluation.compare --campaign <c> --eval_name <e> \\
         --arms <reference> <run>/<variant> ... [--metrics rmse acc] [--group_by init_hour] \\
         [--labels <arm>=<label> ...]
"""

import argparse
import csv

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from deep_lst.utils.io import ExperimentPaths, split_arm

from .derive import MOMENT_NAMES, anomaly_scores, day_labels
from .masks import KG_GROUPS, WINDOW_LABELS
from .plots import BASELINE_LABELS, apply_print_style
from .scorecard import CARD_WINDOWS, REGIONS, draw_scorecard, draw_solar_scorecard
from .tables import SHORT_BASELINE_LABELS, _emit_latex
from .verif_cell import REFERENCES

METRICS = ("rmse", "bias", "skill", "acc", "r2")
GROUPINGS = ("init_hour", "init_month", "solar_hour")
DEFAULT_WINDOWS = ("all", "day", "night", "kg_arid", "kg_tropical", "kg_temperate")
VERIF_FILES = ("by_init.nc", "anom.nc", "diurnal.nc")
METRIC_LABELS = {"rmse": "RMSE [K]", "bias": "Bias [K]", "acc": "ACC", "r2": "Anomaly $R^2$"}
REFERENCE_COLOR = "#0b0b0b"
ARM_COLORS = ("#e34948", "#3b5b8c", "#3a8a80", "#8a7460", "#9a5fa8", "#d0902f", "#5f6b73")


def arm_verif_dir(paths, campaign, eval_name, arm, reference, version="version_0"):
    """verif/ of an arm: the reference's own, every other arm's in the campaign's folder."""
    if arm == reference:
        run, variant = split_arm(arm)
        return paths.results_dir(run, version, eval_name, variant) / "verif"
    return paths.arm_dir(campaign, eval_name, arm) / "verif"


def init_labels(init, grouping):
    """The group of every init: 'all', 'init_hour_<hh>' or 'init_month_<mm>'."""
    if grouping == "all":
        values = np.full(init.size, "all")
    elif grouping == "init_hour":
        values = np.array([f"init_hour_{hour:02d}" for hour in init.dt.hour.values])
    else:
        values = np.array([f"init_month_{month:02d}" for month in init.dt.month.values])
    return xr.DataArray(values, dims="init", coords={"init": init.values}, name="group")


def init_sums(by_init, anom, windows, groupings):
    """Sums of one arm per (group, window, lead): the count, the model's squared and signed
    errors, the baselines' squared errors (each per-init mean times the model's count, the
    weights derive.py pools them with) and the anomaly moments, over the inits of each group."""
    by_init = by_init.sel(window=windows)
    n = by_init["n"]
    sums = xr.Dataset(
        {
            "n": n,
            "se_model": by_init["mse_model"].fillna(0.0) * n,
            "e_model": by_init["bias_model"].fillna(0.0) * n,
            "se_baseline": by_init["mse_baseline"].fillna(0.0) * n,
            "n_baseline": n.expand_dims(baseline=by_init["baseline"].values),
        }
    )
    moments = anom[MOMENT_NAMES].sel(window=windows)
    moments = moments.rename({name: f"anom_{name}" for name in MOMENT_NAMES})
    if "init" not in moments.dims:
        if groupings:
            raise ValueError("anom.nc holds no init dimension (verified before 2026-12): verify again to group by init")
        moments = moments.expand_dims(group=["all"])
    per_group = []
    for grouping in ["all", *groupings]:
        labels = init_labels(sums["init"], grouping)
        grouped = sums.groupby(labels).sum("init")
        if "init" in moments.dims:
            grouped = xr.merge([grouped, moments.groupby(labels).sum("init")])
        else:
            grouped = xr.merge([grouped, moments])
        per_group.append(grouped)
    return xr.concat(per_group, dim="group")


def solar_sums(diurnal, windows, baselines):
    """Sums of one arm per (group = local solar hour, window, day) from diurnal.nc: the month
    of the init and the pixels of a window (all, or a Koeppen-Geiger group) summed out. The
    baselines carry their own counts, as in derive.diurnal_scores."""
    if "month" in diurnal.dims:
        diurnal = diurnal.sum("month")
    per_window = []
    used = []
    for window in windows:
        if window == "all":
            members = np.ones(diurnal.sizes["pixel"], dtype=bool)
        elif window in KG_GROUPS:
            members = diurnal["kg_class"].isin(list(KG_GROUPS[window])).values
        else:
            continue  # a time-of-day window has no meaning by solar hour
        cells = diurnal.isel(pixel=np.where(members)[0]).sum("pixel")
        names = [REFERENCES[baseline] for baseline in baselines]
        sums = xr.Dataset(
            {
                "n": cells["n"],
                "se_model": cells["se_model"],
                "e_model": cells["e_model"],
                "se_baseline": xr.concat([cells[f"se_{name}"] for name in names], dim="baseline"),
                "n_baseline": xr.concat([cells[f"n_{name}"] for name in names], dim="baseline"),
            }
        )
        for name in MOMENT_NAMES:
            sums[f"anom_{name}"] = cells["n"] if name == "n" else cells[f"anom_{name}"]
        per_window.append(sums.assign_coords(baseline=list(baselines)))
        used.append(window)
    sums = xr.concat(per_window, dim="window").assign_coords(window=used)
    labels = [f"solar_hour_{hour:02d}" for hour in sums["hour"].values]
    return sums.rename(hour="group").assign_coords(group=labels)


def scores(sums):
    """Scores from pooled sums: RMSE, bias, skill against every baseline, ACC, anomaly R2."""
    rmse = np.sqrt(sums["se_model"] / sums["n"])
    rmse_baseline = np.sqrt(sums["se_baseline"] / sums["n_baseline"])
    moments = xr.Dataset({name: sums[f"anom_{name}"] for name in MOMENT_NAMES})
    acc, r2 = anomaly_scores(moments)
    return xr.Dataset(
        {
            "n": sums["n"],
            "rmse": rmse,
            "bias": sums["e_model"] / sums["n"],
            "skill": 1.0 - rmse / rmse_baseline,
            "acc": acc,
            "r2": r2,
        }
    )


def arm_scores(verif_dir, windows, groupings, baselines, solar_windows=()):
    """(scores by lead hour, scores by forecast day, scores by solar hour and forecast day) of
    one arm. The scores by solar hour, from diurnal.nc, are of solar_windows and, when solar_hour
    is a grouping, of the windows too, whose solar-hour groups the daily scores then also hold."""
    by_init = xr.open_dataset(verif_dir / "by_init.nc", decode_timedelta=False)
    anom = xr.open_dataset(verif_dir / "anom.nc", decode_timedelta=False)
    init_groupings = [grouping for grouping in groupings if grouping != "solar_hour"]
    sums = init_sums(by_init, anom, windows, init_groupings).sel(baseline=baselines)
    hourly = scores(sums)
    daily = scores(sums.groupby(day_labels(sums["lead"])).sum("lead"))
    solar_wanted = list(solar_windows)
    if "solar_hour" in groupings:
        solar_wanted += [window for window in windows if window not in solar_wanted]
    solar = None
    if solar_wanted:
        diurnal = xr.open_dataset(verif_dir / "diurnal.nc")  # once: a second open of the file can crash
        solar = scores(solar_sums(diurnal, solar_wanted, baselines))
    if "solar_hour" in groupings:
        daily = xr.concat([daily, solar], dim="group", join="outer").sel(window=windows)  # in the order asked
    return hourly, daily, solar


def arm_label(arm, arms, labels=None):
    """The short name of an arm in the tables and figures: its label from the campaign, else the
    variant, or the run where the arms are of several runs."""
    if labels and arm in labels:
        return labels[arm]
    runs = {split_arm(other)[0] for other in arms}
    run, variant = split_arm(arm)
    if len(runs) == 1:
        return variant or "plain"
    return arm


def metric_rows(metrics, baselines):
    """(column name, metric, baseline or None) for every metric; skill once per baseline."""
    rows = []
    for metric in metrics:
        if metric == "skill":
            rows.extend((f"skill_{baseline}", metric, baseline) for baseline in baselines)
        else:
            rows.append((metric, metric, None))
    return rows


def pick(field, metric, baseline):
    values = field[metric]
    return values.sel(baseline=baseline) if baseline is not None else values


def write_csv(path, daily, reference, metrics, baselines, days):
    """compare.csv: per arm, group, window and day the count, the coverage, every metric and its
    difference to the reference."""
    rows = metric_rows(metrics, baselines)
    header = ["arm", "group", "window", "day", "n", "coverage"]
    for name, _, _ in rows:
        header += [name, f"{name}_delta"]
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for arm in daily["arm"].values:
            for group in daily["group"].values:
                for window in daily["window"].values:
                    for day in days:
                        cell = daily.sel(arm=arm, group=group, window=window, day=day)
                        base = daily.sel(arm=reference, group=group, window=window, day=day)
                        n = float(cell["n"])
                        if not np.isfinite(n):
                            continue  # a time-of-day window, which the solar-hour groups do not have
                        values = [str(arm), str(group), str(window), int(day), int(n), n / float(base["n"])]
                        for _, metric, baseline in rows:
                            value = float(pick(cell, metric, baseline))
                            values += [value, value - float(pick(base, metric, baseline))]
                        writer.writerow(values)


def write_tex(out_dir, daily, reference, arms, metrics, baselines, days, labels=None, stem="compare"):
    """<stem>_<metric>.tex: the arms by window (group all) and forecast day; every arm but the
    reference with its difference to the reference in brackets."""
    reference_label = arm_label(reference, arms, labels).replace("_", r"\_")
    for name, metric, baseline in metric_rows(metrics, baselines):
        rows = []
        for window in daily["window"].values:
            group = WINDOW_LABELS.get(str(window), str(window).capitalize())
            for arm in arms:
                values = []
                for day in days:
                    value = float(pick(daily.sel(arm=arm, group="all", window=window, day=day), metric, baseline))
                    base = float(pick(daily.sel(arm=reference, group="all", window=window, day=day), metric, baseline))
                    values.append((value, None if arm == reference else value - base))
                rows.append((group, arm_label(arm, arms, labels).replace("_", r"\_"), values))

        def cells(values):
            return [f"{value:.2f}" if delta is None else f"{value:.2f} ({delta:+.2f})" for value, delta in values]

        title = METRIC_LABELS.get(metric, f"Skill against {BASELINE_LABELS.get(baseline, baseline)}")
        header = "Arm & " + " & ".join(f"day {day}" for day in days) + r" \\"
        caption = (
            f"{title} by forecast day, every arm on the samples of the reference ({reference_label}); "
            "in brackets the difference to it."
        )
        _emit_latex(out_dir / f"{stem}_{name}.tex", "l" + "r" * len(days), header, rows, caption, cells)


def draw_panels(fields, columns, x, xlabel, reference, arms, metrics, baselines, path, labels=None):
    """Rows metrics, one column per entry of `columns` ((title, selection)), a line per arm."""
    rows = metric_rows(metrics, baselines)
    fig, axes = plt.subplots(len(rows), len(columns), figsize=(4.2 * len(columns), 3.0 * len(rows)), squeeze=False)
    for column, (title, selection) in enumerate(columns):
        for row, (name, metric, baseline) in enumerate(rows):
            ax = axes[row, column]
            for index, arm in enumerate(arms):
                values = pick(fields.sel(arm=arm, **selection), metric, baseline)
                color = REFERENCE_COLOR if arm == reference else ARM_COLORS[index % len(ARM_COLORS)]
                width = 2.0 if arm == reference else 1.4
                ax.plot(x, values, color=color, lw=width, label=arm_label(arm, arms, labels))
            if metric in ("bias", "skill"):
                ax.axhline(0.0, color="#c3c2b7", lw=0.6)
            if row == 0:
                ax.set_title(title)
            if column == 0:
                ax.set_ylabel(METRIC_LABELS.get(metric, f"Skill ({SHORT_BASELINE_LABELS.get(baseline, baseline)})"))
            if row == len(rows) - 1:
                ax.set_xlabel(xlabel)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(arms), frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--campaign", required=True, help="campaign name: results/campaigns/<campaign>/")
    parser.add_argument("--eval_name", required=True, help="eval set the arms were inferred on")
    parser.add_argument("--arms", nargs="+", required=True, help="<run> or <run>/<variant>; the first is the reference")
    parser.add_argument("--metrics", nargs="+", choices=METRICS, default=list(METRICS))
    parser.add_argument("--windows", nargs="+", default=None, help="verified windows; default: the plain and KG ones")
    parser.add_argument("--days", nargs="+", type=int, default=None, help="forecast days of the table; default all")
    parser.add_argument("--group_by", nargs="*", choices=GROUPINGS, default=[], help="groupings besides all inits")
    parser.add_argument("--labels", nargs="*", default=[], help="<arm>=<label>: names of arms in tables and figures")
    parser.add_argument("--version", default="version_0")
    args = parser.parse_args()
    apply_print_style()

    labels = {}
    for entry in args.labels:
        arm, label = entry.split("=", 1)
        labels[arm] = label
    paths = ExperimentPaths()
    reference = args.arms[0]
    out_dir = paths.campaign_dir(args.campaign, args.eval_name)
    reference_dir = arm_verif_dir(paths, args.campaign, args.eval_name, reference, reference, args.version)
    reference_by_init = xr.open_dataset(reference_dir / "by_init.nc", decode_timedelta=False)
    verified = [str(window) for window in reference_by_init["window"].values]
    windows = args.windows or [window for window in DEFAULT_WINDOWS if window in verified]
    unverified = [window for window in windows if window not in verified]
    if unverified:
        raise ValueError(f"windows {unverified} are not verified on {args.eval_name}; verified are {verified}")
    baselines = [str(baseline) for baseline in reference_by_init["baseline"].values]
    with_card = all(window in verified for window in CARD_WINDOWS)

    region_windows = [region for region, _ in REGIONS]
    hourly, daily, card, solar_card, arms = [], [], [], [], []
    for arm in args.arms:
        verif_dir = arm_verif_dir(paths, args.campaign, args.eval_name, arm, reference, args.version)
        missing = [name for name in VERIF_FILES if not (verif_dir / name).exists()]
        if missing:
            if arm == reference:
                raise FileNotFoundError(f"the reference {arm} has no {missing} in {verif_dir}")
            print(f"MISSING {arm}: no {missing} in {verif_dir}; left out")
            continue
        read_windows = list(windows)
        if with_card:
            read_windows += [window for window in CARD_WINDOWS if window not in windows]
        arm_hourly, arm_daily, arm_solar = arm_scores(
            verif_dir, read_windows, args.group_by, baselines, solar_windows=region_windows
        )
        hourly.append(arm_hourly.sel(window=windows))
        daily.append(arm_daily.sel(window=windows))
        if with_card:
            card.append(arm_daily.sel(group="all", window=list(CARD_WINDOWS)))
        solar_card.append(arm_solar.sel(window=region_windows))
        arms.append(arm)
    hourly = xr.concat(hourly, dim="arm").assign_coords(arm=arms)
    daily = xr.concat(daily, dim="arm").assign_coords(arm=arms)
    days = args.days or [int(day) for day in daily["day"].values]

    coverage = daily["n"] / daily["n"].sel(arm=reference)
    for arm in arms:
        lowest = float(coverage.sel(arm=arm, group="all").min())
        print(f"{arm}: coverage of the reference's samples {lowest:.4f} (lowest over windows and days)")

    out_dir.mkdir(parents=True, exist_ok=True)
    hourly.to_netcdf(out_dir / "compare.nc")
    write_csv(out_dir / "compare.csv", daily, reference, args.metrics, baselines, days)
    write_tex(out_dir, daily, reference, arms, args.metrics, baselines, days, labels)
    card_labels = {arm: arm_label(arm, arms, labels) for arm in arms}
    solar_card = xr.concat(solar_card, dim="arm").assign_coords(arm=arms)
    path = out_dir / "compare_scorecard_solar.pdf"
    draw_solar_scorecard(solar_card, reference, arms, card_labels, baselines, days, path)
    if with_card:
        card = xr.concat(card, dim="arm").assign_coords(arm=arms).sel(day=days)
        draw_scorecard(card, reference, arms, card_labels, baselines, out_dir / "compare_scorecard.pdf")
        card_tex = card.expand_dims(group=["all"])  # the layout write_tex reads
        write_tex(out_dir, card_tex, reference, arms, args.metrics, baselines, days, labels, stem="compare_scorecard")
    else:
        print(f"no score card: the reference is not verified on {list(CARD_WINDOWS)}")
    leads = hourly["lead"].values
    columns = [
        (WINDOW_LABELS.get(window, window.capitalize()), {"group": "all", "window": window}) for window in windows
    ]
    path = out_dir / "compare.pdf"
    draw_panels(hourly, columns, leads, "Lead [h]", reference, arms, args.metrics, baselines, path, labels)
    for grouping in args.group_by:
        if grouping == "solar_hour":
            groups = [str(group) for group in daily["group"].values if str(group).startswith("solar_hour_")]
            solar = daily.sel(group=groups, window="all")
            columns = [(f"Day {day}", {"day": day}) for day in days]
            hours = [int(group.rsplit("_", 1)[1]) for group in groups]
            path = out_dir / "compare_solar_hour.pdf"
            draw_panels(
                solar, columns, hours, "Local solar hour", reference, arms, args.metrics, baselines, path, labels
            )
            continue
        groups = [str(group) for group in hourly["group"].values if str(group).startswith(grouping)]
        columns = [(group.replace("_", " ").capitalize(), {"group": group, "window": "all"}) for group in groups]
        path = out_dir / f"compare_{grouping}.pdf"
        draw_panels(hourly, columns, leads, "Lead [h]", reference, arms, args.metrics, baselines, path, labels)
    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    main()
