"""The score card of a campaign: compare_scorecard.pdf of the stage compare
(deep_lst/evaluation/compare.py), in the style of the ECMWF score cards.

Columns: the three Koeppen-Geiger groups (arid, tropical, temperate), each by day (local solar
hour 10-15) and by night (22-03), each with one column per forecast day. The windows are
kg_<group>_<day|night> of the verification; their scores are those of compare.csv, pooled sums.

Rows, in two blocks:
    against the reference   every other arm, one row group per score, each as an improvement:
                            RMSE reduction in % of the reference's RMSE, |bias| reduction in K,
                            ACC gain
    against the baselines   every arm, the reference first, one row group per baseline: the
                            skill 1 - RMSE / RMSE_baseline in %

Every value is signed so that positive is better, and one colour scale holds for every row and
every campaign: blue = better, red = worse, grey = within the smallest bin. The bins are fixed
and saturate at their outer edges. A dashed box marks the forecast days from the first day on
that the arm is no longer skilful: in the ACC rows from the day its ACC falls below ACC_LIMIT,
in a skill row from the day that skill falls below SKILL_LIMIT. The RMSE and bias rows have
no box.

The numbers of the card are in compare_scorecard_<score>.tex, written by compare.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

from .plots import BASELINE_LABELS

REGIONS = (("kg_arid", "Arid"), ("kg_tropical", "Tropical"), ("kg_temperate", "Temperate"))
TIMES = (("day", "Day 10-15 h"), ("night", "Night 22-03 h"))
CARD_WINDOWS = tuple(f"{region}_{time}" for region, _ in REGIONS for time, _ in TIMES)
ACC_LIMIT = 0.5
SKILL_LIMIT = 0.0  # below: the arm is worse than the baseline

# One diverging scale: seven reds (the first for below the lowest edge), grey, seven blues (the
# last for above the highest edge). Every set of edges has 14 values, symmetric around 0.
REDS = ("#3b0011", "#67001f", "#b2182b", "#d6604d", "#f4a582", "#fcc5b0", "#fbe5dc")
NEUTRAL = "#efefef"
BLUES = ("#e3eef8", "#c6dbef", "#92c5de", "#4393c3", "#2166ac", "#08306b", "#03183a")
RMSE_EDGES = (-50, -20, -10, -5, -2, -1, -0.5, 0.5, 1, 2, 5, 10, 20, 50)
BIAS_EDGES = (-2, -1, -0.5, -0.2, -0.1, -0.05, -0.02, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2)
ACC_EDGES = (-0.5, -0.2, -0.1, -0.05, -0.02, -0.01, -0.005, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
SKILL_EDGES = (-80, -60, -40, -30, -20, -10, -5, 5, 10, 20, 30, 40, 60, 80)
SCALES = {
    "rmse": ("RMSE reduction [%]", RMSE_EDGES),
    "bias": ("|Bias| reduction [K]", BIAS_EDGES),
    "acc": ("ACC gain", ACC_EDGES),
    "skill": ("Skill [%]", SKILL_EDGES),
}

# Sizes in inches and points.
CELL_WIDTH = 0.34
CELL_HEIGHT = 0.38
LABEL_WIDTH = 4.5
BAR_WIDTH = 4.0  # colour bars: width, gap between two, offset of the first from the cells
BAR_GAP = 1.2
BAR_OFFSET = 0.6
FONT_LABEL = 17
FONT_GROUP = 17
FONT_BLOCK = 19
FONT_REGION = 21
FONT_TIME = 17
FONT_DAY = 15
FONT_BAR = 17
FONT_BAR_TICK = 14


def improvement_cmap():
    colors = list(REDS[1:]) + [NEUTRAL] + list(BLUES[:-1])
    cmap = ListedColormap(colors)
    cmap.set_under(REDS[0])
    cmap.set_over(BLUES[-1])
    cmap.set_bad("white")
    return cmap


def column_values(field, days):
    """One row of the card: a (window, day) field in the order of the columns."""
    values = []
    for window in CARD_WINDOWS:
        for day in days:
            values.append(float(field.sel(window=window, day=day)))
    return np.array(values)


def card_rows(daily, reference, arms, labels, baselines, days):
    """The two blocks: (block title, [(group title, scale, [(label, values, box_starts)])]),
    box_starts the columns the dashed boxes start at (first_below), None for no box."""
    others = [arm for arm in arms if arm != reference]
    base = daily.sel(arm=reference)
    rmse_rows, bias_rows, acc_rows = [], [], []
    for arm in others:
        scores = daily.sel(arm=arm)
        rmse_gain = 100.0 * (base["rmse"] - scores["rmse"]) / base["rmse"]
        bias_gain = abs(base["bias"]) - abs(scores["bias"])
        acc_gain = scores["acc"] - base["acc"]
        acc_starts = first_below(scores["acc"], days, ACC_LIMIT)
        rmse_rows.append((labels[arm], column_values(rmse_gain, days), None))
        bias_rows.append((labels[arm], column_values(bias_gain, days), None))
        acc_rows.append((labels[arm], column_values(acc_gain, days), acc_starts))
    blocks = []
    if others:
        reference_groups = [
            ("RMSE reduction [%]", "rmse", rmse_rows),
            ("|Bias| reduction [K]", "bias", bias_rows),
            ("ACC gain", "acc", acc_rows),
        ]
        blocks.append((f"Against the reference ({labels[reference]})", reference_groups))

    baseline_groups = []
    for baseline in baselines:
        rows = []
        for arm in arms:
            skill = daily["skill"].sel(arm=arm, baseline=baseline)
            skill_starts = first_below(skill, days, SKILL_LIMIT)
            rows.append((labels[arm], column_values(100.0 * skill, days), skill_starts))
        title = f"Skill vs {BASELINE_LABELS.get(baseline, baseline)} [%]"
        baseline_groups.append((title, "skill", rows))
    blocks.append(("Against the baselines", baseline_groups))
    return blocks


def first_below(field, days, limit):
    """Per block of columns (window), the first column from which the (window, day) field is
    below limit, or None."""
    starts = []
    for block_index, window in enumerate(CARD_WINDOWS):
        start = None
        for day_index, day in enumerate(days):
            value = float(field.sel(window=window, day=day))
            if value < limit:
                start = block_index * len(days) + day_index
                break
        starts.append(start)
    return starts


def draw_scorecard(daily, reference, arms, labels, baselines, path):
    """compare_scorecard.pdf from the scores by forecast day of the card's windows (group all):
    daily (arm, window, day[, baseline])."""
    days = [int(day) for day in daily["day"].values]
    block_size = len(days)
    n_columns = len(CARD_WINDOWS) * block_size
    blocks = card_rows(daily, reference, arms, labels, baselines, days)

    # Row layout: two rows of space before a block (its title), one before a group (its title).
    n_rows = 0
    for _, groups in blocks:
        n_rows += 2
        for _, _, rows in groups:
            n_rows += len(rows) + 1
    head = 1.3  # inches for the two header lines
    foot = 2.6  # inches for the day axis and the colour bars
    used_scales = []
    for _, groups in blocks:
        for _, scale, _ in groups:
            if scale not in used_scales:
                used_scales.append(scale)
    bars_width = BAR_OFFSET + len(used_scales) * (BAR_WIDTH + BAR_GAP)
    width = LABEL_WIDTH + max(n_columns * CELL_WIDTH + 0.4, bars_width)
    height = head + n_rows * CELL_HEIGHT + foot
    fig = plt.figure(figsize=(width, height))
    left = LABEL_WIDTH / width
    plot_width = n_columns * CELL_WIDTH / width
    top = 1.0 - head / height
    row_height = CELL_HEIGHT / height

    header_ax = fig.add_axes([left, top, plot_width, head / height])
    header_ax.set_xlim(0, n_columns)
    header_ax.set_ylim(0, 2)
    header_ax.axis("off")
    for region_index, (_, region_label) in enumerate(REGIONS):
        start = region_index * len(TIMES) * block_size
        middle = start + len(TIMES) * block_size / 2
        header_ax.text(middle, 1.45, region_label, ha="center", va="center", fontsize=FONT_REGION, weight="bold")
        for time_index, (_, time_label) in enumerate(TIMES):
            block_start = start + time_index * block_size
            header_ax.text(block_start + block_size / 2, 0.4, time_label, ha="center", va="center", fontsize=FONT_TIME)

    cmap = improvement_cmap()
    row_start = 0
    last_ax = None
    for block_title, groups in blocks:
        fig.text(
            0.1 / width,
            top - (row_start + 1.0) * row_height,
            block_title,
            fontsize=FONT_BLOCK,
            weight="bold",
            va="center",
        )
        row_start += 2
        for group_title, scale, rows in groups:
            bottom = top - (row_start + len(rows)) * row_height
            ax = fig.add_axes([left, bottom, plot_width, len(rows) * row_height])
            _, edges = SCALES[scale]
            norm = BoundaryNorm(edges, cmap.N)
            values = np.array([row_values for _, row_values, _ in rows])
            x_edges = np.arange(n_columns + 1)
            y_edges = np.arange(len(rows) + 1)
            ax.pcolormesh(
                x_edges, y_edges, np.ma.masked_invalid(values), cmap=cmap, norm=norm, edgecolors="white", linewidth=0.8
            )
            ax.set_xlim(0, n_columns)
            ax.set_ylim(len(rows), 0)
            for boundary in range(0, n_columns + 1, block_size):
                is_region = boundary % (len(TIMES) * block_size) == 0
                color = "#3d3d3d" if is_region else "#9a9a9a"
                ax.axvline(boundary, color=color, lw=2.0 if is_region else 1.0)
            for row_index, (_, _, box_starts) in enumerate(rows):
                if box_starts is None:
                    continue
                for block_index, start in enumerate(box_starts):
                    if start is None:
                        continue
                    end = (block_index + 1) * block_size
                    corner = (start + 0.08, row_index + 0.1)
                    box_width = end - start - 0.16
                    # a white line under a dark dashed one: visible on dark and on light cells
                    under = plt.Rectangle(corner, box_width, 0.8, fill=False, edgecolor="white", lw=4.0, zorder=3)
                    box = plt.Rectangle(
                        corner,
                        box_width,
                        0.8,
                        fill=False,
                        edgecolor="#1a1a1a",
                        lw=2.0,
                        linestyle=(0, (3, 2)),
                        zorder=4,
                    )
                    ax.add_patch(under)
                    ax.add_patch(box)
            ax.set_xticks([])
            ax.set_yticks(np.arange(len(rows)) + 0.5)
            ax.set_yticklabels([label for label, _, _ in rows])
            ax.tick_params(length=0, labelsize=FONT_LABEL)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.text(0.0, -0.15, group_title, ha="left", va="bottom", fontsize=FONT_GROUP, weight="bold")
            row_start += len(rows) + 1
            last_ax = ax

    day_labels = []
    for _ in CARD_WINDOWS:
        for day in days:
            day_labels.append(str(day))
    last_ax.set_xticks(np.arange(n_columns) + 0.5)
    last_ax.set_xticklabels(day_labels, fontsize=FONT_DAY)
    last_ax.set_xlabel("Forecast day", fontsize=FONT_LABEL)

    # The colour bars side by side under the card, red (worse) left, blue (better) right.
    for index, scale in enumerate(used_scales):
        bar_label, edges = SCALES[scale]
        norm = BoundaryNorm(edges, cmap.N)
        bar_left = (LABEL_WIDTH + BAR_OFFSET + index * (BAR_WIDTH + BAR_GAP)) / width
        bar_ax = fig.add_axes([bar_left, 1.0 / height, BAR_WIDTH / width, 0.38 / height])
        mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        bar = fig.colorbar(mappable, cax=bar_ax, orientation="horizontal", extend="both", ticks=edges)
        tick_labels = [f"{edge:g}" for edge in edges]
        bar.ax.set_xticklabels(tick_labels, rotation=45)
        bar.ax.tick_params(labelsize=FONT_BAR_TICK)
        bar.ax.set_title(bar_label, fontsize=FONT_BAR, pad=10)
        # under the tick labels: worse at the red end, better at the blue end
        bar.ax.text(
            0.0, -2.1, "worse", transform=bar.ax.transAxes, ha="left", va="top", fontsize=FONT_BAR, color=REDS[2]
        )
        bar.ax.text(
            1.0, -2.1, "better", transform=bar.ax.transAxes, ha="right", va="top", fontsize=FONT_BAR, color=BLUES[4]
        )
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
