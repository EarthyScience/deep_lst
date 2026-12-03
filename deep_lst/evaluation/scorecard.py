"""The score cards of a campaign, compare_scorecard.pdf and compare_scorecard_solar.pdf of the
stage compare (deep_lst/evaluation/compare.py), in the style of the ECMWF score cards.

Columns, under the three Koeppen-Geiger groups (arid, tropical, temperate):
    compare_scorecard.pdf        per group by day (local solar hour 10-15) and by night (22-03),
                                 one column per forecast day: the windows kg_<group>_<day|night>
                                 of the verification, the scores of compare.csv (pooled sums)
    compare_scorecard_solar.pdf  per group the first and the last forecast day, one column per
                                 local solar hour: the scores from diurnal.nc, pixels of the
                                 group pooled, as in compare_solar_hour.pdf

Rows, in two blocks:
    Scores          every arm but the reference against the reference, one row group per
                    score, each as an improvement: RMSE reduction in % of the reference's
                    RMSE, |bias| reduction in K, ACC gain
    Skill scores    every arm, the reference first, one row group per baseline: the skill
                    1 - RMSE / RMSE_baseline in %

Every value is signed so that positive is better, and one colour scale holds for every row and
every campaign: blue = better, red = worse, grey = within the smallest bin. The bins are fixed
and saturate at their outer edges. A dashed box marks where the arm is not skilful: in the ACC
rows where its ACC is below ACC_LIMIT, in a skill row where that skill is below SKILL_LIMIT;
the RMSE and bias rows have none. By forecast day a box runs from the first day below the
limit to the end of the block; by solar hour every hour below the limit has its own box.

The numbers of compare_scorecard.pdf are in compare_scorecard_<score>.tex, written by compare;
those by solar hour are in compare.csv when compare groups by solar hour.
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
HOUR_CELL_WIDTH = 0.13  # 24 columns per block on the card by solar hour
HOUR_TICK_STEP = 6  # a tick label every 6 solar hours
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


def day_blocks(days):
    """Columns of compare_scorecard.pdf: per region the day and the night window, one column
    per forecast day. A block is (sub-header, [selection of a column], [tick label])."""
    blocks = []
    for region, _ in REGIONS:
        for time, time_label in TIMES:
            columns = [{"window": f"{region}_{time}", "day": day} for day in days]
            blocks.append((time_label, columns, [str(day) for day in days]))
    return blocks


def hour_blocks(days, hours):
    """Columns of compare_scorecard_solar.pdf: per region the first and the last forecast day,
    one column per local solar hour."""
    blocks = []
    for region, _ in REGIONS:
        for day in (days[0], days[-1]):
            columns = [{"window": region, "day": day, "group": f"solar_hour_{hour:02d}"} for hour in hours]
            tick_labels = [str(hour) if hour % HOUR_TICK_STEP == 0 else "" for hour in hours]
            blocks.append((f"Day {day}", columns, tick_labels))
    return blocks


def column_values(field, blocks):
    """One row of the card: the field at every column, in the order of the columns."""
    values = []
    for _, columns, _ in blocks:
        for column in columns:
            values.append(float(field.sel(column)))
    return np.array(values)


def spans_below(field, blocks, limit, to_block_end):
    """The dashed boxes of a row, as column spans (start, end): where the field is below limit.
    to_block_end: one box per block, from the first column below the limit to the end of the
    block (forecast days on the x axis); else one box per column below the limit."""
    spans = []
    offset = 0
    for _, columns, _ in blocks:
        for index, column in enumerate(columns):
            if float(field.sel(column)) < limit:
                if to_block_end:
                    spans.append((offset + index, offset + len(columns)))
                    break
                spans.append((offset + index, offset + index + 1))
        offset += len(columns)
    return spans


def card_rows(scores, reference, arms, labels, baselines, blocks, to_block_end):
    """The two blocks of rows: (block title, [(group title, scale, [(label, values, spans)])]),
    spans the dashed boxes of the row (spans_below), empty for the RMSE and bias rows."""
    others = [arm for arm in arms if arm != reference]
    base = scores.sel(arm=reference)
    rmse_rows, bias_rows, acc_rows = [], [], []
    for arm in others:
        arm_scores = scores.sel(arm=arm)
        rmse_gain = 100.0 * (base["rmse"] - arm_scores["rmse"]) / base["rmse"]
        bias_gain = abs(base["bias"]) - abs(arm_scores["bias"])
        acc_gain = arm_scores["acc"] - base["acc"]
        acc_spans = spans_below(arm_scores["acc"], blocks, ACC_LIMIT, to_block_end)
        rmse_rows.append((labels[arm], column_values(rmse_gain, blocks), []))
        bias_rows.append((labels[arm], column_values(bias_gain, blocks), []))
        acc_rows.append((labels[arm], column_values(acc_gain, blocks), acc_spans))
    card = []
    if others:
        reference_groups = [
            ("RMSE reduction [%]", "rmse", rmse_rows),
            ("|Bias| reduction [K]", "bias", bias_rows),
            ("ACC gain", "acc", acc_rows),
        ]
        card.append(("Scores", reference_groups))

    baseline_groups = []
    for baseline in baselines:
        rows = []
        for arm in arms:
            skill = scores["skill"].sel(arm=arm, baseline=baseline)
            skill_spans = spans_below(skill, blocks, SKILL_LIMIT, to_block_end)
            rows.append((labels[arm], column_values(100.0 * skill, blocks), skill_spans))
        title = f"Skill vs {BASELINE_LABELS.get(baseline, baseline)} [%]"
        baseline_groups.append((title, "skill", rows))
    card.append(("Skill scores", baseline_groups))
    return card


def draw_scorecard(daily, reference, arms, labels, baselines, path):
    """compare_scorecard.pdf from the scores by forecast day of the card's windows (group all):
    daily (arm, window, day[, baseline]). A box runs from the first day below its limit on."""
    days = [int(day) for day in daily["day"].values]
    blocks = day_blocks(days)
    draw_card(daily, reference, arms, labels, baselines, blocks, True, "Forecast day", CELL_WIDTH, path)


def draw_solar_scorecard(solar, reference, arms, labels, baselines, days, path):
    """compare_scorecard_solar.pdf from the scores by local solar hour and forecast day of the
    Koeppen-Geiger groups: solar (arm, group = solar_hour_<hh>, window, day[, baseline]), on the
    first and the last of days. A box marks each hour below its limit."""
    hours = []
    for group in solar["group"].values:
        hours.append(int(str(group).rsplit("_", 1)[1]))
    blocks = hour_blocks(days, sorted(hours))
    draw_card(solar, reference, arms, labels, baselines, blocks, False, "Local solar hour", HOUR_CELL_WIDTH, path)


def draw_card(scores, reference, arms, labels, baselines, blocks, to_block_end, xlabel, cell_width, path):
    """A score card: the columns of blocks (day_blocks, hour_blocks) under the regions, the rows
    of card_rows, the colour bars under it."""
    card = card_rows(scores, reference, arms, labels, baselines, blocks, to_block_end)
    blocks_per_region = len(blocks) // len(REGIONS)
    block_edges = [0]
    for _, columns, _ in blocks:
        block_edges.append(block_edges[-1] + len(columns))
    n_columns = block_edges[-1]

    # Row layout: two rows of space before a block (its title), one before a group (its title).
    n_rows = 0
    for _, groups in card:
        n_rows += 2
        for _, _, rows in groups:
            n_rows += len(rows) + 1
    head = 1.3  # inches for the two header lines
    foot = 2.6  # inches for the x axis and the colour bars
    used_scales = []
    for _, groups in card:
        for _, scale, _ in groups:
            if scale not in used_scales:
                used_scales.append(scale)
    bars_width = BAR_OFFSET + len(used_scales) * (BAR_WIDTH + BAR_GAP)
    width = LABEL_WIDTH + max(n_columns * cell_width + 0.4, bars_width)
    height = head + n_rows * CELL_HEIGHT + foot
    fig = plt.figure(figsize=(width, height))
    left = LABEL_WIDTH / width
    plot_width = n_columns * cell_width / width
    top = 1.0 - head / height
    row_height = CELL_HEIGHT / height

    header_ax = fig.add_axes([left, top, plot_width, head / height])
    header_ax.set_xlim(0, n_columns)
    header_ax.set_ylim(0, 2)
    header_ax.axis("off")
    for region_index, (_, region_label) in enumerate(REGIONS):
        first = region_index * blocks_per_region
        middle = (block_edges[first] + block_edges[first + blocks_per_region]) / 2
        header_ax.text(middle, 1.45, region_label, ha="center", va="center", fontsize=FONT_REGION, weight="bold")
    for block_index, (sub_header, _, _) in enumerate(blocks):
        middle = (block_edges[block_index] + block_edges[block_index + 1]) / 2
        header_ax.text(middle, 0.4, sub_header, ha="center", va="center", fontsize=FONT_TIME)

    cmap = improvement_cmap()
    line_scale = min(1.0, cell_width / CELL_WIDTH + 0.2)  # the box lines, thinner on narrow cells
    row_start = 0
    last_ax = None
    for block_title, groups in card:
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
            for edge_index, boundary in enumerate(block_edges):
                is_region = edge_index % blocks_per_region == 0
                color = "#3d3d3d" if is_region else "#9a9a9a"
                ax.axvline(boundary, color=color, lw=2.0 if is_region else 1.0)
            for row_index, (_, _, spans) in enumerate(rows):
                for start, end in spans:
                    draw_box(ax, start, end, row_index, line_scale)
            ax.set_xticks([])
            ax.set_yticks(np.arange(len(rows)) + 0.5)
            ax.set_yticklabels([label for label, _, _ in rows])
            ax.tick_params(length=0, labelsize=FONT_LABEL)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.text(0.0, -0.15, group_title, ha="left", va="bottom", fontsize=FONT_GROUP, weight="bold")
            row_start += len(rows) + 1
            last_ax = ax

    tick_labels = []
    for _, _, block_ticks in blocks:
        tick_labels += block_ticks
    last_ax.set_xticks(np.arange(n_columns) + 0.5)
    last_ax.set_xticklabels(tick_labels, fontsize=FONT_DAY)
    last_ax.set_xlabel(xlabel, fontsize=FONT_LABEL)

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


def draw_box(ax, start, end, row_index, line_scale):
    """A dashed box over the columns [start, end) of a row: a white line under a dark dashed
    one, visible on dark and on light cells. line_scale thins the lines on narrow cells."""
    corner = (start + 0.08, row_index + 0.1)
    box_width = end - start - 0.16
    under_width = 4.0 * line_scale
    dash_width = 2.0 * line_scale
    under = plt.Rectangle(corner, box_width, 0.8, fill=False, edgecolor="white", lw=under_width, zorder=3)
    box = plt.Rectangle(
        corner, box_width, 0.8, fill=False, edgecolor="#1a1a1a", lw=dash_width, linestyle=(0, (3, 2)), zorder=4
    )
    ax.add_patch(under)
    ax.add_patch(box)
