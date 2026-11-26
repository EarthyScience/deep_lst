"""Figures of the input sensitivity of trained runs (plots.py).

For one run they are the step `figures` of the analysis. Several runs (e.g. seeds) are
averaged from the command line:

    python -m deep_lst.analyses.sensitivity.figures --experiment <run> <run>_s7 <run>_s23 \\
        --eval_name eval_mtg_new_val --blocks month all --days 1 10 [--metric kelvin|percent]

Per block, writes relevance_<block>_<eval>.pdf (RMSE increase and amplitude error increase,
day 1 -> day 10) and relevance_leads_<block>_<eval>.pdf (RMSE increase per forecast day) into
the sensitivity folder of the first experiment,
experiments/<experiment>/<version>/results/analyses/sensitivity/<eval>/ (--out overrides), and
prints the ranked values. The default metric is the increase in Kelvin; --metric percent gives
the increase relative to the unperturbed RMSE, with "_pct" in the file names.
"""

import argparse
from pathlib import Path

from deep_lst.utils.io import ExperimentPaths

from .forecast import sensitivity_dir
from .plots import METRICS, increase_table, load_relevance, plot_leads, plot_relevance, rank_variables
from .scores import AMPLITUDE_WINDOW


def draw_figures(
    paths, experiments, eval_name, version, blocks, days=(1, 10), window="all", metric="kelvin", out_dir=None
):
    """The relevance figures of every block, the experiments averaged; prints the ranked values."""
    table = load_relevance(paths, experiments, eval_name, version, blocks)
    if out_dir is None:
        first_block = sensitivity_dir(paths, experiments[0], version, eval_name, "permute_days", blocks[0])
        out_dir = first_block.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = eval_name if metric == "kelvin" else f"{eval_name}_pct"
    unit = METRICS[metric]["unit"]

    for block in blocks:
        order = rank_variables(table, block, days[0], window, metric)
        plot_relevance(table, order, block, days, out_dir / f"relevance_{block}_{suffix}.pdf", window, metric)
        plot_leads(table, order, block, out_dir / f"relevance_leads_{block}_{suffix}.pdf", window, metric)
        print(f"=== block {block}: RMSE increase ({unit}) in window {window}, days {days}")
        print(increase_table(table, block, order, days, window, metric).round(3).to_string())
        amplitude = increase_table(table, block, order, days, AMPLITUDE_WINDOW, metric)
        if not amplitude.empty:
            print(f"--- amplitude error increase ({unit}), days {days}")
            print(amplitude.round(3).to_string())
    print(f"wrote relevance_<block>_{suffix}.pdf and relevance_leads_<block>_{suffix}.pdf to {out_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", nargs="+", required=True)
    parser.add_argument("--eval_name", required=True)
    parser.add_argument("--version", default="version_0")
    parser.add_argument("--blocks", nargs="+", default=["month", "all"])
    parser.add_argument("--days", type=int, nargs=2, default=[1, 10], help="first and second forecast day drawn")
    parser.add_argument("--window", default="all", help="window of the RMSE column: all | day | night")
    parser.add_argument("--metric", default="kelvin", choices=list(METRICS))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    draw_figures(
        ExperimentPaths(),
        args.experiment,
        args.eval_name,
        args.version,
        args.blocks,
        args.days,
        args.window,
        args.metric,
        args.out,
    )


if __name__ == "__main__":
    main()
