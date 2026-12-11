# Draw the arm comparison figure from a results csv.
#
#     python scripts/plot_arms.py --table pairfeat_all_9seeds.csv
#
# Writes an svg and a png next to the table. The svg is the one to put
# in slides or a report, because it stays sharp at any size.
#
# One bar per arm, sorted by mean test mAP. The small dots behind each
# bar are the ten per fold scores. Those matter. Fold variance here is
# large, because test agonist counts run from 13 on fold 4 to 108 on
# fold 3, so a bar alone would hide how uneven the folds are.
#
# Control arms are drawn in a second colour. They are meant to land at
# chance, so they are not failures. They are the evidence that the
# other arms are real.
#
# Two reference lines. Random is 0.0211, which is the agonist rate.
# DeorphaNN is their published 0.45.

import argparse
import os

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

# Categorical slots 1 and 2 from the validated palette. Checked with
# the palette validator: adjacent CVD delta E 26.6, normal vision 35.2,
# both well clear of the floors. The orange sits under 3 to 1 against a
# white surface, so every bar carries a visible value label.
SERIES_MODEL = "#257de0"
SERIES_CONTROL = "#f47230"

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"

CONTROL_ARMS = ("edgecount", "shuffled")

RANDOM_MAP = 0.0211
DEORPHANN_MAP = 0.45

# Right edge of the plot, and where the value column sits inside it.
# Per fold scores reach about 0.64, so the column has to clear that.
PLOT_LIMIT = 0.78
LABEL_COLUMN = 0.775

# Plain names for the figure. The code names mean nothing to a reader.
LABELS = {
    "confall": "Node + edge + confidence",
    "confonly": "AlphaFold confidence only (6 numbers)",
    "nodefeat": "Node + edge features",
    "edgeattn": "Edge features, attention pool",
    "nodesonly": "Node features only",
    "edgesonly": "Edge features only",
    "pairfeat": "Edge features + ESM-2",
    "open": "ESM-2 only (prior best)",
    "shuffled": "Control: shuffled features",
    "edgecount": "Control: edge count only",
}


def label_for(arm):
    if arm in LABELS:
        return LABELS[arm]
    return arm


def colour_for(arm):
    if arm in CONTROL_ARMS:
        return SERIES_CONTROL
    return SERIES_MODEL


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", default="pairfeat_all_9seeds.csv",
                        help="per fold csv written by compare_pairfeat.py")
    parser.add_argument("--out", default=None,
                        help="output basename, default from the table name")
    parser.add_argument("--title", default="GPCR agonist prediction, "
                        "family held out 10 fold CV",
                        help="figure title")
    args = parser.parse_args()

    table = pd.read_csv(args.table)

    basename = args.out
    if basename is None:
        basename = os.path.splitext(args.table)[0]

    means = table.groupby("arm")["test_map"].mean()
    means = means.sort_values()

    arms = list(means.index)
    positions = list(range(len(arms)))

    height = 0.6 + 0.52 * len(arms)
    figure, axes = plt.subplots(figsize=(9.2, height))
    figure.patch.set_facecolor(SURFACE)
    axes.set_facecolor(SURFACE)

    # Bars first, then the per fold dots on top of them.
    for index in range(len(arms)):
        arm = arms[index]
        axes.barh(positions[index], means[arm], height=0.56,
                  color=colour_for(arm), zorder=2)

    for index in range(len(arms)):
        arm = arms[index]
        part = table[table["arm"] == arm]
        scores = part["test_map"].to_numpy()
        offsets = []
        for row in range(len(scores)):
            offsets.append(positions[index])
        axes.scatter(scores, offsets, s=22, color="#ffffff",
                     edgecolors=TEXT_SECONDARY, linewidths=0.9,
                     alpha=0.9, zorder=4)

    # Value labels sit in their own column to the right of every dot,
    # not at the end of each bar. At the bar end they collide with the
    # per fold dots, which spread well past the mean.
    #
    # The palette validator flags the orange as under 3 to 1 on white,
    # and visible labels are the required relief for that.
    for index in range(len(arms)):
        arm = arms[index]
        axes.text(LABEL_COLUMN, positions[index],
                  "%.3f" % means[arm], va="center", ha="right",
                  fontsize=10, color=TEXT_PRIMARY, zorder=5)

    axes.axvline(RANDOM_MAP, color=TEXT_SECONDARY, linewidth=1.0,
                 linestyle=":", zorder=1)
    axes.axvline(DEORPHANN_MAP, color=TEXT_SECONDARY, linewidth=1.0,
                 linestyle="--", zorder=1)

    top = len(arms) - 0.35
    axes.text(RANDOM_MAP + 0.006, top, "random 0.021", fontsize=9,
              color=TEXT_SECONDARY, va="bottom", ha="left")
    axes.text(DEORPHANN_MAP - 0.006, top, "DeorphaNN 0.45", fontsize=9,
              color=TEXT_SECONDARY, va="bottom", ha="right")

    axes.set_yticks(positions)
    labels = []
    for arm in arms:
        labels.append(label_for(arm))
    axes.set_yticklabels(labels, fontsize=10, color=TEXT_PRIMARY)

    axes.set_xlabel("mean per-receptor average precision",
                    fontsize=10, color=TEXT_SECONDARY)
    axes.set_xlim(0, PLOT_LIMIT)
    axes.set_ylim(-0.7, len(arms) - 0.1)

    axes.set_title(args.title, fontsize=12, color=TEXT_PRIMARY,
                   loc="left", pad=22)

    axes.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    axes.yaxis.grid(False)
    axes.set_axisbelow(True)
    axes.spines["top"].set_visible(False)
    axes.spines["right"].set_visible(False)
    axes.spines["left"].set_color(GRID)
    axes.spines["bottom"].set_color(GRID)
    axes.tick_params(axis="x", colors=TEXT_SECONDARY, length=0)
    axes.tick_params(axis="y", length=0)

    # Two colours are on screen, so identity never rests on colour
    # alone. The control bars also say so in their own labels.
    handles = []
    handles.append(plt.Rectangle((0, 0), 1, 1, color=SERIES_MODEL))
    handles.append(plt.Rectangle((0, 0), 1, 1, color=SERIES_CONTROL))
    legend = axes.legend(handles,
                         ["Model arms", "Controls (expected at chance)"],
                         loc="lower right", frameon=False, fontsize=9,
                         bbox_to_anchor=(1.0, -0.02))
    for text in legend.get_texts():
        text.set_color(TEXT_SECONDARY)

    figure.tight_layout()

    svg_path = basename + ".svg"
    png_path = basename + ".png"
    figure.savefig(svg_path, format="svg", facecolor=SURFACE)
    figure.savefig(png_path, format="png", dpi=200, facecolor=SURFACE)

    print("arms plotted : " + str(len(arms)))
    print("wrote        : " + svg_path)
    print("wrote        : " + png_path)


if __name__ == "__main__":
    main()
