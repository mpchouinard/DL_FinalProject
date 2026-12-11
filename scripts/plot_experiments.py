# Draws the two experiment panels for the report.
#
#     python scripts/plot_experiments.py
#
# Experiment 1 asks whether a protein language model helps on top of
# AlphaFold structure. Experiment 2 asks whether a multimer aware
# language model helps inside a DeorphaNN style graph network.
#
# One bar per arm, sorted by mean test mAP inside its panel. The small
# dots behind each bar are the ten per fold scores. Those matter. Test
# agonist counts run from 13 on fold 4 to 108 on fold 3, so a bar on
# its own would hide how uneven the folds are.
#
# Arms are read from several result tables. A table that is not on
# this machine is skipped and reported, so the script still draws
# whatever is present. The full figure needs the Turing tables.
#
# Writes an svg and a png. The svg is the one for the report, because
# it stays sharp at any size.

import argparse
import os

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

# Categorical slots 1, 3 and 2 from the validated palette. Checked
# with the palette validator under all pairs in light mode. Worst CVD
# delta E 12.6 and worst normal vision delta E 23.0, both clear of the
# floors. Three slots is the documented all pairs cap. The aqua and
# the orange sit under 3 to 1 on white, so every bar carries a visible
# value label and a named y tick.
GROUP_STRUCTURE = "#257de0"
GROUP_LANGUAGE = "#00b894"
GROUP_CONTROL = "#f47230"

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"

RANDOM_MAP = 0.0211
DEORPHANN_MAP = 0.45

# Right edge of the plot, and where the value column sits inside it.
# Per fold scores reach about 0.67, so the column has to clear that.
PLOT_LIMIT = 0.82
LABEL_COLUMN = 0.815

# Every arm we want drawn. Each row is the table it lives in, the arm
# name inside that table, the label a reader sees, and the group that
# picks its colour.
#
# Groups. "structure" means the features come from AlphaFold alone.
# "language" means a protein language model is in the feature set,
# either ESM-2 or MINT. "control" means the arm is built to land at
# chance and is evidence the rest are real.

PANEL_ONE_TITLE = ("Experiment 1.  Sequence only: can a language "
                   "model rank agonists alone?")

PANEL_ONE = [
    ("contact_comparison.csv", "open",
     "ESM-2 cross-attention, unmasked (3 seeds)", "language"),
    ("contact_comparison.csv", "contact",
     "ESM-2 cross-attention, Arpeggio masked (3 seeds)", "language"),
    ("mint_gnn_comparison.csv", "mint_gnn_focal",
     "DeorphaNN GNN on MINT, focal loss", "language"),
    ("mint_gnn_comparison.csv", "mint_gnn",
     "DeorphaNN GNN on MINT", "language"),
    ("mint_gnn_comparison.csv", "mint_gnn_pocket",
     "DeorphaNN GNN on MINT, pocket contacts", "language"),
    ("mint_comparison.csv", "mint",
     "MINT pooled, no graph (3 seeds)", "language"),
    ("mint_comparison.csv", "esm",
     "ESM-2 pooled, no graph (3 seeds)", "language"),
    ("mint_gnn_comparison.csv", "mint_gnn_shuffled",
     "Control: shuffled MINT features", "control"),
]

PANEL_TWO_TITLE = ("Experiment 2.  Where AlphaFold's signal lives, "
                   "and whether MINT adds to it")

PANEL_TWO = [
    ("combined_9seeds.csv", "gnnall",
     "Contact GNN: AF2 + MINT attention edges", "language"),
    ("combined_9seeds.csv", "gnnfull",
     "Contact GNN: AF2 + MINT attention + pLDDT", "language"),
    ("pairfeat_final_9seeds.csv", "confall",
     "MLP: AF2 nodes + edges + pLDDT", "structure"),
    ("pairfeat_final_9seeds.csv", "nodefeat",
     "MLP: AF2 nodes + edges", "structure"),
    ("combined_9seeds.csv", "gnn",
     "Contact GNN: AF2 only", "structure"),
    ("combined_9seeds.csv", "gnnmint",
     "Contact GNN: AF2 + MINT nodes", "language"),
    ("pairfeat_final_9seeds.csv", "edgeattn",
     "MLP: AF2 edges, attention pool", "structure"),
    ("pairfeat_final_9seeds.csv", "nodesonly",
     "MLP: AF2 nodes only", "structure"),
    ("pairfeat_final_9seeds.csv", "edgesonly",
     "MLP: AF2 edges only", "structure"),
    ("pairfeat_final_9seeds.csv", "confonly",
     "MLP: pLDDT only, 6 numbers", "structure"),
    ("pairfeat_final_9seeds.csv", "pairfeat",
     "MLP: AF2 edges + ESM-2", "language"),
    ("pairfeat_final_9seeds.csv", "open",
     "MLP: ESM-2 only", "language"),
    ("pairfeat_final_9seeds.csv", "shuffled",
     "Control: shuffled AF2 features", "control"),
    ("pairfeat_final_9seeds.csv", "edgecount",
     "Control: edge count only", "control"),
]

COLOURS = {
    "structure": GROUP_STRUCTURE,
    "language": GROUP_LANGUAGE,
    "control": GROUP_CONTROL,
}


# Reads every table a panel spec names, once each. A table that is
# not here is recorded as missing rather than raising, because the
# newer results live on Turing and we still want the rest drawn.
def load_tables(specs, folder):
    tables = {}
    missing = []

    for row in range(len(specs)):
        name = specs[row][0]
        if name in tables:
            continue
        if name in missing:
            continue
        path = os.path.join(folder, name)
        if os.path.exists(path):
            tables[name] = pd.read_csv(path)
        else:
            missing.append(name)

    return tables, missing


# Turns one panel spec into drawable rows, sorted by mean mAP so the
# bars climb up the panel. Any arm whose table or arm name is absent
# is skipped and named, never silently dropped.
def collect(specs, tables):
    found = []
    absent = []

    for row in range(len(specs)):
        table_name = specs[row][0]
        arm = specs[row][1]
        label = specs[row][2]
        group = specs[row][3]

        if table_name not in tables:
            absent.append(arm)
            continue

        table = tables[table_name]
        part = table[table["arm"] == arm]
        if len(part) == 0:
            absent.append(arm)
            continue

        scores = part["test_map"].to_numpy()
        mean = float(scores.mean())
        found.append((mean, label, group, scores))

    found.sort(key=sort_key)
    return found, absent


# Sorts on the mean alone. A plain sort would compare the numpy
# arrays when two means tie, which raises.
def sort_key(item):
    return item[0]


def draw_panel(axes, rows, title, show_xlabel):
    axes.set_facecolor(SURFACE)
    positions = list(range(len(rows)))

    for index in range(len(rows)):
        mean = rows[index][0]
        group = rows[index][2]
        axes.barh(positions[index], mean, height=0.56,
                  color=COLOURS[group], zorder=2)

    for index in range(len(rows)):
        scores = rows[index][3]
        offsets = []
        for point in range(len(scores)):
            offsets.append(positions[index])
        axes.scatter(scores, offsets, s=22, color="#ffffff",
                     edgecolors=TEXT_SECONDARY, linewidths=0.9,
                     alpha=0.9, zorder=4)

    # Value labels sit in their own column to the right of every dot,
    # not at the end of each bar. At the bar end they collide with the
    # per fold dots, which spread well past the mean.
    for index in range(len(rows)):
        mean = rows[index][0]
        axes.text(LABEL_COLUMN, positions[index], "%.3f" % mean,
                  va="center", ha="right", fontsize=10,
                  color=TEXT_PRIMARY, zorder=5)

    axes.axvline(RANDOM_MAP, color=TEXT_SECONDARY, linewidth=1.0,
                 linestyle=":", zorder=1)
    axes.axvline(DEORPHANN_MAP, color=TEXT_SECONDARY, linewidth=1.0,
                 linestyle="--", zorder=1)

    top = len(rows) - 0.35
    axes.text(RANDOM_MAP + 0.006, top, "random 0.021", fontsize=9,
              color=TEXT_SECONDARY, va="bottom", ha="left")
    axes.text(DEORPHANN_MAP - 0.006, top, "DeorphaNN published 0.45",
              fontsize=9, color=TEXT_SECONDARY, va="bottom", ha="right")

    labels = []
    for index in range(len(rows)):
        labels.append(rows[index][1])

    axes.set_yticks(positions)
    axes.set_yticklabels(labels, fontsize=10, color=TEXT_PRIMARY)

    axes.set_xlim(0, PLOT_LIMIT)
    axes.set_ylim(-0.7, len(rows) - 0.1)
    axes.set_title(title, fontsize=12, color=TEXT_PRIMARY,
                   loc="left", pad=22)

    if show_xlabel:
        axes.set_xlabel("mean per-receptor average precision",
                        fontsize=10, color=TEXT_SECONDARY)

    axes.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    axes.yaxis.grid(False)
    axes.set_axisbelow(True)
    axes.spines["top"].set_visible(False)
    axes.spines["right"].set_visible(False)
    axes.spines["left"].set_color(GRID)
    axes.spines["bottom"].set_color(GRID)
    axes.tick_params(axis="x", colors=TEXT_SECONDARY, length=0)
    axes.tick_params(axis="y", length=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", default=".",
                        help="folder holding the result csv files")
    parser.add_argument("--out", default="experiments",
                        help="output basename")
    args = parser.parse_args()

    specs = PANEL_ONE + PANEL_TWO
    tables, missing = load_tables(specs, args.folder)

    one, absent_one = collect(PANEL_ONE, tables)
    two, absent_two = collect(PANEL_TWO, tables)

    if len(one) == 0 and len(two) == 0:
        print("no arms found, check --folder")
        return

    panels = []
    if len(one) > 0:
        panels.append((one, PANEL_ONE_TITLE))
    if len(two) > 0:
        panels.append((two, PANEL_TWO_TITLE))

    heights = []
    for index in range(len(panels)):
        heights.append(len(panels[index][0]))

    total = 1.1 + 0.52 * sum(heights) + 0.9 * len(panels)
    figure, axes_list = plt.subplots(
        len(panels), 1, figsize=(11.0, total),
        gridspec_kw={"height_ratios": heights})
    figure.patch.set_facecolor(SURFACE)

    if len(panels) == 1:
        axes_list = [axes_list]

    for index in range(len(panels)):
        rows = panels[index][0]
        title = panels[index][1]
        last = index == len(panels) - 1
        draw_panel(axes_list[index], rows, title, last)

    # Three colours are on screen, so identity never rests on colour
    # alone. Every bar also carries its own named y tick, and the
    # controls say so in their labels.
    handles = []
    handles.append(plt.Rectangle((0, 0), 1, 1, color=GROUP_STRUCTURE))
    handles.append(plt.Rectangle((0, 0), 1, 1, color=GROUP_LANGUAGE))
    handles.append(plt.Rectangle((0, 0), 1, 1, color=GROUP_CONTROL))
    names = [
        "AlphaFold features only",
        "Protein language model in the features",
        "Controls (expected at chance)",
    ]
    # The legend sits under the whole figure rather than inside a
    # panel. Inside a panel it lands on top of the value column
    # whenever that panel is short.
    legend = figure.legend(handles, names, loc="lower center",
                           frameon=False, fontsize=9, ncol=3,
                           bbox_to_anchor=(0.5, 0.0))
    for text in legend.get_texts():
        text.set_color(TEXT_SECONDARY)

    figure.tight_layout(rect=(0, 0.035, 1, 1))

    svg_path = args.out + ".svg"
    png_path = args.out + ".png"
    figure.savefig(svg_path, format="svg", facecolor=SURFACE)
    figure.savefig(png_path, format="png", dpi=200, facecolor=SURFACE)

    print("panel 1 arms  : " + str(len(one)))
    print("panel 2 arms  : " + str(len(two)))
    if len(missing) > 0:
        print("tables missing: " + ", ".join(missing))
    skipped = absent_one + absent_two
    if len(skipped) > 0:
        print("arms skipped  : " + ", ".join(skipped))
    print("wrote         : " + svg_path)
    print("wrote         : " + png_path)


if __name__ == "__main__":
    main()
