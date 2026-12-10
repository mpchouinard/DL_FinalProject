# Turns a per fold results csv into markdown ready for the report.
#
#     python scripts/report_table.py --table pairfeat_final_9seeds.csv
#
# Writes results_<name>.md next to the table and prints the same thing.
# Two blocks come out. A summary row per arm, and the paired tests
# across the ten folds.
#
# Why a script and not copy and paste. The numbers in the report have
# to match the numbers in the csv, and retyping twenty of them by hand
# is how a report ends up claiming 0.422 when the run said 0.420.

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.getcwd())

from src.pair_feature_model import MODES, PairFeatureModel

RANDOM_MAP = 0.0211
DEORPHANN_MAP = 0.45

# Two tailed t at 9 degrees of freedom, which is ten folds.
T_CRITICAL = 2.26

# Plain names, so the report does not have to explain the code names.
LABELS = {
    "nodefeat": "Node + edge features",
    "confall": "Node + edge + confidence",
    "edgeattn": "Edge features, attention pool",
    "nodesonly": "Node features only",
    "edgesonly": "Edge features only",
    "pairfeat": "Edge features + ESM-2",
    "open": "ESM-2 only (prior best)",
    "confonly": "AlphaFold confidence only",
    "shuffled": "Control: shuffled features",
    "edgecount": "Control: edge count only",
}

# Which pairs to test, most important first.
COMPARISONS = (
    ("edgesonly", "open"),
    ("edgecount", "edgesonly"),
    ("shuffled", "edgesonly"),
    ("confonly", "edgesonly"),
    ("confonly", "open"),
    ("nodefeat", "edgesonly"),
    ("confall", "nodefeat"),
    ("edgeattn", "edgesonly"),
    ("pairfeat", "edgesonly"),
    ("nodesonly", "edgesonly"),
)


def label_for(arm):
    if arm in LABELS:
        return LABELS[arm]
    return arm


def parameter_count(arm):
    if arm not in MODES:
        return 0
    model = PairFeatureModel(mode=arm)
    total = 0
    for name in model.state_dict():
        total = total + model.state_dict()[name].numel()
    return total


# One paired t test across the folds. Returns a markdown row, or None
# when either arm is absent from this run.
def compare_row(wide, left, right):
    if left not in wide.columns:
        return None
    if right not in wide.columns:
        return None

    differences = (wide[left] - wide[right]).to_numpy()
    t_value, p_value = stats.ttest_rel(wide[left], wide[right])

    wins = 0
    for value in differences:
        if value > 0:
            wins = wins + 1

    spread = differences.std(ddof=1)
    detectable = T_CRITICAL * spread / np.sqrt(len(differences))

    # A delta smaller than what the design could detect is not a
    # result, however tempting the sign is. Say so in the table
    # instead of leaving the reader to work it out.
    verdict = "not detectable"
    if abs(differences.mean()) >= detectable:
        if p_value < 0.05:
            verdict = "significant"
        else:
            verdict = "borderline"

    return ("| %s vs %s | %+.4f | %+.2f | %.3f | %d/%d | %.4f | %s |"
            % (left, right, differences.mean(), t_value, p_value,
               wins, len(differences), detectable, verdict))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", required=True,
                        help="per fold csv written by compare_pairfeat.py")
    parser.add_argument("--out", default=None,
                        help="output markdown, default results_<name>.md")
    args = parser.parse_args()

    table = pd.read_csv(args.table)

    output_path = args.out
    if output_path is None:
        stem = os.path.splitext(os.path.basename(args.table))[0]
        output_path = "results_" + stem + ".md"

    has_ensemble = "ens_map" in table.columns

    means = table.groupby("arm")["test_map"].mean()
    means = means.sort_values(ascending=False)
    arms = list(means.index)

    lines = []
    lines.append("# Results: " + os.path.basename(args.table))
    lines.append("")
    lines.append("Family held out 10 fold cross validation over all "
                 + "22035 receptor peptide pairs.")
    lines.append("Every fold's test set is disjoint and together they "
                 + "cover the dataset exactly once.")
    lines.append("")

    seeds = ""
    if "test_map_sd" in table.columns:
        seeds = " Seeds per fold are averaged within each fold first."
    lines.append("mAP is the mean per receptor average precision."
                 + seeds)
    lines.append("")

    header = "| Arm | mAP | sd | AUROC | Parameters |"
    divider = "|---|---|---|---|---|"
    if has_ensemble:
        header = "| Arm | mAP | sd | Ensembled mAP | AUROC | Parameters |"
        divider = "|---|---|---|---|---|---|"

    lines.append(header)
    lines.append(divider)

    for arm in arms:
        part = table[table["arm"] == arm]
        count = parameter_count(arm)

        if has_ensemble:
            lines.append("| %s | %.4f | %.4f | %.4f | %.4f | %s |"
                         % (label_for(arm), part["test_map"].mean(),
                            part["test_map"].std(),
                            part["ens_map"].mean(),
                            part["test_auroc"].mean(),
                            format(count, ",")))
        else:
            lines.append("| %s | %.4f | %.4f | %.4f | %s |"
                         % (label_for(arm), part["test_map"].mean(),
                            part["test_map"].std(),
                            part["test_auroc"].mean(),
                            format(count, ",")))

    filler = ""
    if has_ensemble:
        filler = " |"

    lines.append("| Random baseline | %.4f | | |%s |"
                 % (RANDOM_MAP, filler))
    lines.append("| DeorphaNN (published) | %.4f | | |%s |"
                 % (DEORPHANN_MAP, filler))
    lines.append("")

    if has_ensemble:
        lines.append("Ensembled mAP averages the seeds' predicted "
                     + "probabilities and scores once, rather than "
                     + "averaging each seed's own score. DeorphaNN "
                     + "reports a ten model ensemble, so that column "
                     + "is the like for like comparison.")
        lines.append("")

    lines.append("## Paired tests across the folds")
    lines.append("")
    lines.append("Each fold contributes one paired difference, so n is "
                 + "10 and there are 9 degrees of freedom.")
    lines.append("The detectable column is the smallest difference this "
                 + "design could have found at that spread.")
    lines.append("")
    lines.append("| Comparison | Delta | t | p | Folds won | Detectable | Verdict |")
    lines.append("|---|---|---|---|---|---|---|")

    wide = table.pivot(index="fold", columns="arm", values="test_map")
    for pairing in COMPARISONS:
        row = compare_row(wide, pairing[0], pairing[1])
        if row is not None:
            lines.append(row)
    lines.append("")

    if has_ensemble:
        lines.append("## Paired tests, ensembled")
        lines.append("")
        lines.append("| Comparison | Delta | t | p | Folds won | Detectable | Verdict |")
        lines.append("|---|---|---|---|---|---|---|")
        wide_ens = table.pivot(index="fold", columns="arm", values="ens_map")
        for pairing in COMPARISONS:
            row = compare_row(wide_ens, pairing[0], pairing[1])
            if row is not None:
                lines.append(row)
        lines.append("")

    lines.append("## Per fold test mAP")
    lines.append("")
    lines.append("```")
    lines.append(wide.round(4).to_string())
    lines.append("```")
    lines.append("")

    text = "\n".join(lines)
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.write("\n")

    print(text)
    print()
    print("wrote " + output_path)


if __name__ == "__main__":
    main()
