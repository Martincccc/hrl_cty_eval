#!/usr/bin/env python3
"""
Step 4 - Annual class-specific F1, overall accuracy and weighted F1 (2017-2023).

Manuscript : Results 3.2, Fig. 4 (fig:f1temporal) -> figures/crop_f1_by_year.png
Source     : code/HRL/Plot_Temporal_Score_Eval_HRL_GSA.py (2026-07-28)

Inputs     : config.CM_FIG_DIR/CM.All.Full.full.EurocropsV2<year>.notrainingset.csv (step 3)
Output     : config.FIG["f1_by_year"]

Usage      : python 04_f1_by_year_figure.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config  # noqa: E402


def read_scores(year):
    df = pd.read_csv(config.CM_FIG_DIR / f"CM.All.Full.full.EurocropsV2{year}.notrainingset.csv")
    df["F1-score"] = pd.to_numeric(df["F1-score"], errors="coerce")
    crops = df[df["F1-score"].notna()][["Crop", "F1-score"]]
    # summary metrics are stored in the "Area ref" column
    summary = pd.DataFrame(
        {
            "Crop": ["Overall Accuracy", "Weighted F1"],
            "F1-score": [
                float(df.loc[df["Crop"] == "Overall Accuracy", "Area ref"].iloc[0]),
                float(df.loc[df["Crop"] == "Weighted F1", "Area ref"].iloc[0]),
            ],
        }
    )
    return pd.concat([crops, summary], ignore_index=True).rename(columns={"F1-score": str(year)})


def main():
    years = config.YEARS
    scores = read_scores(years[0])
    for year in years[1:]:
        scores = scores.merge(read_scores(year), on="Crop")

    plt.rcParams.update(
        {"font.size": 8, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8}
    )
    fig, ax = plt.subplots(figsize=(6.7, 3.8))  # A4-friendly width (~17 cm)
    x = np.arange(len(scores))
    n_years = len(years)
    width = 0.10
    colors = plt.cm.viridis(np.linspace(0.12, 0.92, n_years))

    for i, year in enumerate(years):
        offset = (i - (n_years - 1) / 2) * width
        ax.bar(x + offset, scores[str(year)], width=width, color=colors[i],
               edgecolor="black", linewidth=0.2, label=str(year))

    ax.set_ylabel("Scores (%)")
    ax.set_ylim(0, 100)
    labels = []
    for crop in scores["Crop"]:
        if crop == "Overall Accuracy":
            labels.append(r"$\bf{Overall}\ \bf{Accuracy}$")
        elif crop == "Weighted F1":
            labels.append(r"$\bf{Weighted}\ \bf{F1}$")
        else:
            labels.append(f"{crop} F1")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=60, ha="right")
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(ncol=7, loc="upper left", bbox_to_anchor=(0.0, -0.35), frameon=False,
              borderaxespad=0, columnspacing=1.2, handlelength=1.5)
    ax.margins(x=0.01)
    plt.subplots_adjust(left=0.08, right=0.995, top=0.98, bottom=0.30)

    config.ensure_dir(config.FIGURES_DIR)
    plt.savefig(config.FIG["f1_by_year"], dpi=300)
    print(f"Saved: {config.FIG['f1_by_year']}")


if __name__ == "__main__":
    main()
