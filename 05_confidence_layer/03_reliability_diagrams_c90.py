#!/usr/bin/env python3
"""
Step 3 - Reliability diagrams of the confidence layer and class-specific C90 thresholds.

Manuscript : Section 2.5 / Results 3.4
             figures/UA_vs_CL_7years.png    Fig. 9  (fig:ECE_7y)    0.01 bins, per year
             figures/UA_vs_CL_allyears.png  Fig. 10 (fig:ECE_allyears) 0.05 bins, 2017-2023 pooled, C90
             Table 4 (tab:confidence_90)    config.C90_CSV_V2
Source     : code/HRL/ConfLayer_overall_graphs.ipynb, cells 0-13 (2026-09-11). The notebook
             wrote confidence_at_90_accuracy.csv in code/HRL/.

Inputs     : config.CL_ACCURACY_FEATHER_V2 (step 2 v2, all tiles and years)
Outputs    : the two figures, in config.CL_FIG_DIR_V2 (draft) or, with --final, at the
             manuscript paths (config.FIG); config.C90_CSV_V2

User's accuracy per bin = tp / est_pixels (step 2 v2 counts every mapped pixel).
Pooled bins of 0.05; confidence 1.00 is included in the 0.95-1.00 bin.
C90: lowest confidence above which the bin-wise UA of the pooled curve
stays >= 0.9: scanning from the highest bin downwards, bins with UA >= 0.9 are passed until the
first bin below 0.9; C90 is interpolated linearly between the centres of that bin and the bin
above it. NaN if the highest bin is already below 0.9; 0 if every bin reaches 0.9. Bins without
mapped pixels are ignored.
For each class, the UA of all mapped pixels with confidence >= C90 (0.01 resolution, all years)
and their share of the mapped pixels of the class are also reported (ua_retained,
share_retained), to check the statement that filtering at C90 gives at least 90 % UA.
Temporary grassland (4100) is excluded; 4200 carries the GRA confidence.

Usage      : python 03_reliability_diagrams_c90.py            # draft figures
             python 03_reliability_diagrams_c90.py --final    # manuscript figures
"""

import argparse
import sys
from glob import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config  # noqa: E402

BIG_BIN = 5  # pooled bins of 0.05
TO_PLOT = "precis"  # user's accuracy
CTY_LIST = [1110, 1120, 1130, 1140, 1150, 1210, 1220, 1310, 1320, 1410, 1420, 1430, 1440,
            2100, 2200, 2310, 2320, 3100, 3200, 4100, 4200]
CTY_NAME = {  # class names as in Table 4 (sentence case)
    1110: "Wheat", 1120: "Barley", 1130: "Maize", 1140: "Rice", 1150: "Other cereals",
    1210: "Fresh vegetables", 1220: "Dry pulses", 1310: "Potatoes", 1320: "Sugar beet",
    1410: "Sunflower", 1420: "Soybeans", 1430: "Rapeseed", 1440: "Flax, cotton and hemp", 2100: "Grapes",
    2200: "Olives", 2310: "Fruit", 2320: "Nuts", 3100: "Unclassified arable crop",
    3200: "Unclassified permanent crop", 4100: "Temporary grassland", 4200: "Permanent grassland",
    0: "No data",
}
CROPS = [c for c in CTY_LIST if c != 4100]  # no confidence for temporary grassland


def process_file(path):
    year = int(Path(path).name.split("_")[2])
    df = pd.read_feather(path).drop(columns=["grid_id"]).astype("int64")  # uint32 counts would overflow when pooled
    df = df.groupby(["crop_code", "confidence"]).sum().reset_index()
    df["year"] = year
    return df


def add_scores(df):
    df["recall"] = df.tp / df.ref_pixels
    df["precis"] = df.tp / df.est_pixels
    df["f1"] = 2 * df["precis"] * df["recall"] / (df["precis"] + df["recall"])
    return df


def c90_threshold(x, y, threshold=0.9):
    """Lowest x above which y stays >= threshold (bins sorted by x, NaN bins ignored)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(y) == 0 or y[-1] < threshold:
        return np.nan  # UA below the threshold already in the highest bin
    for i in range(len(y) - 2, -1, -1):
        if y[i] < threshold:  # first bin below the threshold, bin i + 1 is >= threshold
            x1, x2, y1, y2 = x[i], x[i + 1], y[i], y[i + 1]
            return x1 + (threshold - y1) * (x2 - x1) / (y2 - y1)
    return 0.0  # every bin reaches the threshold


def retained_accuracy(df, c90):
    """UA and share of the mapped pixels kept when filtering one class at confidence >= c90."""
    if not np.isfinite(c90):
        return np.nan, np.nan
    kept = df[df.confidence / 100.0 >= c90]
    return kept.tp.sum() / kept.est_pixels.sum(), kept.est_pixels.sum() / df.est_pixels.sum()


def panel_axes(fig, outer_gs, idx):
    r, c = divmod(idx, 4)
    inner_gs = outer_gs[r, c].subgridspec(2, 1, height_ratios=[4, 1], hspace=0.0)
    ax = fig.add_subplot(inner_gs[0])
    ax_dist = fig.add_subplot(inner_gs[1], sharex=ax)
    return ax, ax_dist


def format_panel(ax, ax_dist, title):
    ax.set_title(title, fontsize=10)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, which="major", linestyle="--", linewidth=0.5, alpha=0.7)
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.tick_params(axis="x", labelbottom=False)
    for side in ("top", "left", "right"):
        ax_dist.spines[side].set_visible(False)
    ax_dist.set_ylim(0, 1.2)
    ax_dist.set_yticks([])
    ax_dist.set_xticks(np.arange(0, 1.01, 0.2))


def hide_unused(fig, outer_gs, n_used):
    for idx in range(n_used, 20):
        r, c = divmod(idx, 4)
        inner_gs = outer_gs[r, c].subgridspec(2, 1, height_ratios=[4, 1])
        fig.add_subplot(inner_gs[0]).set_visible(False)
        fig.add_subplot(inner_gs[1]).set_visible(False)


def distribution(counts):
    hist = counts.copy()
    if len(hist) and hist.max() > 0:
        hist = hist / hist.max()
    return hist


def figure_per_year(df, years, output):
    fig = plt.figure(figsize=(12, 12), constrained_layout=True)
    outer_gs = fig.add_gridspec(5, 4)
    year_colors = {year: plt.cm.tab10(i) for i, year in enumerate(years)}
    for idx, cty in enumerate(CROPS):
        ax, ax_dist = panel_axes(fig, outer_gs, idx)
        for year in years:
            dum = df[(df.crop_code == cty) & (df.year == year)]
            conf = dum.confidence.to_numpy() / 100.0
            ax.plot(conf, dum[TO_PLOT].to_numpy(), ".", color=year_colors[year], markersize=3, zorder=2)
            hist = distribution(dum.est_pixels.to_numpy())
            ax_dist.fill_between(conf, 0, hist, color=year_colors[year], alpha=0.10, linewidth=0)
            ax_dist.plot(conf, hist, color=year_colors[year], linewidth=1, alpha=1)
        format_panel(ax, ax_dist, f"({chr(97 + idx)}) {CTY_NAME[cty]}")
    hide_unused(fig, outer_gs, len(CROPS))
    handles = [plt.Line2D([], [], linestyle="-", color=year_colors[y], label=str(y)) for y in years]
    fig.legend(handles=handles, title="Year", loc="upper right")
    fig.supxlabel("Confidence Layer")
    fig.supylabel("User's accuracy")
    fig.savefig(output, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output}")


def figure_pooled(df_allyear, df, output):
    fig = plt.figure(figsize=(12, 12), constrained_layout=True)
    outer_gs = fig.add_gridspec(5, 4)
    results = []
    for idx, cty in enumerate(CROPS):
        ax, ax_dist = panel_axes(fig, outer_gs, idx)
        dum = df_allyear[df_allyear.crop_code == cty].sort_values("confidence_bigbin")
        conf = dum.confidence_bigbin.to_numpy() / 100.0
        acc = dum[TO_PLOT].to_numpy()
        conf90 = c90_threshold(conf, acc, threshold=0.9)
        ua_kept, share_kept = retained_accuracy(df[df.crop_code == cty], conf90)
        results.append({"crop_code": cty, "crop_name": CTY_NAME[cty], "conf_at_90acc": conf90,
                        "ua_retained": ua_kept, "share_retained": share_kept})

        ax.plot(conf, acc, ".-", color="k", markersize=3, zorder=2)
        if np.isfinite(conf90):
            ax.axvline(conf90, color="red", linestyle="--", linewidth=1, alpha=0.8, zorder=1)
            ax.plot(conf90, 0.9, "ro", markersize=4, zorder=3)
        hist = distribution(dum.est_pixels.to_numpy())
        ax_dist.fill_between(conf, 0, hist, color="k", alpha=0.10, linewidth=0)
        ax_dist.plot(conf, hist, color="k", linewidth=1)
        c90_label = f"C90={conf90:.3f}" if np.isfinite(conf90) else "C90=NA"
        format_panel(ax, ax_dist, f"({chr(97 + idx)}) {CTY_NAME[cty]}\n{c90_label}")
    hide_unused(fig, outer_gs, len(CROPS))
    fig.supxlabel("Confidence Layer")
    fig.supylabel("User's accuracy")
    fig.savefig(output, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output}")
    return pd.DataFrame(results).sort_values("conf_at_90acc")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true", help="write the figures to the manuscript paths")
    args = parser.parse_args()
    if args.final:
        out_years, out_pooled = config.FIG["ua_vs_cl_years"], config.FIG["ua_vs_cl_pooled"]
    else:
        out_years = config.CL_FIG_DIR_V2 / config.FIG["ua_vs_cl_years"].name
        out_pooled = config.CL_FIG_DIR_V2 / config.FIG["ua_vs_cl_pooled"].name
    config.ensure_dir(Path(out_years).parent)

    files = glob(str(config.CL_ACCURACY_DIR_V2 / "OA_*_by_grid_crop_confidence.feather"))
    df = pd.concat(Parallel(n_jobs=30)(delayed(process_file)(f) for f in files), ignore_index=True)
    df = add_scores(df.groupby(["crop_code", "confidence", "year"]).sum().reset_index())

    df_allyear = df.copy()
    # confidence 100 belongs to the 95-100 bin
    df_allyear["confidence_bigbin"] = (np.minimum(df_allyear["confidence"], 99) // BIG_BIN) * BIG_BIN + BIG_BIN / 2
    df_allyear = add_scores(
        df_allyear[["crop_code", "tp", "confidence_bigbin", "ref_pixels", "est_pixels"]]
        .groupby(["crop_code", "confidence_bigbin"]).sum().reset_index()
    )

    figure_per_year(df, config.YEARS, out_years)
    c90 = figure_pooled(df_allyear, df, out_pooled)
    print(c90.round(3).to_string(index=False))
    c90.to_csv(config.C90_CSV_V2, index=False)
    print(f"Saved: {config.C90_CSV_V2}")


if __name__ == "__main__":
    main()
