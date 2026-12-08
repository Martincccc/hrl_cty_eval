#!/usr/bin/env python3
"""
Step 2 - Comparison of CTYGRA crop areas with Eurostat (AGRIPROD) statistics.

Manuscript : Section 2.4 / Results 3.3 / Discussion Table 8 (CTYGRA column)
             figures/crop_comparison_1.png   Fig. 5 (fig:estat_comp1)
             figures/crop_comparison_2.png   Fig. 6 (fig:estat_comp2)
             figures/R2maps_all_crops.png    Fig. 7 (fig:estat_r2_map)
             figures/rrmse_heatmaps.png      Fig. 8 (fig:estat_rrmse_table)
Source     : code/HRL/comp_hrl_estat.ipynb (cells 1-2, 4, 7, 12, 16, 22, 27, 34, 35, 48).
             The notebook was modified after the manuscript figures were produced (Aug. 2026):
             it now works on the confidence-filtered product (CTYGRATH, "pixel_th") and maps a
             "Precision" index. This script restores the manuscript version: unfiltered CTYGRA
             areas ("pixel"), the file names of the manuscript, and the R2 maps rebuilt from the
             code left commented in the notebook.

Inputs     : config.NUTS_ZONAL_TABLE    CTYGRA pixels per NUTS region and class (step 1)
             config.EUROSTAT_APRO_CSV   Eurostat apro_cpshr extract (MAR_THS_HA / AR_THS_HA)
             config.EUROSTAT_GUIDE_CSV  CTY <-> AGRIPROD cross-walk, area variable and NUTS
                                        level per crop and country (Tables S2, S3)
             config.NUTS2021_GEOJSON    GISCO NUTS 2021 polygons (R2 maps)
Outputs    : the four figures above (config.FIG)
             config.EUROSTAT_PAIRS_CSV  paired CTYGRA / Eurostat areas (kha) per unit and year
             config.EUROSTAT_STATS_CSV  pooled N, RMSE, bias, R2 per class (Figs. 5-6, Table 8)
             RRMSE tables next to EUROSTAT_STATS_CSV (Fig. 8)

Usage      : python 02_compare_eurostat.py                # all figures
             python 02_compare_eurostat.py rrmse          # only some (scatter, r2maps, rrmse)
"""

import sys
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from scipy.stats import pearsonr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config  # noqa: E402

PLOTCOL = "pixel"  # CTYGRA area (kha); the notebook later switched to "pixel_th"
SCATTER_CROPS = [
    "Wheat", "Barley", "Maize", "Rice", "Dry Pulses", "Potatoes", "Sugar Beet", "Sunflower",
    "Soybeans", "Rapeseed", "Flax, cotton and hemp", "Fresh Vegetables", "Grapes", "Olives",
    "Fruits and nuts", "Temporary grassland", "Permanent grassland", "Arable crop", "Permanent crop",
]
R2_MAP_CROPS = [
    "Wheat", "Barley", "Maize", "Rice", "Dry Pulses", "Potatoes", "Sugar Beet", "Soybeans",
    "Sunflower", "Rapeseed", "Olives",
]
# Row labels of the RRMSE heat maps. They are matched to the class names of the guide case-insensitively
# ("Dry pulses" -> "Dry Pulses"); the manuscript version matched them exactly, which left the dry pulses,
# sugar beet and fresh vegetables rows empty.
RRMSE_CROPS = [
    "Wheat", "Barley", "Maize", "Rice", "Dry pulses", "Potatoes", "Sugar beet", "Sunflower",
    "Soybeans", "Rapeseed", "Flax, cotton and hemp", "Fresh vegetables", "Grapes", "Olives",
    "Fruits and nuts", "Temporary grassland", "Permanent grassland", "Arable crop", "Permanent crop",
]
MAP_XLIM = [2620000.0, 7300000.0]
MAP_YLIM = [1500000.0, 4900000.0]


# =============================================================================
# Data preparation
# =============================================================================
def load_eurostat():
    """Eurostat apro_cpshr extract (notebook cells 4 and 22)."""
    df_raw = pd.read_csv(config.EUROSTAT_APRO_CSV).dropna(how="all")
    df_raw = df_raw[["crops", "Crops", "strucpro", "geo", "Geopolitical entity (reporting)",
                     "TIME_PERIOD", "OBS_VALUE", "OBS_FLAG"]]
    df_raw["nlevel"] = df_raw["geo"].str.len() - 2
    df_raw["n1"] = df_raw["geo"].str[:3]
    df_raw["n0"] = df_raw["geo"].str[:2]
    df_raw = df_raw[df_raw.OBS_VALUE > 0]

    # One record per crop, variable, region and year at NUTS 0, 1 and 2. (The notebook's
    # "spatial gap filling" did not aggregate NUTS 2 values to upper levels: values are used
    # only where reported at the level requested by the guide.)
    keys = ["crops", "Crops", "strucpro", "geo", "TIME_PERIOD"]
    by_level = pd.concat(
        (
            df_raw[df_raw.nlevel == 0].groupby(keys + ["n0"]).max().reset_index(),
            df_raw[df_raw.nlevel == 1].groupby(keys + ["n1", "n0"]).max().reset_index(),
            df_raw[df_raw.nlevel == 2],
        )
    )
    return by_level[by_level.OBS_VALUE > 0]


def load_hrl():
    """CTYGRA area (kha) per NUTS region, class and year (notebook cells 12 and 16)."""
    parts = []
    for year in config.YEARS:
        df = pd.read_csv(config.NUTS_ZONAL_TABLE.format(year=year))
        df.columns = df.columns.str.lower()
        df = df.loc[:, ["nuts_id"] + [c for c in df.columns if c != "nuts_id"]].copy()
        df = df.drop(
            columns=["levl_code", "cntr_code", "name_latn", "nuts_name", "mount_type", "urbn_type",
                     "coast_type", "name_engl", "name_fren", "iso3_code", "svrg_un", "capt",
                     "eu_stat", "efta_stat", "cc_stat", "name_germ"],
            errors="ignore",
        )
        df.columns = df.columns.astype(str).str.replace("_", "", regex=False)
        df = df.melt(id_vars="nutsid", var_name="cropcode", value_name="pixel")
        df["cropcode"] = df["cropcode"].astype(int)
        df = df[df.pixel > 0]
        df = df[(df.cropcode > 1000) | (df.cropcode < -1000)]  # negative = below C90 in CTYGRATH tables
        df["n0"] = df["nutsid"].str[:2]
        df["n1"] = df["nutsid"].str[:3]
        df["n2"] = df["nutsid"].str[:4]
        df["year"] = year
        df = df[~df.n0.isin(["UA", "UK"])]
        df.pixel /= 100000  # 10 m pixels -> kha
        parts.append(df)
    df_hrl = pd.concat(parts)
    df_hrl.cropcode = np.abs(df_hrl.cropcode)
    return df_hrl.groupby(["nutsid", "cropcode", "n0", "n1", "n2", "year"]).sum().reset_index()


def build_pairs(df_estat, df_hrl, guide):
    """Paired Eurostat / CTYGRA areas per class, reporting unit and year (notebook cell 27)."""
    countries = guide.columns[guide.columns.get_loc("stat_type") + 1:]  # country columns follow `stat_type`
    pairs = []
    for i, row in guide.iterrows():
        crop = row["Name"]
        if pd.isna(crop):
            continue
        estat_codes = row["apro"].split("+")
        cty_codes = [int(c) for c in row["Code"].split("+")]
        for country in countries:
            if pd.isna(guide.loc[i, country]):
                continue
            level = int(guide.loc[i, country])
            df = df_estat[
                (df_estat.n0 == country)
                & df_estat.crops.isin(estat_codes)
                & (df_estat.nlevel == level)
                & (df_estat.strucpro == row.stat_type)
            ]
            df = df[["geo", "TIME_PERIOD", "OBS_VALUE"]].groupby(["geo", "TIME_PERIOD"]).sum().reset_index()
            df = df.rename(columns={"TIME_PERIOD": "year"})
            hrl = df_hrl.loc[
                df_hrl.cropcode.isin(cty_codes + [-c for c in cty_codes]) & (df_hrl.n0 == country),
                ["year", "pixel", f"n{level}"],
            ]
            hrl.columns = ["year", "pixel", "geo"]
            hrl = hrl.groupby(["year", "geo"]).sum().reset_index()
            df = df.merge(hrl, on=["year", "geo"])
            df["crop"] = crop
            pairs.append(df)
    df = pd.concat(pairs)
    df["country"] = df["geo"].astype(str).str[:2].str.upper()
    return df


# =============================================================================
# Figures 5-6: scatter plots
# =============================================================================
def pooled_stats(d):
    d_stats = d[[PLOTCOL, "OBS_VALUE"]].dropna()
    x = d_stats["OBS_VALUE"].to_numpy()  # ESTAT
    y = d_stats[PLOTCOL].to_numpy()  # CTYGRA
    n = len(d_stats)
    if n == 0:
        return d_stats, n, np.nan, np.nan, np.nan
    rmse = np.sqrt(np.mean((y - x) ** 2))
    bias = np.mean(y - x)  # CTYGRA - ESTAT
    # Coefficient of determination = squared Pearson correlation, as in the within-unit maps and the literature
    # values of Table 8. (The manuscript version used sklearn r2_score(y_true=CTYGRA, y_pred=ESTAT), i.e.
    # agreement with the 1:1 line with CTYGRA as reference.)
    r2 = pearsonr(x, y).statistic ** 2 if n > 2 and np.ptp(x) > 0 and np.ptp(y) > 0 else np.nan
    return d_stats, n, rmse, bias, r2


def scatter_figures(df):
    countries = sorted(df["country"].dropna().unique())
    colors = plt.cm.tab20(np.linspace(0, 1, 20))[:19]
    markers = ["o", "s"]
    styles = {c: {"color": colors[i % 19], "marker": markers[i // 19]} for i, c in enumerate(countries)}
    configs = [
        {"crops": SCATTER_CROPS[:11], "nrows": 4, "ncols": 3, "output": config.FIG["eurostat_scatter_1"]},
        {"crops": SCATTER_CROPS[11:], "nrows": 3, "ncols": 3, "output": config.FIG["eurostat_scatter_2"]},
    ]
    subplot_size = 3.2
    stats = []
    for cfg in configs:
        crops, nrows, ncols = cfg["crops"], cfg["nrows"], cfg["ncols"]
        fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * subplot_size + 0.8, nrows * subplot_size + 0.8),
                                 constrained_layout=False)
        axes = np.asarray(axes).ravel()
        legend_idx = len(crops)
        legend_ax = axes[legend_idx]
        legend_ax.set_axis_off()

        for ax_idx, ax in enumerate(axes):
            if ax_idx == legend_idx:
                continue
            crop = crops[ax_idx]
            d = df[df["crop"] == crop].copy()
            d_stats, n, rmse, bias, r2 = pooled_stats(d)
            stats.append({"crop": crop, "N": n, "RMSE_kha": rmse, "bias_kha": bias, "R2": r2})

            values = pd.concat([d_stats[PLOTCOL], d_stats["OBS_VALUE"]])
            axis_min, axis_max = values.min(), values.max()
            padding = 0.05 * (axis_max - axis_min)
            if padding == 0:
                padding = 1
            axis_min -= padding
            axis_max += padding

            for country in countries:
                dc = d[d["country"] == country].dropna(subset=[PLOTCOL, "OBS_VALUE"])
                if dc.empty:
                    continue
                ax.scatter(dc["OBS_VALUE"], dc[PLOTCOL], s=18, alpha=0.70, color=styles[country]["color"],
                           marker=styles[country]["marker"], edgecolors="black", linewidths=0.25, rasterized=True)
            ax.plot([axis_min, axis_max], [axis_min, axis_max], linestyle="--", color="black", linewidth=1.1, zorder=0)
            ax.text(0.04, 0.96, f"N = {n:,}\nRMSE = {rmse:.2f}\nBias = {bias:+.2f}\n$R^2$ = {r2:.3f}",
                    transform=ax.transAxes, ha="left", va="top", fontsize=8,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="none", alpha=0.75))
            ax.set_xlim(axis_min, axis_max)
            ax.set_ylim(axis_min, axis_max)
            ax.set_aspect("equal", adjustable="box")
            ax.set_title(crop, fontsize=10)
            ax.set_xlabel("ESTAT (kha)", fontsize=10)
            ax.set_ylabel("HRL CTYGRA (kha)", fontsize=10)
            ax.tick_params(labelsize=8)
            ax.grid(alpha=0.2)

        handles = [
            plt.Line2D([0], [0], marker=styles[c]["marker"], linestyle="", markersize=5.5,
                       markerfacecolor=styles[c]["color"], markeredgecolor="black", markeredgewidth=0.25, label=c)
            for c in countries
        ]
        legend_ax.legend(handles=handles, title="Country", loc="center", frameon=False, fontsize=10,
                         title_fontsize=10, ncol=4, columnspacing=1.0, handletextpad=0.4, handlelength=1.0,
                         borderaxespad=0)
        fig.subplots_adjust(left=0.08, right=0.98, top=0.97, bottom=0.07, wspace=0.25, hspace=0.30)
        fig.savefig(cfg["output"], dpi=600, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"Saved: {cfg['output']}")
    return pd.DataFrame(stats)


# =============================================================================
# Figure 7: within-unit R2 maps (rebuilt from the code commented out in the notebook)
# =============================================================================
def calculate_pearson(group):
    if len(group) < 2:
        return np.nan
    if group["OBS_VALUE"].nunique() < 2 or group[PLOTCOL].nunique() < 2:
        return np.nan
    return pearsonr(group["OBS_VALUE"], group[PLOTCOL]).statistic


def r2_maps(df):
    # NUTS 2021 polygons, all levels (0-3), as in the manuscript figure (the notebook later
    # switched to NUTS 2024 levels 0-2)
    nuts_gdf = gpd.read_file(config.NUTS2021_GEOJSON).set_index("NUTS_ID")[["geometry"]]
    nuts_gdf.index = nuts_gdf.index.str.lower()

    d = df.copy()
    for col in ["year", "OBS_VALUE", PLOTCOL]:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d["geo"] = d["geo"].astype(str).str.strip().str.lower()
    d = d[d["year"].between(2017, 2023)].dropna(subset=["OBS_VALUE", PLOTCOL])

    # NOTE: squared Pearson correlation per reporting unit (<= 7 years)
    r2 = d.groupby(["crop", "geo"]).apply(calculate_pearson).reset_index(name="Pearson_r")
    r2["Pearson_r"] = np.power(r2["Pearson_r"], 2)
    mean_obs = d.groupby(["crop", "geo"])["OBS_VALUE"].mean().reset_index(name="mean_OBS_VALUE")
    r2 = r2.merge(mean_obs, on=["crop", "geo"], how="left")

    plt.rcParams["hatch.linewidth"] = 0.4
    nrows, ncols, fig_width = 4, 3, 12
    fig_height = fig_width * (MAP_YLIM[1] - MAP_YLIM[0]) / (MAP_XLIM[1] - MAP_XLIM[0]) * nrows / ncols
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(fig_width, fig_height),
                             gridspec_kw={"wspace": 0, "hspace": 0})
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0, hspace=0)
    axes = axes.flatten()
    cmap = plt.cm.RdBu
    vmin, vmax = 0, 1
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])

    for ax, crop in zip(axes[:len(R2_MAP_CROPS)], R2_MAP_CROPS):
        data = r2[r2["crop"] == crop].set_index("geo")[["Pearson_r", "mean_OBS_VALUE"]]
        merged = nuts_gdf.merge(data, left_index=True, right_index=True, how="left")
        no_data = merged["Pearson_r"].isna()
        # Units with mean Eurostat area < 10 kha are hatched over their R² value (Sect. 2.4, caption of Fig. 7)
        low_obs = merged["mean_OBS_VALUE"].notna() & (merged["mean_OBS_VALUE"] < 10)
        merged[no_data].plot(ax=ax, color="lightgrey", edgecolor="black", linewidth=0.3)
        merged[~no_data].plot(column="Pearson_r", ax=ax, cmap=cmap, vmin=vmin, vmax=vmax, legend=False,
                              edgecolor="black", linewidth=0.2)
        merged[low_obs].plot(ax=ax, facecolor="none", edgecolor="black", hatch="/////", linewidth=0.0)
        nuts_gdf[[len(idx) == 2 for idx in nuts_gdf.index]].boundary.plot(ax=ax, color="black", linewidth=0.5)
        ax.set_xlim(MAP_XLIM)
        ax.set_ylim(MAP_YLIM)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.8)
            spine.set_color("black")
        ax.text(0.02, 0.94, crop, transform=ax.transAxes, ha="left", va="top", fontsize=10,
                fontweight="semibold", bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=2))

    cbar_ax = axes[-1]
    cbar_ax.axis("off")
    cbar = fig.colorbar(sm, cax=cbar_ax.inset_axes([0.35, 0.1, 0.1, 0.80]), orientation="vertical")
    cbar.set_label(r"$R^2$", fontsize=12)
    cbar.ax.tick_params(labelsize=10)
    plt.savefig(config.FIG["eurostat_r2_maps"], dpi=300, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    print(f"Saved: {config.FIG['eurostat_r2_maps']}")
    return r2


# =============================================================================
# Figure 8: RRMSE heat maps (notebook cell 48)
# =============================================================================
def rrmse_heatmaps(df):
    d = df.copy()
    # Only unit-years where Eurostat or CTYGRA reports at least 10 kha (stated in Sect. 2.4)
    d = d[(d.OBS_VALUE >= 10) | (d.pixel >= 10)]
    label = {c.lower(): c for c in RRMSE_CROPS}
    d["crop"] = d["crop"].map(lambda c: label.get(c.lower(), c))
    country_order = d.groupby("country")["OBS_VALUE"].sum().sort_values(ascending=False).index.tolist()
    d["sq_error"] = (d["pixel"] - d["OBS_VALUE"]) ** 2

    def rrmse(group_cols):
        stats = d.groupby(group_cols).agg(mse=("sq_error", "mean"), obs_mean=("OBS_VALUE", "mean"))
        return np.sqrt(stats["mse"]) / stats["obs_mean"] * 100

    by_country = rrmse(["crop", "country"]).unstack("country")
    by_year = rrmse(["crop", "year"]).unstack("year")
    by_year["All Years"] = rrmse("crop")
    by_country = by_country.reindex(RRMSE_CROPS).reindex(columns=country_order)
    by_year = by_year.reindex(RRMSE_CROPS)

    norm = Normalize(vmin=0, vmax=100)
    cmap = "YlOrRd"
    n_crops = len(RRMSE_CROPS)
    fig = plt.figure(figsize=(18, max(7, n_crops * 0.38)))
    gs = fig.add_gridspec(nrows=1, ncols=3, width_ratios=[by_country.shape[1], by_year.shape[1], 1.5], wspace=0.08)
    ax_country, ax_year, cax = (fig.add_subplot(gs[0, k]) for k in range(3))
    ax_country.imshow(by_country.values, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
    ax_year.imshow(by_year.values, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")

    ax_country.set_yticks(np.arange(n_crops))
    ax_country.set_yticklabels(RRMSE_CROPS)
    ax_year.set_yticks(np.arange(n_crops))
    ax_year.set_yticklabels([])
    ax_country.tick_params(axis="y", length=0, labelsize=10)
    ax_year.tick_params(axis="y", length=0)
    ax_country.set_xticks(np.arange(by_country.shape[1]))
    ax_country.set_xticklabels(country_order, rotation=90, fontsize=8)
    ax_country.tick_params(axis="x", length=0)
    ax_year.set_xticks(np.arange(by_year.shape[1]))
    ax_year.set_xticklabels(by_year.columns, rotation=90, fontsize=9)
    ax_year.tick_params(axis="x", length=0)
    ax_country.set_title("RRMSE by crop and country", fontsize=13, pad=12)
    ax_year.set_title("RRMSE by crop and year", fontsize=13, pad=12)

    for ax, table in [(ax_country, by_country), (ax_year, by_year)]:
        n_rows, n_cols = table.shape
        ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=0.5)
        ax.tick_params(which="minor", bottom=False, left=False)
        for spine in ax.spines.values():
            spine.set_visible(False)

    def fmt(value):
        if not np.isfinite(value):
            return ""
        return ">500" if value > 500 else f"{int(round(value))}"

    for ax, table, size in [(ax_country, by_country, 6.5), (ax_year, by_year, 8)]:
        for i in range(table.shape[0]):
            for j in range(table.shape[1]):
                value = table.iloc[i, j]
                if np.isfinite(value):
                    ax.text(j, i, fmt(value), ha="center", va="center", fontsize=size, color="black")

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("RRMSE (%)", rotation=270, labelpad=18, fontsize=11)
    cbar.set_ticks(list(range(0, 101, 10)))
    cbar.set_ticklabels([str(t) for t in range(0, 101, 10)])
    fig.suptitle("Relative Root Mean Square Error", fontsize=15, y=0.98)
    plt.subplots_adjust(left=0.12, right=0.94, top=0.90, bottom=0.18)
    fig.savefig(config.FIG["eurostat_rrmse"], dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {config.FIG['eurostat_rrmse']}")
    return by_country, by_year


def main():
    guide = pd.read_csv(config.EUROSTAT_GUIDE_CSV)
    df = build_pairs(load_eurostat(), load_hrl(), guide)

    config.ensure_dir(config.FIGURES_DIR)
    config.ensure_dir(config.COMPSTATS_DIR)
    df.to_csv(config.EUROSTAT_PAIRS_CSV, index=False)

    figures = sys.argv[1:] or ["scatter", "r2maps", "rrmse"]
    if "scatter" in figures:
        scatter_figures(df).to_csv(config.EUROSTAT_STATS_CSV, index=False)
    if "r2maps" in figures:
        r2_maps(df)
    if "rrmse" not in figures:
        return
    by_country, by_year = rrmse_heatmaps(df)
    stem = config.EUROSTAT_STATS_CSV.with_name("comp_hrl_estat_rrmse")
    by_country.to_csv(f"{stem}_by_country.csv")
    by_year.to_csv(f"{stem}_by_year.csv")


if __name__ == "__main__":
    main()
