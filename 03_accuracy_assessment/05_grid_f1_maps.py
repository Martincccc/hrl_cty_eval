#!/usr/bin/env python3
"""
Step 5 - Class-specific F1 per 10 km GISCO grid cell, and its inter-annual stability.

Manuscript : Results 3.2 - per-crop panels of Fig. 2 (fig:f1maps), Fig. 3 (fig:f1stability),
             Fig. S2 and Fig. S3 (assembled by 06_combine_f1_maps.py).
Source     : code/HRL/plot_F1_grid.py (2026-07-28), run as `plot_F1_grid.py v11`
             (only the F1 and stability maps are kept; the exploratory confidence-layer maps,
             scatter plots and the Comp_CL_F1.pdf report were dropped).

Inputs     : config.CONFMAT_GRID_CSV (step 2), PostGIS gsa / cropmapping.hcat4_hrl_mapping,
             config.GRID_10K_GEOJSON (10 km grid), config.NUTS2021_GEOJSON (boundaries)
Outputs    : config.F1_GRID_CSV            F1 / precision / recall per cell, crop and year
                                           (year = 0: all years pooled)
             config.F1_GRID_MAP_DIR/f1_map_<crop>_<year>.png
             config.F1_STABILITY_MAP_DIR/f1stabilitymap_<crop>.png

A cell is mapped when it holds >= 1000 reference pixels (10 ha) of the class.
The coefficient of variation is std/mean of the yearly F1 values of the cell, shown for cells with at least
MIN_YEARS_CV valid years.

Usage      : python 05_grid_f1_maps.py              # maps from the existing F1 table
             python 05_grid_f1_maps.py --recompute  # recompute config.F1_GRID_CSV first
             python 05_grid_f1_maps.py --maps f1 --years 0   # only the pooled F1 maps
"""

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as colors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, db  # noqa: E402

# NOTE: the grid F1 was computed from the "allset" matrices, i.e. including
# the parcels used to train the HRL classifier. Kept as run for the manuscript.
CM_SUBSET = "allset"
MIN_REF_PIXELS = 1000
MIN_YEARS_CV = 3  # minimum number of valid years for the F1 coefficient of variation (stability maps)
XLIM = [2620000.0, 5820000.0]
YLIM = [1610000.0, 4810000.0]

SQL_PA_TABLES = """
    SELECT table_name FROM information_schema.columns
    WHERE table_name LIKE '%%_{year}' AND table_schema = 'gsa' AND column_name = 'original_code'
"""


def pa_tables(year):
    return db.get_sql(SQL_PA_TABLES.format(year=year)).table_name.tolist()


def hrl_names(codemapping):
    """{hrl_code (str): hrl_name}, without code 0. Classes sharing a name are merged."""
    names = codemapping[["hrl_code", "hrl_name"]].groupby("hrl_code").first()
    names = names.rename(index={0: "NODATA"})
    names.index = names.index.map(str)
    names = dict(sorted(names.to_dict()["hrl_name"].items()))
    names.pop("NODATA", None)
    return names


def compute_f1_scores(df):
    """Precision, recall and F1 of every crop in every grid cell of the long table (grd_id, ref_crop, est_crop, pixel).

    One row per (grid cell, crop) for all crops present in the table; 0 when undefined.
    """
    crop_names = sorted(set(df["ref_crop"]) | set(df["est_crop"]))
    index = pd.MultiIndex.from_product([sorted(df["grd_id"].unique()), crop_names], names=["grd_id", "crop"])
    tp = df[df.ref_crop == df.est_crop].groupby(["grd_id", "ref_crop"])["pixel"].sum()
    ref_total = df.groupby(["grd_id", "ref_crop"])["pixel"].sum()  # tp + fn
    est_total = df.groupby(["grd_id", "est_crop"])["pixel"].sum()  # tp + fp
    tp, ref_total, est_total = (s.rename_axis(["grd_id", "crop"]).reindex(index, fill_value=0).astype(float)
                                for s in (tp, ref_total, est_total))
    precision = (tp / est_total.where(est_total > 0)).fillna(0)
    recall = (tp / ref_total.where(ref_total > 0)).fillna(0)
    f1 = (2 * precision * recall / (precision + recall).where(precision + recall > 0)).fillna(0)
    return pd.DataFrame({"precision": precision, "recall": recall, "f1_score": f1}).reset_index()


def yearly_pixel_table(year, codemapping, names):
    """Long table (grd_id, ref_crop, est_crop, pixel) for one year, all paying agencies."""
    parts = []
    for table in pa_tables(year):
        nuts = table.split("_")[0]
        parts.append(pd.read_csv(config.CONFMAT_GRID_CSV.format(table=f"{nuts}_{year}", subset=CM_SUBSET)))
    df = pd.concat(parts)
    class_columns = sorted(c for c in df.columns if c.lstrip("-").isdigit() and c in names)
    df = df.groupby(["grd_id", "hcat4_code"])[class_columns].sum().reset_index()

    out = (
        df.merge(codemapping[["hcat4_code", "hrl_code"]], on="hcat4_code")
        .groupby(["grd_id", "hrl_code"])[class_columns]
        .sum()
        .reset_index()
    )
    out["hrl_code"] = out["hrl_code"].astype(str)
    out = out.set_index(["grd_id", "hrl_code"])

    codes = list(names.keys())
    full = pd.DataFrame(columns=codes, index=out.index)
    full.loc[out.index, out.columns] = out
    full = full.fillna(0)
    grid_ids = full.index.get_level_values("grd_id").unique()
    new_index = pd.MultiIndex.from_product([grid_ids, codes], names=["grd_id", "hrl_code"])
    conf_matrix = full.reindex(index=new_index, columns=codes, fill_value=0)
    conf_matrix = conf_matrix.rename(index=names, level="hrl_code").rename(columns=names)

    long = conf_matrix.melt(var_name="est_crop", value_name="pixel", ignore_index=False).reset_index()
    long.columns = ["grd_id", "ref_crop", "est_crop", "pixel"]
    return long


def ref_pixel_count(long):
    """Number of reference pixels per grid cell and crop (the `pixel` column used by the >= 1000 filter)."""
    count = long.groupby(["grd_id", "ref_crop"])["pixel"].sum().reset_index()
    count.columns = ["grd_id", "crop", "pixel"]
    return count


def f1_rows(long, grid_gdf, year):
    f1_df = compute_f1_scores(long)
    f1_df = grid_gdf.merge(f1_df.set_index("grd_id"), left_index=True, right_index=True).reset_index()
    f1_df = f1_df.merge(ref_pixel_count(long), on=["grd_id", "crop"], how="left")
    f1_df["pixel"] = f1_df["pixel"].fillna(0)
    f1_df["year"] = year
    return f1_df


def compute_f1_table(codemapping, names, grid_gdf):
    tables, all_years = [], []
    for year in config.YEARS:
        long = yearly_pixel_table(year, codemapping, names)
        long = long[long.pixel > 0]
        all_years.append(long)
        tables.append(f1_rows(long, grid_gdf, year))
        print(year)

    # All years pooled (year = 0): F1 and reference pixel count both from the pooled table.
    # (An earlier version used the 2023 count for the pooled maps.)
    long = pd.concat(all_years).groupby(["grd_id", "ref_crop", "est_crop"])[["pixel"]].sum().reset_index()
    tables.append(f1_rows(long, grid_gdf, 0))

    f1_all = pd.concat(tables)
    f1_all.to_csv(config.F1_GRID_CSV)
    return f1_all


def plot_background(ax, crs, n0, outline):
    n0.to_crs(crs).plot(ax=ax, facecolor="none", edgecolor="lightgrey", linewidth=0.6, zorder=1)
    return outline.to_crs(crs)


def plot_f1_map(crop_df, year, n0, outline):
    """F1 of one class and year (0 = pooled)."""
    norm = colors.Normalize(vmin=0.5, vmax=1)
    ratio = np.diff(XLIM) / np.diff(YLIM)
    fig, ax = plt.subplots(figsize=(4 * ratio[0], 4))
    outline = plot_background(ax, crop_df.crs, n0, outline)
    crop_df.plot(column="f1_score", cmap="viridis", linewidth=0, edgecolor="none", legend=False,
                 ax=ax, norm=norm, zorder=2)
    outline.plot(ax=ax, facecolor="none", edgecolor="black", linewidth=0.3, zorder=3)
    ax.set_xlim(XLIM)
    ax.set_ylim(YLIM)
    ax.axis("off")
    crop = crop_df.crop.iloc[0]
    plt.savefig(config.F1_GRID_MAP_DIR / f"f1_map_{crop.replace(' ', '')}_{year}.png", dpi=320, bbox_inches="tight")
    plt.close()


def plot_stability_map(crop_df, grid_gdf, n0, outline):
    """Coefficient of variation (std/mean) of the yearly F1 of one class, per grid cell.

    Only yearly values are used (the pooled value, year = 0, is excluded) and a cell is shown when it has
    at least MIN_YEARS_CV valid years (an earlier version included the pooled
    value and had no minimum).
    """
    yearly = crop_df[crop_df.year > 0][["grd_id", "f1_score"]]
    groups = yearly.groupby("grd_id")
    cv = (groups.std() / groups.mean())[groups.size() >= MIN_YEARS_CV]
    cv = grid_gdf[["geometry"]].merge(cv, left_index=True, right_index=True).reset_index()
    norm = colors.Normalize(vmin=0, vmax=1)
    ratio = np.diff(XLIM) / np.diff(YLIM)
    fig, ax = plt.subplots(figsize=(4 * ratio[0], 4))
    outline = plot_background(ax, crop_df.crs, n0, outline)
    cv.plot(column="f1_score", cmap="viridis", linewidth=0, edgecolor="none", legend=False,
            ax=ax, norm=norm, zorder=2)
    outline.plot(ax=ax, facecolor="none", edgecolor="black", linewidth=0.3, zorder=3)
    ax.set_xlim(XLIM)
    ax.set_ylim(YLIM)
    ax.axis("off")
    crop = crop_df.crop.iloc[0]
    plt.savefig(config.F1_STABILITY_MAP_DIR / f"f1stabilitymap_{crop.replace(' ', '')}.png", dpi=320,
                bbox_inches="tight")
    plt.close()


def pa_outline(nuts_all, year):
    """NUTS regions matching the paying-agency tables available for `year`."""
    nuts_codes = [t.split("_")[0] for t in pa_tables(year)]
    return nuts_all[nuts_all["NUTS_ID"].astype(str).str.lower().isin(nuts_codes)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--recompute", action="store_true", help=f"recompute {config.F1_GRID_CSV}")
    parser.add_argument("--maps", choices=["all", "f1", "stability"], default="all",
                        help="which maps to draw (default: all)")
    parser.add_argument("--years", type=int, nargs="+", default=None,
                        help="F1 map years to draw (0 = pooled; default: all years and pooled)")
    args = parser.parse_args()

    grid_gdf = gpd.read_file(config.GRID_10K_GEOJSON).set_index("grd_id")
    nuts_gdf = gpd.read_file(config.NUTS2021_GEOJSON).set_index("NUTS_ID")[["geometry"]]
    nuts_gdf.index = nuts_gdf.index.str.lower()
    nuts_all = nuts_gdf.reset_index()
    n0 = nuts_all[nuts_all["NUTS_ID"].str.len() == 2]

    if args.recompute or not config.F1_GRID_CSV.exists():
        codemapping = db.get_sql("select hcat4_code,hcat4_name,hrl_code,hrl_name from cropmapping.hcat4_hrl_mapping")
        compute_f1_table(codemapping, hrl_names(codemapping), grid_gdf)

    f1_all = pd.read_csv(config.F1_GRID_CSV)
    f1_all = grid_gdf.merge(
        f1_all[["grd_id", "area_ha", "crop", "precision", "recall", "f1_score", "pixel", "year"]].set_index("grd_id"),
        left_index=True,
        right_index=True,
    ).reset_index()

    config.ensure_dir(config.F1_GRID_MAP_DIR)
    config.ensure_dir(config.F1_STABILITY_MAP_DIR)

    # F1 maps: each year and all years pooled (year 0; outlines of the 2023 paying agencies)
    for year in (args.years or config.YEARS + [0]) if args.maps in ("all", "f1") else []:
        print(year)
        outline = pa_outline(nuts_all, 2023 if year == 0 else year)
        f1_year = f1_all[(f1_all.year == year) & (f1_all.pixel >= MIN_REF_PIXELS)]
        Parallel(20, verbose=5)(
            delayed(plot_f1_map)(f1_year[f1_year.crop == crop], year, n0, outline) for crop in f1_year.crop.unique()
        )

    if args.maps == "f1":
        return

    # Stability maps
    outline = pa_outline(nuts_all, 2023)
    f1_valid = f1_all[f1_all.pixel >= MIN_REF_PIXELS]
    Parallel(20, verbose=5)(
        delayed(plot_stability_map)(f1_valid[f1_valid.crop == crop], grid_gdf, n0, outline)
        for crop in f1_valid.crop.unique()
    )


if __name__ == "__main__":
    main()
