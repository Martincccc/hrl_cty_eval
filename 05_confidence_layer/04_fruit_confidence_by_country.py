#!/usr/bin/env python3
"""
Step 4 - User's accuracy of high-confidence fruit pixels by year, with and without Spain.

Manuscript : Sect. 3.4 (UA of fruit pixels with confidence >= 0.8: 87-96 % in 2017-2020, 37-47 % in
             2021-2023) and Discussion 4.4 (the drop coincides with the Spanish reference data,
             available for 2021-2023 only).
Inputs     : config.CL_ACCURACY_FEATHER_V2 outputs of 02_accuracy_by_confidence.py (counts per 1 km
             block, class and confidence), config.NUTS2021_GEOJSON (NUTS 0 polygons)
Output     : config.CL_ACCURACY_DIR_V2/fruit_high_confidence_by_country.csv

Each 1 km block (grid_id E<km>N<km>, ETRS89-LAEA) is assigned to the country whose NUTS 0 polygon
contains, or lies within 5 km of, its centre. UA = sum(tp) / sum(est_pixels) over the fruit (2310)
pixels with a confidence of 0.80-1.00.

Usage      : python 04_fruit_confidence_by_country.py
"""

import re
import sys
from glob import glob
from pathlib import Path

import geopandas as gpd
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config  # noqa: E402

FRUIT = 2310
MIN_CONFIDENCE = 80  # CTYGRACL in percent


def read_tile(path):
    d = pd.read_feather(path, columns=["grid_id", "crop_code", "confidence", "tp", "est_pixels"])
    d = d[(d.crop_code == FRUIT) & (d.confidence >= MIN_CONFIDENCE) & (d.confidence <= 100)]
    d["year"] = int(re.search(r"_(\d{4})_by_grid", path).group(1))
    return d


def block_country(grid_ids):
    xy = grid_ids.str.extract(r"E(\d+)N(\d+)").astype(int)
    pts = gpd.GeoDataFrame({"grid_id": grid_ids},
                           geometry=gpd.points_from_xy(xy[0] * 1000 + 500, xy[1] * 1000 + 500), crs=3035)
    nuts = gpd.read_file(config.NUTS2021_GEOJSON)
    nuts0 = nuts[nuts.LEVL_CODE == 0][["CNTR_CODE", "geometry"]].to_crs(3035)
    joined = gpd.sjoin_nearest(pts, nuts0, how="left", max_distance=5000)
    return joined[["grid_id", "CNTR_CODE"]].drop_duplicates("grid_id")


def main():
    files = sorted(glob(str(config.CL_ACCURACY_DIR_V2 / "OA_*_by_grid_crop_confidence.feather")))
    df = pd.concat(Parallel(n_jobs=12)(delayed(read_tile)(f) for f in files), ignore_index=True)
    df = df.merge(block_country(pd.Series(df.grid_id.unique())), on="grid_id", how="left")
    print("fruit pixels >= 0.8 in blocks without country:", int(df[df.CNTR_CODE.isna()].est_pixels.sum()))

    rows = []
    for year, d in df.groupby("year"):
        for subset, s in (("all", d), ("without ES", d[d.CNTR_CODE != "ES"]), ("ES only", d[d.CNTR_CODE == "ES"])):
            est = s.est_pixels.sum()
            rows.append({"year": year, "subset": subset, "mapped_pixels": int(est),
                         "share_of_year": est / d.est_pixels.sum() * 100,
                         "UA": s.tp.sum() / est * 100 if est else float("nan")})
    out = pd.DataFrame(rows).round({"share_of_year": 1, "UA": 1})
    out.to_csv(config.CL_ACCURACY_DIR_V2 / "fruit_high_confidence_by_country.csv", index=False)
    print(out.pivot(index="year", columns="subset", values=["UA", "share_of_year"]).to_string())


if __name__ == "__main__":
    main()
