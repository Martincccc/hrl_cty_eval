#!/usr/bin/env python3
"""
Step 1 - Count the CTYGRA pixels of each class inside every EuroCrops parcel.

Manuscript : Section 2.3 ("For each parcel ... the class distribution of the underlying
             CTYGRA pixels was extracted. Before extraction, a 10 m internal buffer was
             applied ... Each CTYGRA pixel whose centroid fell within the buffered parcel ...").
Source     : code/HRL/zonal_stats_HRL.py (2026-06-26), run as `zonal_stats_HRL.py v11 CTYGRA`

Inputs     : PostGIS  gsa.<pa>_<year>          EuroCrops 2.0 parcels per paying agency and year
             CTYGRA yearly mosaics             (config.CTYGRA_MOSAIC)
Outputs    : one table per paying agency & year: rows = parcels (cropfield), columns =
             number of pixels per CTYGRA class + `countp` (pixels in the buffered parcel)
             (config.PARCEL_ZONAL_FEATHER, + .csv copy)
Temporary  : config.ZONAL_TMP_DIR/{gpkg,npz,raster}

Usage      : python 01_zonal_stats_parcels.py
"""

import os
import sys
import traceback
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from joblib import Parallel, delayed
from osgeo import gdal, ogr
from rasterio.windows import from_bounds

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, db  # noqa: E402
from common.log import log, run  # noqa: E402

TMP = config.ZONAL_TMP_DIR


def read_band(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rasterio.open(path) as ds:
            return ds.read(1)


def group_index(values):
    """Sort pixels by parcel id; returns split positions, sort order and unique parcel ids."""
    unique_ids, inverse = np.unique(values, return_inverse=True)
    n_bins = len(range(max(inverse)))
    order = np.argsort(inverse)
    inverse = np.sort(inverse)
    histo, _ = np.histogram(inverse, bins=n_bins + 1)
    return np.cumsum(histo), order, unique_ids


def split_by_group(histo, order, values):
    return np.split(np.array(values)[order], histo)


def count_code(code, hrl, histo, order):
    """Number of pixels of class `code` in each parcel (int64 to avoid int16 overflow)."""
    indicator = (hrl == code).astype(np.int64)
    parts = split_by_group(histo, order, indicator)
    return np.array([part.sum() for part in parts[:-1]])


def process_table(table):
    year = int(table.split("_")[1])
    out_file = config.PARCEL_ZONAL_FEATHER.format(table=table)
    if os.path.exists(out_file):
        return
    log(f"{table} START")
    try:
        mosaic = config.CTYGRA_MOSAIC.format(prod=config.PRODUCT, year=year)
        vector_path = TMP / "gpkg" / f"{table}.gpkg"
        npz_path = TMP / "npz" / f"{table}.npz"
        hrl_clip_path = TMP / "raster" / f"{table}_{Path(mosaic).name}"
        gsa_raster_path = TMP / "raster" / f"{table}_raster.tif"

        # 1. Parcels with a 10 m inward buffer (PostGIS -> GeoPackage)
        if not vector_path.exists():
            run(
                f"ogr2ogr -f GPKG {vector_path} {db.ogr_connection()} "
                f'-sql "select g.cropfield, st_buffer(g.geom,-10) geom from gsa.{table} g" '
                "-nlt MULTIPOLYGON -overwrite"
            )
        bbox = gpd.read_file(vector_path).total_bounds

        # 2. Clip the CTYGRA mosaic to the parcels extent (pixel aligned)
        if not hrl_clip_path.exists():
            with rasterio.open(mosaic) as src:
                window = from_bounds(*bbox, transform=src.transform).round_offsets(op="floor")
                data = src.read(window=window)
                profile = src.profile.copy()
                profile.update(height=data.shape[1], width=data.shape[2], transform=src.window_transform(window))
            with rasterio.open(hrl_clip_path, "w", **profile) as dst:
                dst.write(data)
            del data

        # 3. Rasterise parcel ids on the CTYGRA grid (pixel centre rule) and index pixels by parcel
        if not npz_path.exists():
            ref_ds = gdal.Open(str(hrl_clip_path))
            target_ds = gdal.GetDriverByName("GTiff").Create(
                str(gsa_raster_path), ref_ds.RasterXSize, ref_ds.RasterYSize, 1, gdal.GDT_Int32
            )
            target_ds.SetGeoTransform(ref_ds.GetGeoTransform())
            target_ds.SetProjection(ref_ds.GetProjection())
            target_ds.GetRasterBand(1).Fill(0)
            vector_ds = ogr.Open(str(vector_path))
            gdal.RasterizeLayer(target_ds, [1], vector_ds.GetLayer(), options=["ATTRIBUTE=cropfield"])
            target_ds = ref_ds = vector_ds = None

            parcels = read_band(gsa_raster_path)
            test_in = parcels != 0
            parcel_ids = parcels[test_in]
            histo, order, unique_ids = group_index(parcel_ids)
            count_pix = np.array([part.sum() for part in split_by_group(histo, order, parcel_ids > 0)[:-1]])
            np.savez(npz_path, testIn=test_in, Histo=histo, icsort=order, GSAvecUnique=unique_ids, CountPix=count_pix)
            os.remove(gsa_raster_path)
        else:
            data = np.load(npz_path)
            test_in, histo, order = data["testIn"], data["Histo"], data["icsort"]
            unique_ids, count_pix = data["GSAvecUnique"], data["CountPix"]

        # 4. Pixel count per parcel and CTYGRA class
        hrl = read_band(hrl_clip_path)[test_in]
        codes = np.unique(hrl)
        counts = Parallel(10, verbose=0)(delayed(count_code)(code, hrl, histo, order) for code in codes)
        counts.append(count_pix)
        df = pd.DataFrame(np.vstack(counts).T, columns=[str(c) for c in codes] + ["countp"], index=unique_ids)
        df.index.name = "cropfield"
        df.to_feather(out_file)
        df.to_csv(out_file.replace(".feather", ".csv"))
        os.remove(hrl_clip_path)
        log(f"{table} DONE")
    except Exception:
        log(f"{table} CRASHED\n{traceback.format_exc()}")


def main():
    config.ensure_dir(Path(config.PARCEL_ZONAL_FEATHER).parent)
    for sub in ("gpkg", "npz", "raster"):
        config.ensure_dir(TMP / sub)

    tables = []
    for year in config.YEARS:
        mosaic = config.CTYGRA_MOSAIC.format(prod=config.PRODUCT, year=year)
        if not os.path.exists(mosaic):
            sys.exit(f"missing {mosaic}")
        tables += db.get_sql(
            "SELECT table_name FROM information_schema.tables "
            f"WHERE table_schema = 'gsa' and table_name like '%%\\_{year}'"
        ).table_name.tolist()

    # Successive passes with fewer workers re-process the tables that crashed (memory).
    for n_jobs in (20, 5, 2):
        Parallel(n_jobs, verbose=5)(delayed(process_table)(t) for t in tables)
    for table in tables:
        process_table(table)


if __name__ == "__main__":
    main()
