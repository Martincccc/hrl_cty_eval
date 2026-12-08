#!/usr/bin/env python3
"""
Step 1 - Rasterise the EuroCrops reference (HRL CTY codes) on the 10 m CTYGRA tile grid.

Manuscript : Section 2.5 (confidence layer analysis): reference labels used to compute the
             user's accuracy per confidence value.
Source     : code/HRL/Rasterize_Eurocrops_tiles.py (2026-07-01), reorganised.

Reference sample: as in the accuracy assessment (Section 2.3,
03_accuracy_assessment), parcels are shrunk by a 10 m inward buffer, and parcels that contain a
training point of the same year (test on the unbuffered parcel, as in 02_confusion_matrices.py)
are removed. Parcels without an HRL class ("Other") are not burned. The version used for the
submitted manuscript (no buffer, training parcels kept, config.GSA_TILE_DIR) is not overwritten;
every output below is written under config.GSA_TILE_DIR_V2 and existing outputs are skipped.

Two phases:
  export     one export per paying agency and year (the gsa tables of the view
             hrlval.all_<year>, with the same EuroCrops -> HCAT4 -> HRL join as the view):
             buffered parcels with their HRL code -> config.GSA_PARCELS_V2 (GeoPackage)
  rasterize  for every CTYGRA tile and year, the parcels of the paying agencies overlapping the
             tile are burned on the tile grid (pixel-centre rule, as gdal_rasterize); tile-years
             without parcels get no raster. The list of rasters is written to
             config.GSA_JOBS_CSV_V2 (input of step 2).
The original script queried the database once per tile and year; exporting once per paying
agency and rasterising locally gives the same rasters with far fewer database queries.

Inputs     : PostGIS gsa.<pa>_<year>, cropmapping.eurocrops, cropmapping.hcat4_hrl_mapping
             PostGIS hrlval.all_<year>             (list of paying agencies per year)
             PostGIS hrlval.training_samples_2     HRL training points
             CTYGRA 2017 tiles                     tile list and grid (config.CTYGRA_TILE)
Outputs    : config.GSA_PARCELS_V2, config.GSA_TILE_V2 (Int32, 0 = no reference),
             config.GSA_JOBS_CSV_V2

Usage      : python 01_rasterize_reference_tiles.py                        # both phases
             python 01_rasterize_reference_tiles.py export --years 2021 --pas sk at cz
             python 01_rasterize_reference_tiles.py rasterize --years 2021 --tiles E49N28
"""

import argparse
import os
import re
import subprocess
import sys
import traceback
from glob import glob
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed
from osgeo import gdal, ogr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, db  # noqa: E402
from common.log import log  # noqa: E402

gdal.UseExceptions()
ogr.UseExceptions()

BUFFER_M = 10  # inward buffer (Section 2.3)
LAYER = "parcels"

EXPORT_SQL = """
select hrl_code, geom from (
    select m.hrl_code, st_buffer(g.geom, -{buffer}) geom
    from gsa.{pa}_{year} g
    left join cropmapping.eurocrops e on g.original_code::text = e.original_code and e.nuts = '{pa}'
    left join cropmapping.hcat4_hrl_mapping m on e.hcat4_code = m.hcat4_code
    where m.hrl_code is not null and m.hrl_code <> 0
      and not exists (select 1 from hrlval.training_samples_2 s
                      where s.year = {year} and st_contains(g.geom, s.geom))
) b
where not st_isempty(geom)
"""


# ----------------------------------------------------------------------------- export
def paying_agencies(year):
    """gsa tables combined in the view hrlval.all_<year> (the reference used in v1)."""
    viewdef = db.get_sql(f"select pg_get_viewdef('hrlval.all_{year}'::regclass) d").d[0]
    return sorted(set(re.findall(rf"gsa\.(\w+)_{year}\b", viewdef)))


def table_sizes():
    """Estimated number of parcels per gsa table (planner statistics)."""
    df = db.get_sql("select c.relname, c.reltuples from pg_class c join pg_namespace n "
                    "on n.oid = c.relnamespace where n.nspname = 'gsa' and c.relkind = 'r'")
    return dict(zip(df.relname, df.reltuples))


def export_parcels(pa, year):
    out = config.GSA_PARCELS_V2.format(pa=pa, year=year)
    if os.path.exists(out):
        return pa, year, "skipped"
    tmp = out.replace(".gpkg", ".tmp.gpkg")
    if os.path.exists(tmp):
        os.remove(tmp)
    sql = " ".join(EXPORT_SQL.format(pa=pa, year=year, buffer=BUFFER_M).split())
    try:
        subprocess.run(
            ["ogr2ogr", "-f", "GPKG", tmp, db.ogr_connection().replace('"', ""), "-sql", sql,
             "-nln", LAYER, "-nlt", "MULTIPOLYGON", "-a_srs", "EPSG:3035", "-gt", "unlimited"],
            check=True, capture_output=True, text=True,
        )
    except subprocess.CalledProcessError as error:
        log(f"FAILED export {pa}_{year}\n{error.stderr}")
        return pa, year, "failed"
    os.replace(tmp, out)  # complete files only: an interrupted export is redone
    return pa, year, "done"


# ----------------------------------------------------------------------------- rasterize
def parcel_sources(year):
    """(path, extent) of the non-empty parcel exports of a year."""
    sources = []
    for path in sorted(glob(config.GSA_PARCELS_V2.format(pa="*", year=year))):
        if path.endswith(".tmp.gpkg"):
            continue
        vector = ogr.Open(path)  # keep a reference: the layer is invalid once the dataset is freed
        layer = vector.GetLayer(LAYER)
        if layer.GetFeatureCount() > 0:
            sources.append((path, layer.GetExtent()))  # (xmin, xmax, ymin, ymax)
        vector = None
    return sources


def rasterize_tile(tile, year, sources):
    out = config.GSA_TILE_V2.format(tile=tile, year=year)
    if os.path.exists(out):
        return tile, year, "skipped"
    gdal.UseExceptions()  # also in the joblib workers, so that GDAL errors are raised
    ogr.UseExceptions()
    try:
        return _rasterize_tile(tile, year, sources, out)
    except Exception:
        log(f"FAILED rasterize {tile} {year}\n{traceback.format_exc()}")
        return tile, year, "failed"


def _rasterize_tile(tile, year, sources, out):
    grid = gdal.Open(config.CTYGRA_TILE.format(prod="CTYGRA", year=2017, tile=tile))
    gt, nx, ny = grid.GetGeoTransform(), grid.RasterXSize, grid.RasterYSize
    xmin, ymax = gt[0], gt[3]
    xmax, ymin = xmin + gt[1] * nx, ymax + gt[5] * ny
    hits = [p for p, (exmin, exmax, eymin, eymax) in sources
            if exmin < xmax and exmax > xmin and eymin < ymax and eymax > ymin]
    if not hits:
        return tile, year, "empty"

    tmp = out.replace(".tif", ".tmp.tif")
    ds = gdal.GetDriverByName("GTiff").Create(tmp, nx, ny, 1, gdal.GDT_Int32,
                                              options=["COMPRESS=DEFLATE", "TILED=YES"])
    ds.SetGeoTransform(gt)
    ds.SetProjection(grid.GetProjection())
    band = ds.GetRasterBand(1)
    band.SetNoDataValue(0)
    band.Fill(0)
    n_features = 0
    for path in hits:
        vector = ogr.Open(path)
        layer = vector.GetLayer(LAYER)
        layer.SetSpatialFilterRect(xmin, ymin, xmax, ymax)
        count = layer.GetFeatureCount()
        if count:
            gdal.RasterizeLayer(ds, [1], layer, options=["ATTRIBUTE=hrl_code"])
            n_features += count
        vector = None
    ds.FlushCache()
    ds = None
    if n_features == 0:
        os.remove(tmp)
        return tile, year, "empty"
    os.replace(tmp, out)  # complete files only: an interrupted tile is redone
    return tile, year, "done"


def all_tiles():
    pattern = config.CTYGRA_TILE.format(prod="CTYGRA", year=2017, tile="*")
    return sorted(re.search(r"_R10m_(E\d+N\d+)_", Path(p).name).group(1) for p in glob(pattern))


def write_job_list():
    rows = []
    for path in glob(config.GSA_TILE_V2.format(tile="*", year="*")):
        match = re.fullmatch(r"GSA_CTY_(E\d+N\d+)_(\d{4})\.tif", Path(path).name)
        if match:
            rows.append((match.group(1), int(match.group(2))))
    jobs = pd.DataFrame(sorted(rows), columns=["tile", "year"])
    jobs.to_csv(config.GSA_JOBS_CSV_V2, index=False)
    log(f"{len(jobs)} reference rasters listed in {config.GSA_JOBS_CSV_V2}")


def summary(results, what):
    status = pd.Series([r[2] for r in results]).value_counts().to_dict()
    log(f"{what}: {status}")
    if status.get("failed"):  # stop: rasters must not be made from an incomplete set of exports
        sys.exit(f"{status['failed']} failed job(s) in {what}, see the log above")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("phase", nargs="?", choices=["all", "export", "rasterize"], default="all")
    parser.add_argument("--years", type=int, nargs="+", default=config.YEARS)
    parser.add_argument("--pas", nargs="+", help="export: paying agencies (default: all of the year)")
    parser.add_argument("--tiles", nargs="+", help="rasterize: tiles (default: all CTYGRA tiles)")
    parser.add_argument("--db-jobs", type=int, default=8, help="parallel exports (database load)")
    parser.add_argument("--jobs", type=int, default=30, help="parallel tiles")
    args = parser.parse_args()

    config.ensure_dir(Path(config.GSA_PARCELS_V2).parent)

    if args.phase in ("all", "export"):
        jobs = [(pa, year) for year in args.years for pa in (args.pas or paying_agencies(year))]
        sizes = table_sizes()
        jobs.sort(key=lambda job: -sizes.get(f"{job[0]}_{job[1]}", 0))  # largest first: shorter total time
        log(f"Exporting {len(jobs)} paying agency-years")
        results = Parallel(n_jobs=args.db_jobs, backend="loky")(delayed(export_parcels)(pa, y) for pa, y in jobs)
        summary(results, "export")

    if args.phase in ("all", "rasterize"):
        tiles = args.tiles or all_tiles()
        for year in args.years:
            sources = parcel_sources(year)
            log(f"{year}: rasterising {len(tiles)} tiles from {len(sources)} parcel files")
            results = Parallel(n_jobs=args.jobs, backend="loky")(
                delayed(rasterize_tile)(tile, year, sources) for tile in tiles)
            summary(results, f"rasterize {year}")
        write_job_list()


if __name__ == "__main__":
    main()
