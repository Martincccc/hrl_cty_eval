#!/usr/bin/env python3
"""
Step 2 - Cross-tabulate CTYGRA pixels against the EuroCrops reference labels.

Manuscript : Section 2.3 (reference labels, exclusion of training parcels, 10 km grid).
Source     : code/HRL/Compare_HRL_CHEAP_v3.py (2026-06-30), run as `Compare_HRL_CHEAP_v3.py v11`

For every paying agency (PA) table and year the per-parcel pixel counts of step 1 are
joined in PostGIS with:
  * cropmapping.eurocrops        original GSA crop code -> HCAT4 code (per PA)
  * hrlval.training_samples_2    HRL training points: a parcel containing a training point
                                 of the same year is flagged (incl_valid = 1)
  * grid.grid_10k                GISCO 10 km cell containing the parcel centroid
and summed by HCAT4 code (and grid cell).

Inputs     : config.PARCEL_ZONAL_FEATHER (step 1); PostGIS tables listed above and gsa.<pa>_<year>
Outputs    : config.CONFMAT_CSV / config.CONFMAT_GRID_CSV with subset in
             {allset, notrainingset, trainingset}; rows = HCAT4 reference class,
             columns = CTYGRA class (pixel counts), + declared area (ha)
Side effect: PostGIS staging tables hrlval.<pa>_<year>_zonal

NOTE: the first class column of the step-1 table (CTYGRA class 0 or -1) is not summed
      (`columns[1:-1]`).

Usage      : python 02_confusion_matrices.py
"""

import os
import sys
import traceback
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, db  # noqa: E402
from common.log import log  # noqa: E402

SQL = """
select
    {sums},
    gr.grd_id,
    cast(hcat4_code as varchar),
    sum(area_ha) area,
    s.fid*0+1 as incl_valid
from gsa.{table} g
    left join cropmapping.eurocrops e on e.original_code like g.original_code and e.nuts='{nuts}'
    left join hrlval.training_samples_2 s on st_contains(g.geom,s.geom) and s.year={year}
    left join grid.grid_10k gr on st_within(st_centroid(g.geom),gr.geom)
    left join hrlval.{table}_zonal z on z.cropfield=g.cropfield
GROUP BY grd_id,hcat4_code,s.fid
"""


def process_table(table):
    nuts, year = table.split("_")
    if os.path.exists(config.CONFMAT_GRID_CSV.format(table=table, subset="notrainingset")):
        return 1
    try:
        log(f"{table} Start")
        df_zonal = pd.read_feather(config.PARCEL_ZONAL_FEATHER.format(table=table))
        db.push_dataframe(df_zonal, f"hrlval.{table}_zonal", index_columns=["cropfield"])

        sums = ",".join(f'sum("{c}") as "{c}"' for c in df_zonal.columns[1:-1])
        df_ref = db.get_sql(SQL.format(sums=sums, table=table, nuts=nuts, year=year))

        training = ~pd.isnull(df_ref.incl_valid)
        no_grid = df_ref.drop("grd_id", axis=1)
        no_grid.groupby("hcat4_code").sum().to_csv(config.CONFMAT_CSV.format(table=table, subset="allset"))
        no_grid[~training].groupby("hcat4_code").sum().to_csv(
            config.CONFMAT_CSV.format(table=table, subset="notrainingset")
        )
        no_grid[training].groupby("hcat4_code").sum().to_csv(
            config.CONFMAT_CSV.format(table=table, subset="trainingset")
        )

        df_ref.to_csv(config.CONFMAT_GRID_CSV.format(table=table, subset="allset"))
        df_ref[training].to_csv(config.CONFMAT_GRID_CSV.format(table=table, subset="trainingset"))
        df_ref[~training].to_csv(config.CONFMAT_GRID_CSV.format(table=table, subset="notrainingset"))
        log(f"{table} Done")
        return 0
    except Exception:
        log(f"{table} CRASHED\n{traceback.format_exc()}")
        return -1


def main():
    config.ensure_dir(config.CONFMAT_DIR)
    for year in config.YEARS:
        log(str(year))
        tables = db.get_sql(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'gsa' "
            f"AND tablename LIKE '%%\\_{year}' "
            "ORDER BY pg_total_relation_size('\"' || schemaname || '\".\"' || tablename || '\"') DESC;"
        ).tablename.tolist()
        for table in tables:
            process_table(table)


if __name__ == "__main__":
    main()
