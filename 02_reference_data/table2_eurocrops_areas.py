#!/usr/bin/env python3
"""
Table 2 - Declared crop areas of the EuroCrops 2.0 reference data per country (kha, 2017-2023).

Manuscript : Section 2.2, Table 2 (tab:areas).
Source     : code/PrepCHEAP/Untitled14.ipynb, cell 2 (2025-10-01), rewritten.

Reference: the parcels and labels of the accuracy assessment
(03_accuracy_assessment/02_confusion_matrices.py): every table gsa.<pa>_<year> of 2017-2023,
original crop code -> HCAT4 with the same join (cropmapping.eurocrops, `like`, per paying
agency), HCAT4 -> HRL with cropmapping.hcat4_hrl_mapping. Areas are declared parcel areas
(area_ha) of all parcels: no inward buffer, training parcels included (evaluated pixel areas:
Table 3). The submitted Table 2 was computed from the summary table out.all_stats, whose HCAT4
codes predate the current EuroCrops crop-code mapping (Belgian grassland) and which has no
row for Portugal 2023.
Parcels are summed per original crop code before the join to the mapping, which gives the
same result as the parcel-level join of 02_confusion_matrices.py. Parcels whose crop code has
no HCAT4 code are reported in the log and not shown in the table.

Inputs     : PostGIS gsa.<pa>_<year>, cropmapping.eurocrops, cropmapping.hcat4_hrl_mapping
Outputs    : config.TABLE2_AREAS_CSV (parcels and area per paying agency, year, original crop
             code, HCAT4 and HRL code; reused unless --refresh)
             LaTeX tabular printed to stdout

Usage      : python table2_eurocrops_areas.py
             python table2_eurocrops_areas.py --refresh     # query the database again
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, db  # noqa: E402
from common.log import log  # noqa: E402

SQL = """
with codes as (
    select original_code, count(*) n_parcels, sum(area_ha::float8) area_ha
    from gsa.{table}
    group by original_code
)
select c.original_code, c.n_parcels, c.area_ha, e.hcat4_code, m.hrl_code
from codes c
    left join cropmapping.eurocrops e on e.original_code like c.original_code and e.nuts = '{pa}'
    left join cropmapping.hcat4_hrl_mapping m on m.hcat4_code = e.hcat4_code
"""

# Row order and names (Table 4 names; 4000 and 0 are not CTYGRA classes, see Section 2.3)
ROWS = {
    1110: "Wheat", 1120: "Barley", 1130: "Maize", 1140: "Rice", 1150: "Other cereals",
    1210: "Fresh vegetables", 1220: "Dry pulses", 1310: "Potatoes", 1320: "Sugar beet",
    1410: "Sunflower", 1420: "Soybeans", 1430: "Rapeseed", 1440: "Flax, cotton and hemp",
    2100: "Grapes", 2200: "Olives", 2310: "Fruit", 2320: "Nuts", 3100: "Unclassified arable crop",
    3200: "Unclassified permanent crop", 4100: "Temporary grassland", 4200: "Permanent grassland",
    4000: "Grassland, undifferentiated", 0: "Other",
}
REGIONAL = {"BE", "DE", "IT"}  # countries covered by some regions only (flagged with *)


def gsa_tables():
    """gsa tables of the evaluated years, as in 02_confusion_matrices.py."""
    tables = db.get_sql("select tablename from pg_tables where schemaname = 'gsa'").tablename
    return sorted(t for t in tables if t.rsplit("_", 1)[-1] in {str(y) for y in config.YEARS})


def table_areas(table):
    pa, year = table.rsplit("_", 1)
    df = db.get_sql(SQL.format(table=table, pa=pa))
    df.insert(0, "year", int(year))
    df.insert(0, "pa", pa)
    return df


def load_areas(refresh):
    path = Path(config.TABLE2_AREAS_CSV)
    if path.exists() and not refresh:
        log(f"Reading {path}")
        return pd.read_csv(path, dtype={"original_code": str})
    tables = gsa_tables()
    log(f"Querying {len(tables)} gsa tables")
    df = pd.concat(Parallel(n_jobs=8, backend="threading")(delayed(table_areas)(t) for t in tables),
                   ignore_index=True)
    df.to_csv(path, index=False)
    log(f"Saved: {path}")
    return df


def check(df):
    """Log the parcels counted twice by the `like` join and the parcels without HCAT4 code."""
    keys = ["pa", "year", "original_code"]
    matches = df.groupby(keys, dropna=False).hcat4_code.transform("size")
    dup = df[matches > 1].drop_duplicates(keys)
    log(f"Crop codes matching several EuroCrops rows: {len(dup)} ({dup.area_ha.sum() / 1e3:.1f} kha)")
    unmatched = df[df.hcat4_code.isna()]
    log(f"Parcels without HCAT4 code: {unmatched.n_parcels.sum():.0f} ({unmatched.area_ha.sum() / 1e3:.1f} kha)")
    nomap = df[df.hcat4_code.notna() & df.hrl_code.isna()]
    log(f"HCAT4 codes without HRL code: {nomap.n_parcels.sum():.0f} parcels ({nomap.area_ha.sum() / 1e3:.1f} kha)")


def coverage(df):
    """Years covered per paying agency."""
    years = df.groupby("pa").year.agg(["min", "max", "nunique"])
    for pa, row in years.iterrows():
        gap = "" if row["nunique"] == row["max"] - row["min"] + 1 else " (with gaps)"
        log(f"{pa}: {row['min']}-{row['max']}{gap}")


def fmt(value):
    if pd.isna(value):
        return ""
    return "$<1$" if round(value) == 0 else f"{value:.0f}"


def latex_table(df):
    df = df[df.hrl_code.notna()].copy()
    df["country"] = df.pa.str[:2].str.upper()
    kha = df.groupby(["hrl_code", "country"]).area_ha.sum().unstack() / 1e3
    kha = kha.reindex(list(ROWS))
    columns = [f"{c}*" if c in REGIONAL else c for c in kha.columns]
    lines = [
        r"\begin{tabular}{l" + "r" * len(columns) + "}",
        r"\toprule",
        " & " + " & ".join(columns) + r" \\",
        "Crop class" + " &" * len(columns) + r" \\",
        r"\midrule",
    ]
    for code, row in kha.iterrows():
        lines.append(rf"\textbf{{{ROWS[code]}}} & " + " & ".join(fmt(v) for v in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="query the database again")
    args = parser.parse_args()

    df = load_areas(args.refresh)
    check(df)
    coverage(df)
    unknown = set(df.hrl_code.dropna().astype(int)) - set(ROWS)
    if unknown:
        sys.exit(f"HRL codes without a row: {sorted(unknown)}")
    total = df[df.hrl_code.notna()].area_ha.sum() / 1e3
    log(f"Total area in the table: {np.round(total):.0f} kha")
    print(latex_table(df))


if __name__ == "__main__":
    main()
