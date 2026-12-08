#!/usr/bin/env python3
"""
Step 3 - Sensitivity of the pooled Eurostat statistics to the countries and reporting units included.

Manuscript : Table S6 (Supplementary Material) and the sentences of Sect. 3.3 / 4.3 on the non-EU
             countries (20.6 % of the pooled arable area, Turkiye 16.5 %) and on large reporting units.
Inputs     : config.EUROSTAT_PAIRS_CSV (paired CTYGRA / Eurostat areas, written by 02_compare_eurostat.py)
Output     : config.COMPSTATS_DIR/comp_hrl_estat_sensitivity.csv

Pooled N, R^2 (squared Pearson r), RMSE and bias (CTYGRA - Eurostat, kha) are computed with
pooled_stats() of 02_compare_eurostat.py for:
    all     all 37 countries (manuscript values, Figs. 5-6)
    EU27    EU Member States only (the countries covered by the reference data)
    NUTS2   NUTS 2 units only, all countries (removes national and NUTS 1 units)
    EU27 NUTS2

Usage      : python 03_eurostat_sensitivity.py
"""

import importlib.util
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "compare_eurostat", Path(__file__).resolve().parent / "02_compare_eurostat.py"
)
compare_eurostat = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare_eurostat)

EU27 = ["AT", "BE", "BG", "CY", "CZ", "DE", "DK", "EE", "EL", "ES", "FI", "FR", "HR", "HU", "IE", "IT",
        "LT", "LU", "LV", "MT", "NL", "PL", "PT", "RO", "SE", "SI", "SK"]


def main():
    df = pd.read_csv(config.EUROSTAT_PAIRS_CSV)
    df["nuts_level"] = df["geo"].astype(str).str.len() - 2
    print("countries:", sorted(df.country.unique()))
    subsets = {
        "all": df,
        "EU27": df[df.country.isin(EU27)],
        "NUTS2": df[df.nuts_level == 2],
        "EU27 NUTS2": df[df.country.isin(EU27) & (df.nuts_level == 2)],
    }
    rows = []
    for crop in compare_eurostat.SCATTER_CROPS:
        for name, d in subsets.items():
            _, n, rmse, bias, r2 = compare_eurostat.pooled_stats(d[d.crop == crop])
            rows.append({"crop": crop, "subset": name, "N": n, "R2": r2, "RMSE_kha": rmse, "bias_kha": bias})
    out = pd.DataFrame(rows).round({"R2": 3, "RMSE_kha": 2, "bias_kha": 2})
    out.to_csv(config.COMPSTATS_DIR / "comp_hrl_estat_sensitivity.csv", index=False)
    wide = out.pivot(index="crop", columns="subset", values=["N", "R2", "bias_kha"])
    print(wide.reindex(compare_eurostat.SCATTER_CROPS).to_string())


if __name__ == "__main__":
    main()
