#!/usr/bin/env python3
"""
Step 4 - Within-unit temporal agreement with Eurostat (absolute metric) and Eurostat value flags.

Manuscript : Table S7 (Supplementary Material) and Sect. 3.3 / 4.3 (caveat of the within-unit R^2
             for crops with low interannual variability); Sect. 2.4 (share of flagged Eurostat values).
Inputs     : config.EUROSTAT_PAIRS_CSV (paired areas, 02_compare_eurostat.py)
             config.EUROSTAT_APRO_CSV, config.EUROSTAT_GUIDE_CSV
Outputs    : config.COMPSTATS_DIR/comp_hrl_estat_temporal_by_crop.csv   (Table S7)
             config.COMPSTATS_DIR/comp_hrl_estat_flags.csv

Per reporting unit and crop (units shown without hatching in Fig. 7: mean Eurostat area >= 10 kha,
here with at least 3 years):
    R2           squared Pearson r between the annual CTYGRA and Eurostat areas (as in Fig. 7)
    CV           interannual coefficient of variation of the Eurostat area (population SD / mean, %)
    anomaly RMSE RMSE between the annual anomalies of CTYGRA and Eurostat (each series minus its
                 own unit mean, so a constant bias is removed), divided by the mean Eurostat area (%)
Table S7 gives the medians over units for the crops of Fig. 7.

Flags: OBS_FLAG of the Eurostat records used by the comparison (crop, variable and NUTS level of
the guide, 2017-2023).

Usage      : python 04_temporal_agreement_and_flags.py
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "compare_eurostat", Path(__file__).resolve().parent / "02_compare_eurostat.py"
)
compare_eurostat = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare_eurostat)

MIN_MEAN_KHA = 10
MIN_YEARS = 3


def temporal_by_unit(pairs):
    rows = []
    for (crop, geo), g in pairs[pairs.crop.isin(compare_eurostat.R2_MAP_CROPS)].groupby(["crop", "geo"]):
        x = g["OBS_VALUE"].to_numpy(float)
        y = g[compare_eurostat.PLOTCOL].to_numpy(float)
        if len(g) < MIN_YEARS or x.mean() < MIN_MEAN_KHA:
            continue
        r2 = pearsonr(x, y).statistic ** 2 if np.ptp(x) > 0 and np.ptp(y) > 0 else np.nan
        anomaly_rmse = np.sqrt(np.mean(((y - y.mean()) - (x - x.mean())) ** 2))
        rows.append({"crop": crop, "geo": geo, "n_years": len(g), "R2": r2,
                     "CV_estat": x.std() / x.mean() * 100, "anomaly_RRMSE": anomaly_rmse / x.mean() * 100})
    return pd.DataFrame(rows)


def flags():
    raw = pd.read_csv(config.EUROSTAT_APRO_CSV).dropna(how="all")
    raw = raw[(raw.OBS_VALUE > 0) & raw.TIME_PERIOD.between(min(config.YEARS), max(config.YEARS))]
    guide = pd.read_csv(config.EUROSTAT_GUIDE_CSV)
    countries = guide.columns[guide.columns.get_loc("stat_type") + 1:]
    used = []
    for _, row in guide.iterrows():
        if pd.isna(row["Name"]):
            continue
        for country in countries:
            if pd.isna(row[country]):
                continue
            level = int(row[country])
            used.append(raw[(raw.geo.str[:2] == country) & raw.crops.isin(row["apro"].split("+"))
                            & (raw.strucpro == row.stat_type) & (raw.geo.str.len() - 2 == level)])
    used = pd.concat(used).drop_duplicates(["crops", "strucpro", "geo", "TIME_PERIOD"])
    used["flag"] = used.OBS_FLAG.fillna("none")
    used["country"] = used.geo.str[:2]
    by_country = used.assign(flagged=used.flag != "none").groupby("country").flagged.mean().mul(100)
    overall = used.flag.value_counts(normalize=True).mul(100)
    return len(used), overall, by_country


def main():
    pairs = pd.read_csv(config.EUROSTAT_PAIRS_CSV)
    units = temporal_by_unit(pairs)
    table = (units.groupby("crop")
             .agg(units=("geo", "size"), median_R2=("R2", "median"), median_CV_estat=("CV_estat", "median"),
                  median_anomaly_RRMSE=("anomaly_RRMSE", "median"))
             .reindex(compare_eurostat.R2_MAP_CROPS).round(2))
    table.to_csv(config.COMPSTATS_DIR / "comp_hrl_estat_temporal_by_crop.csv")
    print(table.to_string())
    rho = spearmanr(units.CV_estat, units.R2, nan_policy="omit")
    print(f"Spearman rho, unit CV vs unit R2: {rho.statistic:.2f} (n = {units.R2.notna().sum()}, p = {rho.pvalue:.1e})")

    n, overall, by_country = flags()
    out = pd.concat([overall.rename("pct").to_frame().assign(level="all"),
                     by_country.rename("pct").to_frame().assign(level="country_flagged")])
    out.round(1).to_csv(config.COMPSTATS_DIR / "comp_hrl_estat_flags.csv")
    print(f"\nEurostat records used: {n}")
    print(overall.round(1).to_string())
    print("countries with > 20 % flagged records:", by_country[by_country > 20].round(0).to_dict())


if __name__ == "__main__":
    main()
