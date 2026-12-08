#!/usr/bin/env python3
"""
Step 8 - Yearly temporary grassland results, sensitivity to the unclassified classes and
training samples per year.

Manuscript : Sect. 3.2 / 4.1 (temporary grassland by year: F1 and share of declared temporary
             grassland mapped as permanent grassland), Sect. 3.1 / 4.1 (OA and weighted F1 without
             the unclassified classes 3100/3200), Sect. 4.2 (accuracy in years with and without
             training samples).
Inputs     : config.CONFMAT_CSV (subset "notrainingset", step 2)
             PostGIS cropmapping.hcat4_hrl_mapping, hrlval.training_samples_2
Outputs    : config.VALIDATION_DIR/yearly_grassland_training.csv
             config.VALIDATION_DIR/unclassified_sensitivity.csv

Matrices and metrics as in 03_confusion_matrix_figures.py ("All.Full": reference classes 0 and
4000 and the CTYGRA class 0 dropped). Unclassified sensitivity: (a) 3100/3200 removed from the
reference only (pixels mapped as 3100/3200 remain errors), (b) removed from reference and map
(the "NoUndefined" matrices of step 3).

Usage      : python 08_yearly_grassland_unclassified_training.py
"""

import importlib.util
import sys
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, db  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "cm_figures", Path(__file__).resolve().parent / "03_confusion_matrix_figures.py"
)
cm_figures = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cm_figures)

SUBSET = "notrainingset"
UNCLASSIFIED = ["3100", "3200"]


def class_level(cm, drop_rows=(), drop_cols=()):
    cm = cm.drop(["4000", "NODATA", "0"], axis=0, errors="ignore").drop(["4000", "NODATA", "0"], axis=1, errors="ignore")
    cm = cm.loc[cm.columns]
    return cm.drop(list(drop_rows), axis=0, errors="ignore").drop(list(drop_cols), axis=1, errors="ignore")


def metrics(cm):
    """OA, weighted F1 and per-class F1; rows (reference) may be a subset of the columns (map)."""
    cols = list(cm.columns)
    diag = np.array([cm.loc[c, c] if c in cm.index else 0 for c in cols], dtype=float)
    ref = cm.sum(axis=1).reindex(cols, fill_value=0).to_numpy(float)
    est = cm.sum(axis=0).to_numpy(float)
    pa = np.divide(diag, ref, out=np.zeros_like(diag), where=ref > 0)
    ua = np.divide(diag, est, out=np.zeros_like(diag), where=est > 0)
    f1 = np.divide(2 * pa * ua, pa + ua, out=np.zeros_like(diag), where=(pa + ua) > 0)
    return diag.sum() / cm.values.sum() * 100, np.average(f1, weights=ref) * 100, dict(zip(cols, f1 * 100))


def main():
    codemapping = db.get_sql("select * from cropmapping.hcat4_hrl_mapping")
    yearly = {}
    for year in config.YEARS:
        total = None
        for path in glob(str(config.CONFMAT_DIR / f"ConfMatrix.*_{year}.eurocrops.{SUBSET}.csv")):
            t = cm_figures.load_table(path, codemapping)
            total = t if total is None else total.add(t, fill_value=0)
        yearly[year] = total.fillna(0)
    training = db.get_sql("select year, count(*) as n from hrlval.training_samples_2 group by year")
    training = dict(zip(training.year.astype(int), training.n.astype(int)))

    rows = []
    for year, cm in yearly.items():
        c = class_level(cm)
        oa, wf1, f1 = metrics(c)
        tmp = c.loc["4100"]
        rows.append({"year": year, "training_samples": training.get(year, 0), "OA": oa, "weighted_F1": wf1,
                     "F1_temporary_grassland": f1["4100"], "F1_permanent_grassland": f1["4200"],
                     "pct_4100_mapped_4200": tmp["4200"] / tmp.sum() * 100,
                     "pct_4100_mapped_4100": tmp["4100"] / tmp.sum() * 100})
    out = pd.DataFrame(rows).round(1)
    out.to_csv(config.VALIDATION_DIR / "yearly_grassland_training.csv", index=False)
    print(out.to_string(index=False))

    pooled = sum(yearly.values())
    sens = []
    for name, kw in (("all classes (manuscript)", {}),
                     ("3100/3200 removed from reference", dict(drop_rows=UNCLASSIFIED)),
                     ("3100/3200 removed from reference and map", dict(drop_rows=UNCLASSIFIED, drop_cols=UNCLASSIFIED))):
        oa, wf1, _ = metrics(class_level(pooled, **kw))
        sens.append({"variant": name, "OA": oa, "weighted_F1": wf1})
    sens = pd.DataFrame(sens).round(1)
    sens.to_csv(config.VALIDATION_DIR / "unclassified_sensitivity.csv", index=False)
    print(sens.to_string(index=False))


if __name__ == "__main__":
    main()
