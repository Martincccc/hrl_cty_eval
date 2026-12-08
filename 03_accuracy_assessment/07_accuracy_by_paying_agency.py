#!/usr/bin/env python3
"""
Step 7 - Overall accuracy and weighted F1 per paying agency, and pooled without France.

Manuscript : Table S5 (Supplementary Material), Sect. 2.3 and Limitations (weight of France
             in the pooled European values); fruit user's accuracy by year without Spain
             (Discussion 4.4, fruit confidence).
Inputs     : config.CONFMAT_CSV (subset "notrainingset", step 2)
             PostGIS cropmapping.hcat4_hrl_mapping (HCAT4 -> HRL code)
Outputs    : config.VALIDATION_DIR/accuracy_by_paying_agency.csv   (Table S5)
             config.VALIDATION_DIR/fruit_ua_by_year_without_es.csv

The matrices and metrics are those of 03_confusion_matrix_figures.py for the detailed classes
with all classes kept ("All.Full"): reference classes 0 and 4000 and the CTYGRA class 0 are
dropped, OA = trace / total, weighted F1 = class F1 weighted by the reference pixel count.
Each paying agency is pooled over its available years 2017-2023.

Usage      : python 07_accuracy_by_paying_agency.py
"""

import importlib.util
import sys
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, db  # noqa: E402

# reuse load_table() of step 3 (module name starts with a digit)
_spec = importlib.util.spec_from_file_location(
    "cm_figures", Path(__file__).resolve().parent / "03_confusion_matrix_figures.py"
)
cm_figures = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cm_figures)

SUBSET = "notrainingset"
# paying agency tables -> label used in Table S5 (country code; region for regional coverage)
LABELS = {
    "at": "AT", "be2": "BE (Flanders)", "be3": "BE (Wallonia)", "bg": "BG", "cz": "CZ",
    "de4": "DE (Brandenburg)", "dea": "DE (North Rhine-Westphalia)", "dk": "DK", "ee": "EE",
    "es": "ES", "fi": "FI", "fr": "FR", "ie": "IE", "iti1": "IT (Tuscany)", "nl": "NL",
    "pt": "PT", "si": "SI", "sk": "SK",
}


def class_level(cm):
    """Detailed classes, all kept (All.Full of step 3)."""
    cm = cm.drop(["4000", "NODATA", "0"], axis=0, errors="ignore")
    cm = cm.drop(["4000", "NODATA", "0"], axis=1, errors="ignore")
    return cm.loc[cm.columns]


def metrics(cm):
    raw = np.array(class_level(cm), dtype=float)
    diag = np.diag(raw)
    ref, est = raw.sum(axis=1), raw.sum(axis=0)
    pa = np.divide(diag, ref, out=np.zeros_like(diag), where=ref > 0)
    ua = np.divide(diag, est, out=np.zeros_like(diag), where=est > 0)
    f1 = np.divide(2 * pa * ua, pa + ua, out=np.zeros_like(diag), where=(pa + ua) > 0)
    return {
        "pixels": raw.sum(),
        "OA": diag.sum() / raw.sum() * 100,
        "weighted_F1": np.average(f1, weights=ref) * 100,
        "classes": list(class_level(cm).index),
        "PA": pa * 100, "UA": ua * 100,
    }


def main():
    codemapping = db.get_sql("select * from cropmapping.hcat4_hrl_mapping")
    tables = {}  # (pa, year) -> matrix
    for year in config.YEARS:
        for path in glob(str(config.CONFMAT_DIR / f"ConfMatrix.*_{year}.eurocrops.{SUBSET}.csv")):
            pa = Path(path).name.split(".")[1].rsplit("_", 1)[0]
            tables[(pa, year)] = cm_figures.load_table(path, codemapping)
    print(f"{len(tables)} paying agency x year tables")

    def pooled(keys):
        out = None
        for k in keys:
            out = tables[k] if out is None else out.add(tables[k], fill_value=0)
        return out.fillna(0)

    total_pixels = metrics(pooled(tables))["pixels"]
    rows = []
    for pa in sorted({k[0] for k in tables}):
        keys = [k for k in tables if k[0] == pa]
        years = sorted(k[1] for k in keys)
        m = metrics(pooled(keys))
        rows.append({"paying_agency": pa, "label": LABELS.get(pa, pa.upper()),
                     "years": f"{years[0]}-{years[-1]}" if len(years) > 1 else str(years[0]),
                     "n_years": len(years), "share_pixels": m["pixels"] / total_pixels * 100,
                     "OA": m["OA"], "weighted_F1": m["weighted_F1"]})
    for label, keys in (("All", list(tables)), ("All except FR", [k for k in tables if k[0] != "fr"])):
        m = metrics(pooled(keys))
        rows.append({"paying_agency": label, "label": label, "years": "2017-2023", "n_years": 7,
                     "share_pixels": m["pixels"] / total_pixels * 100,
                     "OA": m["OA"], "weighted_F1": m["weighted_F1"]})
    out = pd.DataFrame(rows).round({"share_pixels": 1, "OA": 1, "weighted_F1": 1})
    out.to_csv(config.VALIDATION_DIR / "accuracy_by_paying_agency.csv", index=False)
    print(out.to_string(index=False))

    # fruit (2310) user's and producer's accuracy by year, all agencies and without Spain
    fruit = []
    for year in config.YEARS:
        for label, keys in (("all", [k for k in tables if k[1] == year]),
                            ("without ES", [k for k in tables if k[1] == year and k[0] != "es"])):
            m = metrics(pooled(keys))
            i = m["classes"].index("2310")
            fruit.append({"year": year, "subset": label, "PA": m["PA"][i], "UA": m["UA"][i]})
    fruit = pd.DataFrame(fruit).round(1)
    fruit.to_csv(config.VALIDATION_DIR / "fruit_ua_by_year_without_es.csv", index=False)
    print(fruit.pivot(index="year", columns="subset", values=["UA", "PA"]).to_string())


if __name__ == "__main__":
    main()
