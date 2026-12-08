#!/usr/bin/env python3
"""
Step 5 - Under- and overconfidence of the CTYCL per class, and retention at a naive 0.90 threshold.

Manuscript : Sect. 3.4, 4.4 and Conclusions (the CTYCL is underconfident for most crop classes:
             UA above the mean confidence; filtering at 0.90 instead of C90 would discard most
             of the correctly classified pixels).
Inputs     : config.CL_ACCURACY_FEATHER_V2 outputs of 02_accuracy_by_confidence.py
             config.C90_CSV_V2 (Table 4, 03_reliability_diagrams_c90.py)
Output     : config.CL_ACCURACY_DIR_V2/underconfidence_by_class.csv

Per class, 2017-2023 pooled, all mapped pixels with a valid confidence (0-100):
    UA                user's accuracy
    mean_confidence   mean CTYCL of the mapped pixels (%)
    pct_underconf     share of the mapped pixels in 0.05 bins whose UA exceeds the bin centre
    kept_at_090       share of the mapped pixels with a confidence >= 0.90
    kept_at_C90       share retained at C90 (Table 4)

Usage      : python 05_underconfidence.py
"""

import sys
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config  # noqa: E402


def counts(path):
    d = pd.read_feather(path, columns=["crop_code", "confidence", "tp", "est_pixels"], use_threads=False)
    d = d[(d.confidence >= 0) & (d.confidence <= 100)]
    return d.groupby(["crop_code", "confidence"])[["tp", "est_pixels"]].sum()


def main():
    files = sorted(glob(str(config.CL_ACCURACY_DIR_V2 / "OA_*_by_grid_crop_confidence.feather")))
    c = pd.concat(Parallel(n_jobs=4)(delayed(counts)(f) for f in files)).groupby(level=[0, 1]).sum().reset_index()
    c90 = pd.read_csv(config.C90_CSV_V2)[["crop_code", "crop_name", "conf_at_90acc", "share_retained"]]
    rows = []
    for code, g in c.groupby("crop_code"):
        est, tp = g.est_pixels.to_numpy(float), g.tp.to_numpy(float)
        conf = g.confidence.to_numpy(float) / 100
        if est.sum() == 0:
            continue
        bins = pd.DataFrame({"b": np.minimum(g.confidence.to_numpy() // 5, 19), "tp": tp, "est": est}).groupby("b").sum()
        centre = (bins.index.to_numpy() * 5 + 2.5) / 100
        under = bins.est.to_numpy()[(bins.tp / bins.est).to_numpy() > centre].sum() / bins.est.sum()
        rows.append({"crop_code": code, "UA": tp.sum() / est.sum() * 100,
                     "mean_confidence": (conf * est).sum() / est.sum() * 100, "pct_underconf": under * 100,
                     "kept_at_090": est[conf >= 0.9].sum() / est.sum() * 100})
    out = pd.DataFrame(rows).merge(c90, on="crop_code", how="left")
    out["kept_at_C90"] = out.pop("share_retained") * 100
    out = out.round({"UA": 1, "mean_confidence": 1, "pct_underconf": 1, "kept_at_090": 1, "kept_at_C90": 1, "conf_at_90acc": 3})
    out.to_csv(config.CL_ACCURACY_DIR_V2 / "underconfidence_by_class.csv", index=False)
    print(out.to_string(index=False))
    crops = out[out.crop_code < 3000]
    print(f"\ncrop classes with UA > mean confidence: {(crops.UA > crops.mean_confidence).sum()} of {len(crops)}")


if __name__ == "__main__":
    main()
