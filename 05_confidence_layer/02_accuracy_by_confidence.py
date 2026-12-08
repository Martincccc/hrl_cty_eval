#!/usr/bin/env python3
"""
Step 2 - Reference / mapped pixel counts per crop class and confidence value (one tile-year).

Manuscript : Section 2.5 / Results 3.4: input of the reliability diagrams (UA per confidence bin).
Source     : code/HRL/Overall_Accuracy_binCL.py (2026-07-01)

For each 1 km block of the tile (100 x 100 pixels) and each (class, CTYGRACL value):
  tp          pixels with reference == CTYGRA == class
  ref_pixels  reference pixels of the class
  est_pixels  CTYGRA pixels of the class
Only pixels with a reference label are used, so user's accuracy (tp / est_pixels) refers to
declared parcels, as in the accuracy assessment. Reference code 4000 (grassland without
temporary/permanent distinction) is excluded, as in the class-level confusion matrices
(Section 2.3). CTYGRACL is the confidence (0-100) of the class retained in CTYGRA.

v2: every (block, class, confidence) seen as reference or as mapped
class is kept, so CTYGRA pixels of a class are counted even where no reference pixel of that
class has the same confidence value in the block (the original left joins dropped them).
The counts are computed for the whole tile at once (np.bincount on a block/class/confidence
key) instead of one pandas group-by per 1 km block; the output format is unchanged. The v1
outputs (config.CL_ACCURACY_FEATHER) are kept; existing v2 outputs are skipped.

Inputs     : config.GSA_TILE_V2 (step 1), config.CTYGRA_TILE (CTYGRA and CTYGRACL)
Output     : config.CL_ACCURACY_FEATHER_V2  OA_<tile>_<year>_by_grid_crop_confidence.feather

Usage      : python 02_accuracy_by_confidence.py E41N32 2023
             # all tile-years (GNU parallel):
             tail -n +2 "$HRL_SCRATCH_DIR/GSA_v2/jobs_tiles_years.csv" | \\
                 parallel --colsep , -j 30 python 02_accuracy_by_confidence.py {1} {2}
"""

import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config  # noqa: E402

PIXELS_PER_KM = 100  # 1000 m / 10 m
EXCLUDED_REF = (0, 4000)  # no reference / undifferentiated grassland
N_CONF = 101  # confidence values 0-100
COLUMNS = ["grid_id", "crop_code", "confidence", "tp", "ref_pixels", "est_pixels"]


def make_grid_id(tile_e, tile_n, grid_col, grid_row):
    """1 km cell id. HRL tile E41N32 = lower-left corner (4100 km, 3200 km); rows count downwards."""
    east = tile_e * 100 + grid_col
    north = tile_n * 100 + (99 - grid_row)
    return f"E{east:04d}N{north:04d}"


def tile_counts(ref, est, conf, tile_e, tile_n):
    """Counts per (1 km block, class, confidence) for one tile; complete blocks only."""
    n_rows, n_cols = ref.shape[0] // PIXELS_PER_KM, ref.shape[1] // PIXELS_PER_KM
    height, width = n_rows * PIXELS_PER_KM, n_cols * PIXELS_PER_KM
    ref, est, conf = ref[:height, :width], est[:height, :width], conf[:height, :width]

    valid = ~np.isin(ref, EXCLUDED_REF) & (conf >= 0) & (conf <= 100)
    if not valid.any():
        return pd.DataFrame(columns=COLUMNS)
    block_grid = ((np.arange(height, dtype=np.int64) // PIXELS_PER_KM)[:, None] * n_cols
                  + (np.arange(width, dtype=np.int64) // PIXELS_PER_KM)[None, :])
    block = block_grid[valid]
    del block_grid
    ref_v, est_v = ref[valid].astype(np.int64), est[valid].astype(np.int64)
    conf_v = conf[valid].astype(np.int64)

    classes = np.union1d(ref_v, est_v)
    n_classes = len(classes)
    n_bins = n_rows * n_cols * n_classes * N_CONF
    base = block * n_classes
    key_ref = (base + np.searchsorted(classes, ref_v)) * N_CONF + conf_v
    key_est = (base + np.searchsorted(classes, est_v)) * N_CONF + conf_v
    ref_pixels = np.bincount(key_ref, minlength=n_bins)
    est_pixels = np.bincount(key_est, minlength=n_bins)
    tp = np.bincount(key_ref[ref_v == est_v], minlength=n_bins)

    keep = np.flatnonzero((ref_pixels > 0) | (est_pixels > 0))
    confidence = keep % N_CONF
    class_block = keep // N_CONF
    crop_code = classes[class_block % n_classes]
    block_id = class_block // n_classes
    grid_ids = np.array([make_grid_id(tile_e, tile_n, b % n_cols, b // n_cols) for b in range(n_rows * n_cols)])
    result = pd.DataFrame({
        "grid_id": grid_ids[block_id],
        "crop_code": crop_code,
        "confidence": confidence,
        "tp": tp[keep].astype(np.uint32),
        "ref_pixels": ref_pixels[keep].astype(np.uint32),
        "est_pixels": est_pixels[keep].astype(np.uint32),
    })
    return result[result["crop_code"] != 0]  # CTYGRA 0 = not mapped, not a class


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    tile, year = sys.argv[1], int(sys.argv[2])
    match = re.match(r"E(\d+)N(\d+)", tile)
    if match is None:
        raise ValueError(f"Invalid tile format: {tile} (expected E41N32)")
    tile_e, tile_n = int(match.group(1)), int(match.group(2))

    out_file = Path(config.CL_ACCURACY_FEATHER_V2.format(tile=tile, year=year))
    if out_file.exists():
        print(f"Skipped (exists): {out_file}")
        return
    ref_file = config.GSA_TILE_V2.format(tile=tile, year=year)
    est_file = config.CTYGRA_TILE.format(prod="CTYGRA", year=year, tile=tile)
    conf_file = config.CTYGRA_TILE.format(prod="CTYGRACL", year=year, tile=tile)

    with rasterio.open(ref_file) as ref_ds, rasterio.open(est_file) as est_ds, rasterio.open(conf_file) as conf_ds:
        assert ref_ds.width == est_ds.width == conf_ds.width
        assert ref_ds.height == est_ds.height == conf_ds.height
        assert ref_ds.transform == est_ds.transform == conf_ds.transform
        result = tile_counts(ref_ds.read(1), est_ds.read(1), conf_ds.read(1), tile_e, tile_n)

    result = result.sort_values(["grid_id", "crop_code", "confidence"]).reset_index(drop=True)
    config.ensure_dir(out_file.parent)
    tmp = out_file.with_suffix(".tmp.feather")
    result.to_feather(tmp)
    os.replace(tmp, out_file)  # complete files only: an interrupted job is redone


if __name__ == "__main__":
    main()
