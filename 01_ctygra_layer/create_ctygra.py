#!/usr/bin/env python3
"""
Build the CTYGRA layer and its merged confidence layer (CTYGRACL) for one tile.

Manuscript : Section 2.1, Algorithm 1 (CTY-HER-GRA merge) and the paragraph on the
             merged confidence layer ("Hereafter, CTYCL refers to this merged layer").
Source     : code/HRL/Create_CTYGRA.py (2026-06-25)

Inputs     : CLMS HRL tiles CTY, CTYCL, GRA, GRACL, HER   (config.HRL_TILED_DIR)
Outputs    : CTYGRA and CTYGRACL tiles, int16, 2017-2024     (config.CTYGRA_TILE)

Decision rule (per pixel and year):
    CTY > 0                       -> CTY        ; confidence = CTYCL
    HER == 1 and GRA == 1         -> 4200       ; confidence = GRACL  (permanent grassland)
    HER == 1 and GRA != 1         -> 4100       ; GRACL = flag 253, i.e. no confidence (temporary grassland)
         ... only where CTY > 0 in at least one year 2017-2024
    HER != 1 and GRA == 1         -> 4200       ; confidence = GRACL  ("theoretically anomalous")
    otherwise                     -> 0

Usage:
    python create_ctygra.py E41N32
    # all tiles (as run for the paper, GNU parallel):
    parallel -j 50 python create_ctygra.py {} :::: "$HRL_TILE_LIST"
"""

import sys
from glob import glob
from pathlib import Path

import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config  # noqa: E402


def hrl_tile_path(prod, year, tile):
    """Path of a CLMS HRL tile; exactly one release (R00/R01/...) must exist."""
    pattern = str(config.HRL_TILED_DIR / config.HRL_TILE_PATTERN.format(prod=prod, year=year, tile=tile))
    paths = glob(pattern)
    if len(paths) != 1:
        raise FileNotFoundError(f"Expected one file for {pattern}, found {len(paths)}")
    return paths[0]


def arable_mask(tile):
    """Pixels classified as a crop (CTY > 0) in at least one year 2017-2024."""
    count = None
    for year in config.CTYGRA_YEARS:
        with rasterio.open(hrl_tile_path("CTY", year, tile)) as ds:
            is_crop = (ds.read(1) > 0).astype(np.int8)
        count = is_crop if count is None else count + is_crop
    return count > 0


def process_year(tile, year, mask_arable):
    paths = {prod: hrl_tile_path(prod, year, tile) for prod in ("CTY", "GRA", "HER", "CTYCL", "GRACL")}

    with rasterio.open(paths["CTY"]) as cty_ds:
        cty = cty_ds.read(1)
        profile = cty_ds.profile.copy()
    data = {}
    for prod in ("GRA", "HER", "CTYCL", "GRACL"):
        with rasterio.open(paths[prod]) as ds:
            data[prod] = ds.read(1)
    gra, her, ctycl, gracl = data["GRA"], data["HER"], data["CTYCL"], data["GRACL"]

    out = np.zeros(cty.shape, dtype=np.int16)    # CTYGRA (CTY nodata 65535 becomes -1, excluded downstream)
    out_cl = np.zeros(cty.shape, dtype=np.int16)  # CTYGRACL

    # if CTY > 0: CTY
    mask_cty = cty > 0
    out[mask_cty] = cty[mask_cty]
    out_cl[mask_cty] = ctycl[mask_cty]

    # elif HER == 1
    mask_her = (cty <= 0) & (her == 1)
    #   if GRA == 1: permanent grassland
    mask_her_gra = mask_her & (gra == 1)
    out[mask_her_gra] = 4200
    out_cl[mask_her_gra] = gracl[mask_her_gra]
    #   else: temporary grassland -- restricted to the multi-year crop mask.
    #   Where GRA = 0, GRACL is the flag 253 (outside 0-100): 4100 pixels get no confidence value.
    mask_her_nogra = mask_her & (gra != 1) & mask_arable
    out[mask_her_nogra] = 4100
    out_cl[mask_her_nogra] = gracl[mask_her_nogra]

    # elif GRA == 1: permanent grassland (should not occur)
    mask_gra_only = (cty <= 0) & (her != 1) & (gra == 1)
    out[mask_gra_only] = 4200
    out_cl[mask_gra_only] = gracl[mask_gra_only]

    # else: 0 (default)

    profile.update(dtype=rasterio.int16, count=1, compress="lzw")
    for prod, array in (("CTYGRA", out), ("CTYGRACL", out_cl)):
        out_path = Path(config.CTYGRA_TILE.format(prod=prod, year=year, tile=tile))
        config.ensure_dir(out_path.parent)
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(array, 1)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    tile = sys.argv[1]
    mask_arable = arable_mask(tile)
    for year in config.CTYGRA_YEARS:
        process_year(tile, year, mask_arable)
    print(f"{tile} DONE")


if __name__ == "__main__":
    main()
