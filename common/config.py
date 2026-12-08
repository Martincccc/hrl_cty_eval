"""
Central configuration of the processing chain.

Every data input / output used by the scripts is defined here, so that no data
location is hard-coded elsewhere. Data are NOT stored in this repository: all
paths point to the JRC Big Data Analytics Platform (EOS storage and the /scratch
disk of the processing nodes). See README.md ("Data") for a description of each
dataset.

Any path can be overridden with an environment variable (name given between
brackets), e.g.  ``export HRL_SCRATCH_DIR=/scratch/myuser``.
"""

import os
from pathlib import Path


def _path(env_name, default):
    return Path(os.environ.get(env_name, default))


# -----------------------------------------------------------------------------
# Code & figures
# -----------------------------------------------------------------------------
SCRIPTS_DIR = Path(__file__).resolve().parents[1]
# Manuscript figures are written to `figures/` in this repository (not tracked by git),
# with the file names used in the manuscript.
FIGURES_DIR = _path("HRL_FIGURES_DIR", SCRIPTS_DIR / "figures")

# -----------------------------------------------------------------------------
# Analysis settings
# -----------------------------------------------------------------------------
EXPERIMENT = "v11"                      # processing version used in the manuscript
PRODUCT = "CTYGRA"                      # evaluated product (CTY + GRA + HER merge)
YEARS = list(range(2017, 2024))         # evaluated period (2017-2023)
CTYGRA_YEARS = list(range(2017, 2025))  # CTYGRA was produced for 2017-2024 (temporary grassland rule)

# -----------------------------------------------------------------------------
# Inputs: CLMS HRL products (10 m tiles, EPSG:3035)
# -----------------------------------------------------------------------------
HRL_TILED_DIR = _path(
    "HRL_TILED_DIR",
    "/eos/jeodpp/data/projects/REFOCUS/data/CLMS_HRLS/sync_consolidated/tiled",
)
# prod in {CTY, CTYCL, GRA, GRACL, HER}; one release (R00/R01) per tile is expected
HRL_TILE_PATTERN = "{prod}/CLMS_HRLVLCC_{prod}_S{year}_R10m_{tile}_03035_V01_R*.tif"

# Ancillary files kept next to the original (non-cleaned) scripts
LEGACY_CODE_DIR = _path(
    "HRL_LEGACY_CODE_DIR", "/eos/jeodpp/data/projects/REFOCUS/clamart/code/HRL"
)
TILE_LIST = _path("HRL_TILE_LIST", LEGACY_CODE_DIR / "all_tiles_3035noisland.txt")
HRL_CODES_CSV = LEGACY_CODE_DIR / "HRL_codes.csv"          # class aggregation levels
HRL_SHORTNAME_CSV = LEGACY_CODE_DIR / "HRL_ShortName.csv"  # abbreviated class names
GRID_10K_GEOJSON = LEGACY_CODE_DIR / "grid_10k_arableland.geojson"  # GISCO 10 km grid
NUTS2021_GEOJSON = LEGACY_CODE_DIR / "NUTS_RG_20M_2021_3035.geojson"  # GISCO NUTS 2021
NUTS2024_GEOJSON = LEGACY_CODE_DIR / "NUTS_RG_20M_2024_3035.geojson"  # GISCO NUTS 2024

# -----------------------------------------------------------------------------
# Scratch disk of the processing nodes (large intermediate rasters)
# -----------------------------------------------------------------------------
SCRATCH_DIR = _path("HRL_SCRATCH_DIR", "/scratch/clamart")

# CTYGRA / CTYGRACL tiles (01_ctygra_layer/create_ctygra.py)
CTYGRA_TILE = str(SCRATCH_DIR / "{prod}" / "CLMS_HRLVLCC_{prod}_S{year}_R10m_{tile}_03035_V01_Rxx.tif")
# CTYGRA / CTYGRACL mosaics (01_ctygra_layer/mosaic_ctygra.sh)
CTYGRA_MOSAIC = str(SCRATCH_DIR / "CLMS_HRLVLCC_{prod}_S{year}_R10m_03035_V01_Rxx_mosaic.tif")
# temporary files of the parcel zonal statistics (03_accuracy_assessment/01_...)
ZONAL_TMP_DIR = SCRATCH_DIR / "HRL"
# rasterised EuroCrops reference per tile (05_confidence_layer/01_...)
GSA_TILE_DIR = SCRATCH_DIR / "GSA"
GSA_TILE = str(GSA_TILE_DIR / "GSA_CTY_{tile}_{year}.tif")
GSA_JOBS_CSV = GSA_TILE_DIR / "jobs_tiles_years.csv"
# v2: parcels with a 10 m inward buffer, training parcels removed.
# Written next to the v1 rasters above, which are kept as produced for the submitted manuscript.
GSA_TILE_DIR_V2 = SCRATCH_DIR / "GSA_v2"
GSA_PARCELS_V2 = str(GSA_TILE_DIR_V2 / "parcels" / "{pa}_{year}.gpkg")  # buffered parcels per paying agency
GSA_TILE_V2 = str(GSA_TILE_DIR_V2 / "GSA_CTY_{tile}_{year}.tif")
GSA_JOBS_CSV_V2 = GSA_TILE_DIR_V2 / "jobs_tiles_years.csv"

# -----------------------------------------------------------------------------
# Project data on EOS (tables, statistics, intermediate figures)
# -----------------------------------------------------------------------------
DATA_DIR = _path("HRL_DATA_DIR", "/eos/jeodpp/data/projects/REFOCUS/clamart/data/HRL")
VALIDATION_DIR = DATA_DIR / f"validation_zs_{EXPERIMENT}"

# 02_reference_data: declared area per paying agency, year, original crop code and class
TABLE2_AREAS_CSV = VALIDATION_DIR / "table2_reference_areas.csv"

# 03_accuracy_assessment
PARCEL_ZONAL_FEATHER = str(VALIDATION_DIR / "feather" / ("{table}_" + PRODUCT + ".feather"))
CONFMAT_DIR = VALIDATION_DIR / "ConfMatCsv"
CONFMAT_CSV = str(CONFMAT_DIR / "ConfMatrix.{table}.eurocrops.{subset}.csv")
CONFMAT_GRID_CSV = str(CONFMAT_DIR / "ConfMatrix.{table}.eurocrops.{subset}.grid.csv")
CM_FIG_DIR = VALIDATION_DIR / "conf_matrix_heatmap_simple"  # all confusion matrices + metric CSVs
F1_GRID_CSV = VALIDATION_DIR / "f1_HLR_allyear.csv"          # F1 per 10 km cell, crop and year
F1_GRID_MAP_DIR = VALIDATION_DIR / "f1gridmap"               # one PNG per crop and year
F1_STABILITY_MAP_DIR = VALIDATION_DIR / "f1stabilitymap"     # one PNG per crop

# 04_eurostat_comparison
COMPSTATS_DIR = DATA_DIR / "CompStats"
EUROSTAT_APRO_CSV = DATA_DIR / "apro_cpshr__custom_22439707_linear_2_0.csv"
EUROSTAT_GUIDE_CSV = COMPSTATS_DIR / "comp_hrl_estat_guide.csv"  # CTY <-> AGRIPROD cross-walk
# NUTS 3 polygons used for the zonal histogram (only available on /scratch, see README)
NUTS_ADMIN_GPKG = _path("HRL_NUTS_ADMIN_GPKG", SCRATCH_DIR / "admin_compe_hrl_estat.gpkg")
NUTS_ADMIN_LAYER = "admin"
# CTYGRA pixel counts per NUTS unit. The manuscript figures (Aug. 2026) were built from the
# tables now stored in CompStats/old/ (see README.md, section 5).
NUTS_ZONAL_GPKG = str(COMPSTATS_DIR / "old" / "zs_hrl_nuts_{year}.gpkg")
NUTS_ZONAL_TABLE = os.environ.get(
    "HRL_NUTS_ZONAL_TABLE", str(COMPSTATS_DIR / "old" / "zs_hrl_nuts_{year}_table.csv")
)
EUROSTAT_STATS_CSV = COMPSTATS_DIR / "comp_hrl_estat_scatter_stats.csv"
EUROSTAT_PAIRS_CSV = COMPSTATS_DIR / "comp_hrl_estat_pairs.csv"

# 05_confidence_layer
CL_ACCURACY_DIR = VALIDATION_DIR / "HRLeval_CL"
CL_ACCURACY_FEATHER = str(CL_ACCURACY_DIR / "OA_{tile}_{year}_by_grid_crop_confidence.feather")
C90_CSV = VALIDATION_DIR / "confidence_at_90_accuracy.csv"
# v2: counts from the v2 reference rasters with the corrected
# mapped-pixel counts. The v1 outputs above (HRLeval_CL/) are kept unchanged.
CL_ACCURACY_DIR_V2 = VALIDATION_DIR / "HRLeval_CL_v2"
CL_ACCURACY_FEATHER_V2 = str(CL_ACCURACY_DIR_V2 / "OA_{tile}_{year}_by_grid_crop_confidence.feather")
CL_FIG_DIR_V2 = CL_ACCURACY_DIR_V2 / "figures"  # draft figures, copied to FIGURES_DIR after review
C90_CSV_V2 = CL_ACCURACY_DIR_V2 / "confidence_at_90_accuracy.csv"

# -----------------------------------------------------------------------------
# Manuscript figures (file names as used in the LaTeX source)
# -----------------------------------------------------------------------------
FIG = {
    "confusion_matrix": FIGURES_DIR / "CM.All.Full.row.EurocropsV220172023.notrainingset.png",
    "confusion_matrix_groups": FIGURES_DIR / "CM.Level1.NoUndefined.row.EurocropsV220172023.notrainingset.png",  # Fig. S1
    "f1_by_year": FIGURES_DIR / "crop_f1_by_year.png",
    "eurostat_scatter_1": FIGURES_DIR / "crop_comparison_1.png",
    "eurostat_scatter_2": FIGURES_DIR / "crop_comparison_2.png",
    "eurostat_r2_maps": FIGURES_DIR / "R2maps_all_crops.png",
    "eurostat_rrmse": FIGURES_DIR / "rrmse_heatmaps.png",
    "ua_vs_cl_years": FIGURES_DIR / "UA_vs_CL_7years.png",
    "ua_vs_cl_pooled": FIGURES_DIR / "UA_vs_CL_allyears.png",
    # f1_map_0_*.png and f1stabilitymap_*.png are named in 06_combine_f1_maps.py
}


def ensure_dir(path):
    """Create `path` (a directory) if needed and return it as a Path."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
