#!/bin/sh
# -----------------------------------------------------------------------------
# Mosaic the CTYGRA (or CTYGRACL) tiles of one year into a single GeoTIFF.
#
# Manuscript : Section 2.1 (CTYGRA product). The mosaics are the input of the
#              parcel zonal statistics (03_accuracy_assessment/01_zonal_stats_parcels.py)
#              and of the NUTS zonal histogram (04_eurostat_comparison/01_zonal_histogram_nuts.py).
# Source     : code/HRL/Mosaic_CTYGRA.sh (2026-06-25)
#
# Input  : $HRL_SCRATCH_DIR/<PRODUCT>/CLMS_HRLVLCC_<PRODUCT>_S<YEAR>_R10m_<TILE>_03035_V01_Rxx.tif
# Output : $HRL_SCRATCH_DIR/CLMS_HRLVLCC_<PRODUCT>_S<YEAR>_R10m_03035_V01_Rxx.vrt
#          $HRL_SCRATCH_DIR/CLMS_HRLVLCC_<PRODUCT>_S<YEAR>_R10m_03035_V01_Rxx_mosaic.tif
#
# Usage  : ./mosaic_ctygra.sh CTYGRA 2017
#          # all years, both products (as run for the paper):
#          parallel -j 8 ./mosaic_ctygra.sh {1} {2} ::: CTYGRA CTYGRACL ::: 2017 2018 2019 2020 2021 2022 2023 2024
# -----------------------------------------------------------------------------
set -eu

PRODUCT="${1:?Usage: $0 <CTYGRA|CTYGRACL> <year>}"
YEAR="${2:?Usage: $0 <CTYGRA|CTYGRACL> <year>}"
SCRATCH="${HRL_SCRATCH_DIR:-/scratch/clamart}"

gdalbuildvrt \
  "${SCRATCH}/CLMS_HRLVLCC_${PRODUCT}_S${YEAR}_R10m_03035_V01_Rxx.vrt" \
  "${SCRATCH}/${PRODUCT}"/CLMS_HRLVLCC_${PRODUCT}_S${YEAR}_R10m_*_03035_V01_Rxx.tif

gdal_translate \
  -of GTiff \
  -co COMPRESS=DEFLATE \
  -co TILED=YES \
  -co BIGTIFF=IF_SAFER \
  "${SCRATCH}/CLMS_HRLVLCC_${PRODUCT}_S${YEAR}_R10m_03035_V01_Rxx.vrt" \
  "${SCRATCH}/CLMS_HRLVLCC_${PRODUCT}_S${YEAR}_R10m_03035_V01_Rxx_mosaic.tif"
