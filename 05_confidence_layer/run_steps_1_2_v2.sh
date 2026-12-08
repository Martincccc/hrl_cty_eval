#!/usr/bin/env bash
# Confidence-layer chain, v2 reference: steps 1 and 2 for all years.
#
# 1. Export the buffered parcels of all paying agency-years (database, 8 parallel queries,
#    largest tables first). Needs up to ~550 GB on the scratch disk for 2017-2023.
# 2. Year by year, rasterise them on the CTYGRA tiles (30 jobs), then delete that year's
#    parcel exports.
# 3. Step 2 on all reference rasters with GNU parallel (30 jobs).
# Every output is written under $HRL_SCRATCH_DIR/GSA_v2 and validation_zs_v11/HRLeval_CL_v2;
# the v1 outputs are not touched. Existing outputs are skipped, so the script can be rerun
# after an interruption.
#
# Usage (PG* variables set, see README):
#   nohup bash run_steps_1_2_v2.sh > run_steps_1_2_v2.log 2>&1 &
#   bash run_steps_1_2_v2.sh 2021 2022     # selected years only
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRATCH="${HRL_SCRATCH_DIR:-/scratch/clamart}/GSA_v2"
YEARS=("${@:-2017 2018 2019 2020 2021 2022 2023}")
YEARS=(${YEARS[*]})
export OMP_NUM_THREADS=1

python "$HERE/01_rasterize_reference_tiles.py" export --years "${YEARS[@]}" --db-jobs 8

for year in "${YEARS[@]}"; do
    python "$HERE/01_rasterize_reference_tiles.py" rasterize --years "$year" --jobs 30
    rm -f "$SCRATCH"/parcels/*_"$year".gpkg   # step 1 exits with an error if a tile failed
done

tail -n +2 "$SCRATCH/jobs_tiles_years.csv" | \
    parallel --colsep , -j 30 --joblog "$SCRATCH/step2_joblog.txt" \
        python "$HERE/02_accuracy_by_confidence.py" {1} {2}
echo "Done: $(ls "$SCRATCH"/GSA_CTY_*.tif | wc -l) reference rasters, step 2 log in $SCRATCH/step2_joblog.txt"
