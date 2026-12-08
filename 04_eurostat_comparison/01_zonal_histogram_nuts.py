#!/usr/bin/env python3
"""
Step 1 - Number of CTYGRA pixels per class in each NUTS 3 region (zonal histogram).

Manuscript : Section 2.4 ("Mapped crop areas were calculated from the number of 10 m CTY
             pixels assigned to each crop class within each reporting unit").
Source     : QGIS batch run of the "Zonal histogram" algorithm (native:zonalhistogram),
             parameters saved in data/HRL/CompStats/batch_zonal_stats.json (2026-08-21);
             the attribute tables were then exported to CSV. This script reproduces that
             batch run with PyQGIS (pattern of the former code/HRL/Compute_HRL_grid.py).

Inputs     : config.CTYGRA_MOSAIC (CTYGRA yearly mosaics)
             config.NUTS_ADMIN_GPKG, layer "admin" (NUTS 3 polygons; README.md, 'Data')
Outputs    : data/HRL/CompStats/zs_hrl_nuts_<year>.gpkg and zs_hrl_nuts_<year>_table.csv
             (one column "_<class>" per CTYGRA class, pixel counts).
             NOTE: the tables used for the manuscript (Aug. 2026) were moved afterwards to
             CompStats/old/, which is what 02_compare_eurostat.py reads by default.

Requirements: QGIS >= 3.34 with its Python bindings, GDAL (ogr2ogr).

Usage      : python3 01_zonal_histogram_nuts.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config  # noqa: E402
from common.log import log, run  # noqa: E402

sys.path.append("/usr/share/qgis/python/plugins/")
from qgis.core import (  # noqa: E402
    QgsApplication,
    QgsFeatureRequest,
    QgsProcessingFeatureSourceDefinition,
)


def main():
    qgs = QgsApplication([], False)
    qgs.initQgis()
    import processing  # noqa: E402
    from processing.core.Processing import Processing  # noqa: E402

    Processing.initialize()
    out_dir = config.ensure_dir(config.COMPSTATS_DIR)
    vector = f"{config.NUTS_ADMIN_GPKG}|layername={config.NUTS_ADMIN_LAYER}"

    for year in config.YEARS:
        out_gpkg = out_dir / f"zs_hrl_nuts_{year}.gpkg"
        log(f"zonal histogram {year}")
        processing.run(
            "native:zonalhistogram",
            {
                "INPUT_RASTER": config.CTYGRA_MOSAIC.format(prod=config.PRODUCT, year=year),
                "RASTER_BAND": 1,
                "INPUT_VECTOR": QgsProcessingFeatureSourceDefinition(
                    vector,
                    selectedFeaturesOnly=False,
                    featureLimit=-1,
                    flags=QgsProcessingFeatureSourceDefinition.FlagOverrideDefaultGeometryCheck,
                    geometryCheck=QgsFeatureRequest.GeometrySkipInvalid,
                ),
                "COLUMN_PREFIX": "_",
                "OUTPUT": str(out_gpkg),
            },
        )
        # attribute table only (no geometry)
        run(f"ogr2ogr -f CSV {out_dir / f'zs_hrl_nuts_{year}_table.csv'} {out_gpkg}")

    qgs.exitQgis()


if __name__ == "__main__":
    main()
