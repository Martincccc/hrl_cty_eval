# hrl_cty_eval

Code for the paper

> Claverie, M., See, L., Urraca, R., Iordanov, M., Martinez-Sanchez, L., d'Andrimont, R., Van der Velde, M.
> *Evaluation of the Copernicus High Resolution Layer crop type and grassland maps (2017–2023) and their confidence layers.*
> Submitted to *Remote Sensing of Environment*.

The scripts evaluate the annual crop type maps (CTY) of the Copernicus Land Monitoring Service (CLMS)
High Resolution Layer (HRL) Croplands and their confidence layer (CTYCL) for 2017–2023. The analysis has four parts:

1. **CTYGRA layer.** CTY is merged with the HRL Grasslands layers HER and GRA into one map of crops and of temporary
   and permanent grassland (Sect. 2.1, Algorithm 1).
2. **Accuracy assessment.** The map is compared with the parcel declarations of EuroCrops 2.0 at pixel level, for Europe
   as a whole, per year and per 10 km grid cell (Sect. 2.3, results in 3.1–3.2).
3. **Comparison with Eurostat.** Mapped crop areas are compared with the Eurostat crop statistics per NUTS region
   (Sect. 2.4, results in 3.3).
4. **Confidence layer.** Reliability diagrams per crop class and the class-specific threshold C90 (Sect. 2.5, results
   in 3.4).

**No data are stored in this repository.** All inputs and outputs are defined in [`common/config.py`](common/config.py)
and described in [Data](#5-data). The processing was run on the JRC Big Data Analytics Platform (BDAP) and uses a PostGIS
database that holds the EuroCrops 2.0 parcels.

## 1. Structure

The folders follow the sections of *Materials and methods*. Scripts are numbered in run order.

| Folder | Paper | Scripts |
|---|---|---|
| [`common/`](common) | – | `config.py` (all paths and settings), `db.py` (PostGIS access), `log.py` |
| [`01_ctygra_layer/`](01_ctygra_layer) | 2.1, Algorithm 1 | `create_ctygra.py` → `mosaic_ctygra.sh` |
| [`02_reference_data/`](02_reference_data) | 2.2, Table 2 | `table2_eurocrops_areas.py` |
| [`03_accuracy_assessment/`](03_accuracy_assessment) | 2.3 → 3.1, 3.2, 4.1, 4.2 | `01_` … `08_` |
| [`04_eurostat_comparison/`](04_eurostat_comparison) | 2.4 → 3.3, 4.3 | `01_` … `04_` |
| [`05_confidence_layer/`](05_confidence_layer) | 2.5 → 3.4, 4.4 | `01_` … `05_`, `run_steps_1_2_v2.sh` |

```mermaid
flowchart LR
    HRL[HRL tiles<br>CTY, CTYCL, HER, GRA, GRACL] --> A[01 create_ctygra<br>mosaic_ctygra]
    A --> B1[03/01 pixel counts<br>per parcel]
    GSA[(EuroCrops 2.0<br>PostGIS)] --> B1
    B1 --> B2[03/02 confusion<br>matrices]
    B2 --> B3[03/03–03/08<br>metrics, figures]
    A --> C1[04/01 pixel counts<br>per NUTS region]
    EST[Eurostat<br>AGRIPROD] --> C2
    C1 --> C2[04/02–04/04<br>comparison, figures]
    A --> D1[05/01–05/02 counts per<br>class and confidence]
    GSA --> D1
    D1 --> D2[05/03–05/05<br>reliability, C90]
```

## 2. What each script does

The **processing** scripts read the 10 m rasters and the database and write intermediate tables. They are slow and need the
BDAP storage. The **results** scripts compute the reported metrics, tables and figures from these intermediate tables, so
they can be re-run on their own. "DB" means that the script queries the PostGIS database.

### Processing

| Script | What it does | Output |
|---|---|---|
| `01_ctygra_layer/create_ctygra.py` | Applies Algorithm 1 to one tile and year: CTY class where CTY > 0, otherwise permanent grassland (GRA), otherwise temporary grassland (HER, only where a crop was mapped in at least one year of 2017–2024); builds the merged confidence layer from CTYCL and GRACL | CTYGRA and CTYGRACL tiles |
| `01_ctygra_layer/mosaic_ctygra.sh` | Mosaics the tiles of one product and year (GDAL) | yearly mosaics |
| `03_accuracy_assessment/01_zonal_stats_parcels.py` | Counts the CTYGRA pixels of each class inside every parcel, after a 10 m inward buffer (DB) | pixel counts per parcel |
| `03_accuracy_assessment/02_confusion_matrices.py` | Joins the counts with the reference labels (crop code → HCAT4), flags parcels that contain a training sample of the same year, assigns parcels to 10 km cells, and sums the counts (DB) | confusion matrices per paying agency and year, also per 10 km cell |
| `04_eurostat_comparison/01_zonal_histogram_nuts.py` | Counts the CTYGRA pixels of each class per NUTS 3 region (PyQGIS zonal histogram) | pixel counts per NUTS 3 region |
| `05_confidence_layer/01_rasterize_reference_tiles.py` | Rasterises the buffered reference parcels, training parcels excluded, on the 10 m tile grid (DB) | reference rasters per tile and year |
| `05_confidence_layer/02_accuracy_by_confidence.py` | Counts correct, reference and mapped pixels per class and confidence value, per 1 km block | counts per tile and year |
| `05_confidence_layer/run_steps_1_2_v2.sh` | Runs the two previous steps for all tiles and years (GNU parallel) | – |

### Results, tables and figures

| Script | What it does | Paper |
|---|---|---|
| `02_reference_data/table2_eurocrops_areas.py` | Declared crop area of the reference data per country (DB) | Table 2 |
| `03_accuracy_assessment/03_confusion_matrix_figures.py` | Sums the matrices by year and over 2017–2023; computes OA, PA, UA, F1 and weighted F1 for the detailed classes and the crop groups; plots the matrices (DB) | Fig. 1, Fig. S1, Tables 3, S1; "current" values of Tables 5–7 |
| `03_accuracy_assessment/04_f1_by_year_figure.py` | Annual F1 per class, OA and weighted F1 | Fig. 4 |
| `03_accuracy_assessment/05_grid_f1_maps.py` | F1 per 10 km cell, class and year; its coefficient of variation over the years; one map per class (DB) | panels of Figs. 2, 3, S2, S3 |
| `03_accuracy_assessment/06_combine_f1_maps.py` | Assembles the per-class maps into the figures | Figs. 2, 3, S2, S3 |
| `03_accuracy_assessment/07_accuracy_by_paying_agency.py` | OA and weighted F1 per paying agency and pooled without France; fruit accuracy without Spain (DB) | Table S5; Sect. 2.3, Limitations |
| `03_accuracy_assessment/08_yearly_grassland_unclassified_training.py` | Temporary grassland per year; OA and weighted F1 without the unclassified classes; accuracy and number of training samples per year (DB) | Sect. 3.1, 3.2, 4.1, 4.2 |
| `04_eurostat_comparison/02_compare_eurostat.py` | Matches CTYGRA areas with the Eurostat areas at the NUTS level of each crop and country; pooled R², RMSE, bias; within-unit R² maps; RRMSE by country and year | Figs. 5–8; Sect. 3.3; Table 8 (CTYGRA column) |
| `04_eurostat_comparison/03_eurostat_sensitivity.py` | Pooled statistics for the EU27 only and for NUTS 2 units only | Table S6 |
| `04_eurostat_comparison/04_temporal_agreement_and_flags.py` | Within-unit R², interannual CV and anomaly RMSE per crop; share of flagged Eurostat values | Table S7; Sect. 2.4, 3.3, 4.3 |
| `05_confidence_layer/03_reliability_diagrams_c90.py` | User's accuracy per confidence bin, per year and pooled; C90 threshold, UA and share of pixels retained at C90 | Figs. 9, 10; Table 4 |
| `05_confidence_layer/04_fruit_confidence_by_country.py` | UA of fruit pixels with confidence ≥ 0.8 per year, with and without Spain | Sect. 3.4, 4.4 |
| `05_confidence_layer/05_underconfidence.py` | Under- and overconfidence per class; pixels retained at 0.90 compared with C90 | Sect. 3.4, 4.4, Conclusions |

## 3. Figures and tables of the paper

Figures are written to `figures/` (created on first run, not tracked by git) under the file names used in the paper.
Set `HRL_FIGURES_DIR` to write them elsewhere.

| Figure | Content | File | Script |
|---|---|---|---|
| 1 | Confusion matrix, 2017–2023 | `CM.All.Full.row.EurocropsV220172023.notrainingset.png` | `03_accuracy_assessment/03_confusion_matrix_figures.py` |
| 2 | F1 per 10 km cell, six classes | `f1_map_0_6crops.png` | `03/05_grid_f1_maps.py` → `03/06_combine_f1_maps.py` |
| 3 | Interannual stability of F1 per 10 km cell, six classes | `f1stabilitymap_6crops.png` | `03/05_grid_f1_maps.py` → `03/06_combine_f1_maps.py` |
| 4 | Annual F1, OA and weighted F1 | `crop_f1_by_year.png` | `03_accuracy_assessment/04_f1_by_year_figure.py` |
| 5, 6 | CTYGRA vs Eurostat areas (scatter plots) | `crop_comparison_1.png`, `crop_comparison_2.png` | `04_eurostat_comparison/02_compare_eurostat.py` |
| 7 | Within-unit R² with Eurostat | `R2maps_all_crops.png` | `04_eurostat_comparison/02_compare_eurostat.py` |
| 8 | RRMSE by crop and country, and by crop and year | `rrmse_heatmaps.png` | `04_eurostat_comparison/02_compare_eurostat.py` |
| 9 | Reliability diagrams per year | `UA_vs_CL_7years.png` | `05_confidence_layer/03_reliability_diagrams_c90.py --final` |
| 10 | Reliability diagrams, years pooled, with C90 | `UA_vs_CL_allyears.png` | `05_confidence_layer/03_reliability_diagrams_c90.py --final` |
| S1 | Confusion matrix of the crop groups | `CM.Level1.NoUndefined.row.EurocropsV220172023.notrainingset.png` | `03_accuracy_assessment/03_confusion_matrix_figures.py` |
| S2 | F1 per 10 km cell, all classes | `f1_map_0_allcrops_part1.png`, `…_part2.png` | `03/05_grid_f1_maps.py` → `03/06_combine_f1_maps.py` |
| S3 | Interannual stability of F1, all classes | `f1stabilitymap_allcrops_part1.png`, `…_part2.png` | `03/05_grid_f1_maps.py` → `03/06_combine_f1_maps.py` |

| Table | Content | Source file | Script |
|---|---|---|---|
| 1 | CTY nomenclature | CLMS product documentation | – |
| 2 | Declared areas of the reference data | `table2_reference_areas.csv` (LaTeX printed to the console) | `02_reference_data/table2_eurocrops_areas.py` |
| 3 | PA, UA and F1 per class, 2017–2023 | `CM.All.Full.full.EurocropsV220172023.notrainingset.csv` | `03_accuracy_assessment/03_confusion_matrix_figures.py` |
| 4 | C90 thresholds | `confidence_at_90_accuracy.csv` | `05_confidence_layer/03_reliability_diagrams_c90.py` |
| 5 | Comparison with the CLMS validation, 2018 and 2021 | `CM.All.Full.full.EurocropsV22018/2021.notrainingset.csv` | `03_accuracy_assessment/03_confusion_matrix_figures.py` |
| 6 | Comparison with earlier crop maps, 2018 and 2022 | `CM.All.Full.full.EurocropsV22018/2022.notrainingset.csv` | `03_accuracy_assessment/03_confusion_matrix_figures.py` |
| 7 | Crop-group F1 compared with the CLMS and producer assessments | `CM.Level1.Full.full.EurocropsV22018/2021.notrainingset.csv` | `03_accuracy_assessment/03_confusion_matrix_figures.py` |
| 8 | Agreement with Eurostat compared with earlier studies | `comp_hrl_estat_scatter_stats.csv` | `04_eurostat_comparison/02_compare_eurostat.py` |
| S1 | Accuracy of the crop groups | `CM.Level1.NoUndefined.full.EurocropsV220172023.notrainingset.csv` | `03_accuracy_assessment/03_confusion_matrix_figures.py` |
| S2, S3 | NUTS level per crop and country; CTY ↔ Eurostat cross-walk | `comp_hrl_estat_guide.csv` (input) | – |
| S4 | Training samples within the reference parcels, per country and year | PostGIS query (`hrlval.training_samples_2` within `gsa.<pa>_<year>`, same year) | not scripted |
| S5 | OA and weighted F1 per paying agency | `accuracy_by_paying_agency.csv` | `03_accuracy_assessment/07_accuracy_by_paying_agency.py` |
| S6 | Eurostat comparison, EU27 only and NUTS 2 only | `comp_hrl_estat_sensitivity.csv` | `04_eurostat_comparison/03_eurostat_sensitivity.py` |
| S7 | Temporal agreement with Eurostat per crop | `comp_hrl_estat_temporal_by_crop.csv` | `04_eurostat_comparison/04_temporal_agreement_and_flags.py` |

The external values of Tables 5–8 (CLMS validation report, producer's assessment, d'Andrimont et al. 2021,
Ghassemi et al. 2024) are taken from the cited publications.

## 4. Running

Run the scripts from the repository root (`python <folder>/<script>.py`); each script imports `common/` itself.

```bash
# 2.1 CTYGRA (per tile, then mosaics)
parallel -j 50 python 01_ctygra_layer/create_ctygra.py {} :::: "$HRL_TILE_LIST"
parallel -j 8 01_ctygra_layer/mosaic_ctygra.sh {1} {2} ::: CTYGRA CTYGRACL ::: 2017 2018 2019 2020 2021 2022 2023 2024

# 2.2 Table 2
python 02_reference_data/table2_eurocrops_areas.py           # --refresh to query the database again

# 2.3 accuracy assessment
python 03_accuracy_assessment/01_zonal_stats_parcels.py
python 03_accuracy_assessment/02_confusion_matrices.py
python 03_accuracy_assessment/03_confusion_matrix_figures.py
python 03_accuracy_assessment/04_f1_by_year_figure.py
python 03_accuracy_assessment/05_grid_f1_maps.py --recompute
python 03_accuracy_assessment/06_combine_f1_maps.py
python 03_accuracy_assessment/07_accuracy_by_paying_agency.py
python 03_accuracy_assessment/08_yearly_grassland_unclassified_training.py

# 2.4 Eurostat
python3 04_eurostat_comparison/01_zonal_histogram_nuts.py    # PyQGIS
python 04_eurostat_comparison/02_compare_eurostat.py          # all figures, or: scatter | r2maps | rrmse
python 04_eurostat_comparison/03_eurostat_sensitivity.py
python 04_eurostat_comparison/04_temporal_agreement_and_flags.py

# 2.5 confidence layer
bash 05_confidence_layer/run_steps_1_2_v2.sh                  # steps 1-2, all tiles and years
python 05_confidence_layer/03_reliability_diagrams_c90.py --final
python 05_confidence_layer/04_fruit_confidence_by_country.py
python 05_confidence_layer/05_underconfidence.py
```

Without `--final`, `03_reliability_diagrams_c90.py` writes draft figures next to its outputs instead of `figures/`.
`03_reliability_diagrams_c90.py` needs matplotlib ≥ 3.10 for the panel layout.

### Database

Database access uses the standard PostgreSQL environment variables; no credentials are stored in the code.

```bash
export PGHOST=<host> PGPORT=<port> PGDATABASE=refocus_db PGUSER=<user>
export PGPASSWORD=<password>     # or a ~/.pgpass entry
```

| Object | Content | Used by |
|---|---|---|
| `gsa.<pa>_<year>` | EuroCrops 2.0 parcels per paying agency and year (`cropfield`, `original_code`, `area_ha`, `geom`) | 02, 03/01, 03/02, 03/05 |
| `cropmapping.eurocrops` | original crop code → HCAT4 code, per paying agency | 02, 03/02 |
| `cropmapping.hcat4_hrl_mapping` | HCAT4 code → HRL CTY code | 02, 03/03, 03/05, 03/07, 03/08 |
| `hrlval.training_samples_2` | location and year of the HRL CTY training samples | 03/02, 03/08 |
| `grid.grid_10k` | GISCO 10 km grid (EPSG:3035) | 03/02 |
| `hrlval.all_<year>` | EuroCrops parcels of all paying agencies with their HRL code | 05/01 |
| `hrlval.hrl_tiles`, `out.admin_<year>` | HRL tile footprints; regions covered by the reference data | 05/01 |
| `hrlval.<pa>_<year>_zonal` | written by 03/02 (staging of the parcel pixel counts) | 03/02 |

## 5. Data

Every location is set in [`common/config.py`](common/config.py) and can be changed with the environment variable named
there (for example `HRL_DATA_DIR`, `HRL_SCRATCH_DIR`, `HRL_TILED_DIR`). The defaults are the BDAP locations used for
the paper. `EOS` stands for `/eos/jeodpp/data/projects/REFOCUS`.

**Inputs**

| Dataset | Source | Default location |
|---|---|---|
| HRL CTY, CTYCL, GRA, GRACL, HER (10 m tiles, 2017–2024) | CLMS, https://land.copernicus.eu/ | `EOS/data/CLMS_HRLS/sync_consolidated/tiled/<product>/` |
| EuroCrops 2.0 parcel declarations | https://doi.org/10.2905/JRC.FX0BVKR | PostGIS (see above) |
| Eurostat crop statistics (`apro_cpshr`, 2017–2023, MAR_THS_HA and AR_THS_HA) | https://ec.europa.eu/eurostat/ | `EOS/clamart/data/HRL/apro_cpshr__custom_22439707_linear_2_0.csv` |
| CTY ↔ Eurostat cross-walk, area variable and NUTS level per crop and country (Tables S2, S3) | this study | `EOS/clamart/data/HRL/CompStats/comp_hrl_estat_guide.csv` |
| GISCO 10 km grid; NUTS 2021 and 2024 polygons | Eurostat GISCO | `EOS/clamart/code/HRL/` |
| HRL tile list (878 tiles); class aggregation levels and short names | this study | `EOS/clamart/code/HRL/` |
| NUTS 3 polygons for the zonal histogram | Eurostat GISCO | `/scratch/<user>/admin_compe_hrl_estat.gpkg` |

**Intermediate files and outputs**

| Content | Default location | Written by |
|---|---|---|
| CTYGRA and CTYGRACL tiles and yearly mosaics | `/scratch/<user>/` | 01 |
| Declared areas of the reference data | `EOS/clamart/data/HRL/validation_zs_v11/table2_reference_areas.csv` | 02 |
| Pixel counts per parcel and class | `…/validation_zs_v11/feather/` | 03/01 |
| Confusion matrices per paying agency and year (and per 10 km cell) | `…/validation_zs_v11/ConfMatCsv/` | 03/02 |
| Confusion matrix plots and metric tables | `…/validation_zs_v11/conf_matrix_heatmap_simple/` | 03/03 |
| F1 per 10 km cell, class and year; per-class maps | `…/validation_zs_v11/f1_HLR_allyear.csv`, `f1gridmap/`, `f1stabilitymap/` | 03/05 |
| Accuracy per paying agency; yearly grassland; unclassified sensitivity | `…/validation_zs_v11/*.csv` | 03/07, 03/08 |
| CTYGRA pixels per NUTS 3 region | `EOS/clamart/data/HRL/CompStats/old/zs_hrl_nuts_<year>_table.csv` | 04/01 |
| Paired CTYGRA and Eurostat areas; statistics; RRMSE, sensitivity and temporal tables | `EOS/clamart/data/HRL/CompStats/comp_hrl_estat_*.csv` | 04/02–04/04 |
| Reference rasters per tile and year | `/scratch/<user>/GSA_v2/` | 05/01 |
| Pixel counts per class and confidence; C90 table; fruit and underconfidence tables | `…/validation_zs_v11/HRLeval_CL_v2/` | 05/02–05/05 |

`04/01` writes its tables to `CompStats/`; the tables used for the paper were then moved to `CompStats/old/`, which
`04/02` reads by default (`HRL_NUTS_ZONAL_TABLE`).

## 6. Software

Python ≥ 3.10 with the packages of [`requirements.txt`](requirements.txt) (numpy, pandas, geopandas, shapely,
matplotlib, scipy, scikit-learn, pyarrow, joblib, rasterio, GDAL, SQLAlchemy, psycopg2). Also needed: the GDAL
command-line tools, QGIS ≥ 3.34 with its Python bindings (`04/01` only) and GNU parallel for the batch runs.

## 7. Notes

* The scripts are cleaned versions of the code used for the paper (processing version `v11`). Cleaning did not change the
  computations: paths and settings were moved to `common/config.py`, credentials were replaced by environment variables,
  notebooks were converted to scripts, and unused code was removed.
* Comments marked `NOTE` in the code explain choices or known limitations of a step.
* Verification of the cleaning: the results scripts were re-run and their outputs compared with those of the original
  code. The figures were identical apart from font rendering, anti-aliasing and a few pixels of layout, the metric tables
  and the Eurostat statistics were identical, and one CTYGRA tile (E41N32, 2021) rebuilt with `create_ctygra.py` matched
  the original layer pixel for pixel. The processing steps that read the database were not re-run. The corrections made
  afterwards, while checking the code against the manuscript, were applied to these scripts, and the figures and tables
  they affect were regenerated with them.

## 8. License

The code is released under the European Union Public Licence v. 1.2 ([EUPL-1.2](LICENSE)).
