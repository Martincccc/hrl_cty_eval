#!/usr/bin/env python3
"""
Step 3 - Confusion matrices and accuracy metrics (OA, PA, UA, F1, weighted F1, ...).

Manuscript : Results 3.1 - Fig. 1 (fig:mainCM), Table 3 (tab:crop_accuracy), Table S1 /
             Fig. S1 (crop groups), and the "Current" columns of the Discussion tables
             5 (tab:clms_crop_accuracy, 2018/2021), 6 (tab:crop_accuracy_external_comparison,
             2018/2022) and 7 (tab:crop_group_comparison, 2018/2021).
Source     : code/HRL/Plot_Comp_HRL_GSA_v2.py (2026-07-27), run as `Plot_Comp_HRL_GSA_v2.py v11`

Inputs     : config.CONFMAT_CSV (subset "notrainingset", step 2)
             PostGIS cropmapping.hcat4_hrl_mapping (HCAT4 -> HRL code)
             config.HRL_CODES_CSV (aggregation levels), config.HRL_SHORTNAME_CSV (labels)
Outputs    : config.CM_FIG_DIR/CM.<aggregation>.<removed>.<normalisation>.<title>.notrainingset.png
             and, for the "full" normalisation, the matching .csv with the per-class metrics
             (Area ref, Area est [ha], PA, UA, F1) and the summary metrics.
             Matrices are produced per paying agency & year, per year and for 2017-2023.
Figures    : copied to the manuscript folder:
             CM.All.Full.row.EurocropsV220172023.notrainingset.png        (Fig. 1)
             CM.Level1.NoUndefined.row.EurocropsV220172023.notrainingset.png (Fig. S1)

Where the manuscript numbers come from (all in config.CM_FIG_DIR):
  Table 3, Sect. 3.1 text ..... CM.All.Full.full.EurocropsV220172023.notrainingset.csv
  Table S1, crop-group text ... CM.Level1.NoUndefined.full.EurocropsV220172023.notrainingset.csv
  Table 5 (2018, 2021) ........ CM.All.Full.full.EurocropsV22018/2021.notrainingset.csv
  Table 6 (2018, 2022) ........ CM.All.Full.full.EurocropsV22018/2022.notrainingset.csv
  Table 7 (2018, 2021) ........ CM.Level1.Full.full.EurocropsV22018/2021.notrainingset.csv (unclassified classes kept, unlike Table S1)

Aggregations (columns of HRL_codes.csv): All (detailed classes), Level1 (crop groups),
LandCover, NoGrassSplit (4100+4200 merged), NoCropSplit, NoSplit.
Removals: Full, NoUndefined (3100/3200 removed), NoGrass, NoGrassNoUndefined.
NOTE: reference classes 0 ("Other") and, at class level, 4000 ("Grassland", undifferentiated)
      are dropped, as is the CTYGRA class 0.

Usage      : python 03_confusion_matrix_figures.py
"""

import shutil
import sys
import warnings
from glob import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, db  # noqa: E402

warnings.filterwarnings("ignore")

SUBSET = "notrainingset"
AGGREGATIONS = ["All", "Level1", "LandCover", "NoGrassSplit", "NoCropSplit", "NoSplit"]
REMOVALS = ["Full", "NoUndefined", "NoGrass", "NoGrassNoUndefined"]
PAPER_FIGURES = {
    "CM.All.Full.row.EurocropsV220172023.notrainingset.png": config.FIG["confusion_matrix"],
    "CM.Level1.NoUndefined.row.EurocropsV220172023.notrainingset.png": config.FIG["confusion_matrix_groups"],
}

df_code = pd.read_csv(config.HRL_CODES_CSV).astype(str)
df_name = pd.read_csv(config.HRL_SHORTNAME_CSV).astype(str)
SHORT_NAMES = dict(zip(df_name.Code, df_name.ShortName.str.title()))


def format_log10(num):
    return str(int(np.log10(num)))


def sum_duplicated_labels(df):
    """Sum rows and columns sharing the same label (after renaming to an aggregation level)."""
    df = df.groupby(level=0).sum()
    return df.T.groupby(level=0).sum().T


def plot_confusion_matrix(confmatrix_in, title, subset=SUBSET):
    """Confusion matrices for all aggregations/removals/normalisations + metric CSVs."""
    print(title)
    for agg in AGGREGATIONS:
        cm_agg = confmatrix_in.copy()
        if agg != "All":
            mapping = dict(zip(df_code.Code, df_code[agg]))
            cm_agg = sum_duplicated_labels(cm_agg.rename(index=mapping).rename(columns=mapping))

        for rem in REMOVALS:
            if agg in ("LandCover", "NoSplit") and rem != "Full":
                continue
            if cm_agg.shape[0] == 1:
                continue

            cm = cm_agg.copy()
            if "Undefined" in rem:
                cm = cm.drop(["3100", "3200"], axis=0, errors="ignore").drop(["3100", "3200"], axis=1, errors="ignore")
            if "Grass" in rem:
                cm = cm.drop(["4000", "4100", "4200"], axis=0, errors="ignore").drop(
                    ["4000", "4100", "4200"], axis=1, errors="ignore"
                )
            elif agg == "All":
                # undifferentiated reference grassland (4000) has no CTYGRA equivalent
                cm = cm.drop(["4000"], axis=0, errors="ignore").drop(["4000"], axis=1, errors="ignore")
            cm = cm.drop("NODATA", axis=0, errors="ignore").drop("NODATA", axis=1, errors="ignore")
            cm = cm.drop("0", axis=0, errors="ignore").drop("0", axis=1, errors="ignore")
            cm = cm.loc[cm.columns]
            cm = cm.rename(index=SHORT_NAMES).rename(columns=SHORT_NAMES)
            class_labels = list(cm.index)

            for normalisation in ["col", "row", "full"]:
                # --- metrics from raw pixel counts (rows = reference, columns = CTYGRA)
                raw = np.array(cm.copy(), dtype=float)
                area_ref = raw.sum(axis=1) / 100.0  # 10 m pixel = 0.01 ha
                area_est = raw.sum(axis=0) / 100.0
                total = raw.sum()
                diag = np.diag(raw)
                pa = np.divide(diag, raw.sum(axis=1), out=np.zeros_like(diag), where=raw.sum(axis=1) > 0)
                ua = np.divide(diag, raw.sum(axis=0), out=np.zeros_like(diag), where=raw.sum(axis=0) > 0)
                f1 = np.divide(2 * pa * ua, pa + ua, out=np.zeros_like(diag), where=(pa + ua) > 0)
                metrics = pd.DataFrame(
                    {"Crop": class_labels, "Area ref": area_ref, "Area est": area_est,
                     "PA": pa * 100, "UA": ua * 100, "F1-score": f1 * 100}
                )
                oa = diag.sum() / total
                union = raw.sum(axis=1) + raw.sum(axis=0) - diag
                iou = np.divide(diag, union, out=np.zeros_like(diag), where=union > 0)
                pe = np.sum(raw.sum(axis=1) * raw.sum(axis=0)) / total**2
                kappa = (oa - pe) / (1 - pe)
                summary = pd.DataFrame(
                    {
                        "Crop": ["", "Overall Accuracy", "Micro F1", "Macro Precision", "Macro Recall",
                                 "Macro F1", "Weighted F1", "Mean IoU", "Weighted IoU", "Cohen Kappa"],
                        "Area ref": [np.nan, oa * 100, oa * 100, np.mean(ua) * 100, np.mean(pa) * 100,
                                     np.mean(f1) * 100, np.average(f1, weights=area_ref) * 100,
                                     np.mean(iou) * 100, np.average(iou, weights=area_ref) * 100, kappa * 100],
                    }
                )
                metrics_out = pd.concat([metrics, summary], ignore_index=True).round(
                    {"Area ref": 1, "Area est": 1, "PA": 1, "UA": 1, "F1-score": 1}
                )

                # --- matrix used for plotting
                matrix = raw.copy()
                if normalisation == "col":
                    col_sums = np.sum(matrix, axis=0, keepdims=True)
                    matrix = np.round(matrix / np.where(col_sums == 0, 1, col_sums) * 100)
                elif normalisation == "row":
                    row_sums = np.sum(matrix, axis=1, keepdims=True)
                    matrix = np.round(matrix / np.where(row_sums == 0, 1, row_sums) * 100)

                fig, ax0 = plt.subplots(figsize=(7.2, 6.5))
                fig.subplots_adjust(left=0.1, right=0.98, bottom=0.08, top=0.86)
                if normalisation != "full":
                    ax0.matshow(matrix.astype(np.float64), cmap=plt.cm.Blues, vmin=0, vmax=100)
                else:
                    ax0.matshow(np.log10(matrix.astype(np.float64)), cmap=plt.cm.Blues)
                for (i, j), z in np.ndenumerate(matrix):
                    z = np.round(z)
                    if z <= 0:
                        continue
                    if normalisation != "full":
                        ax0.text(j, i, f"{z:.0f}", ha="center", va="center",
                                 color="w" if z >= 50 else "k", fontsize=8)
                    else:
                        ax0.text(j, i, format_log10(z), ha="center", va="center", fontsize=8)
                ax0.set_xticks(np.arange(len(class_labels)))
                ax0.set_yticks(np.arange(len(class_labels)))
                ax0.set_xticklabels(class_labels, fontsize=10)
                ax0.set_yticklabels(class_labels, fontsize=10)
                plt.setp(ax0.get_xticklabels(), rotation=60, ha="left", rotation_mode="anchor")
                ax0.set_xlabel("HRL CTY")
                ax0.set_ylabel("EuroCrops V2.0")

                stem = f"CM.{agg}.{rem}.{normalisation}.{title.replace(' ', '').replace('-', '')}.{subset}"
                if normalisation == "full":
                    metrics_out.to_csv(config.CM_FIG_DIR / f"{stem}.csv", index=False)
                plt.savefig(config.CM_FIG_DIR / f"{stem}.png", dpi=600)
                plt.close(fig)


def load_table(path, codemapping):
    """Confusion matrix of one PA table: rows = HRL code of the reference, columns = CTYGRA class."""
    df = pd.read_csv(path)
    df = df.rename(columns={c: c[1:] for c in df.columns if c[0] == "_"})
    class_columns = [c for c in df.columns if c.lstrip("-").isdigit()]  # CTYGRA classes
    out = df.merge(codemapping[["hcat4_code", "hrl_code"]], on="hcat4_code").groupby("hrl_code")[class_columns].sum()
    out = out.drop(0, errors="ignore")  # reference class 0 = "Other"
    out.index = out.index.map(str)
    codes = np.unique(list(out.index) + list(out.columns))
    return out.reindex(codes, axis=1, fill_value=0).reindex(codes, axis=0, fill_value=0)


def main():
    config.ensure_dir(config.CM_FIG_DIR)
    codemapping = db.get_sql("select * from cropmapping.hcat4_hrl_mapping")
    codes = list(df_code.Code.values)

    all_years = pd.DataFrame(0, columns=codes, index=codes)
    for year in config.YEARS:
        one_year = pd.DataFrame(0, columns=codes, index=codes)
        for path in glob(str(config.CONFMAT_DIR / f"ConfMatrix.*{year}.eurocrops.{SUBSET}.csv")):
            table = Path(path).name.split(".")[1]
            out = load_table(path, codemapping)
            plot_confusion_matrix(out, table.replace("_", " ").upper())  # per paying agency & year
            one_year = one_year.add(out, fill_value=0)
            all_years = all_years.add(out, fill_value=0)
        plot_confusion_matrix(one_year, f"Eurocrops V2 {year}")
    plot_confusion_matrix(all_years, f"Eurocrops V2 {min(config.YEARS)}-{max(config.YEARS)}")

    config.ensure_dir(config.FIGURES_DIR)
    for name, target in PAPER_FIGURES.items():
        shutil.copy2(config.CM_FIG_DIR / name, target)
        print(f"Saved: {target}")


if __name__ == "__main__":
    main()
