#!/usr/bin/env python3
"""
Step 6 - Assemble the per-crop F1 / F1-stability maps into the manuscript figures.

Manuscript : Results 3.2
             figures/f1_map_0_6crops.png              Fig. 2 (fig:f1maps)
             figures/f1stabilitymap_6crops.png        Fig. 3 (fig:f1stability)
             figures/f1_map_0_allcrops_part1/2.png    Fig. S2
             figures/f1stabilitymap_allcrops_part1/2.png  Fig. S3
Source     : code/HRL/combine_F1_maps.py (2026-07-28). The original was run four times after
             editing SELECTED_VAR / SELECTED_SET and read copies of the step-5 PNGs gathered by
             hand in validation_zs_v11/f1_map_allyears/ (identical files); all four
             combinations are now produced in one run from the step-5 folders.

Inputs     : config.F1_GRID_MAP_DIR/f1_map_<crop>_0.png, config.F1_STABILITY_MAP_DIR/f1stabilitymap_<crop>.png
Outputs    : config.FIGURES_DIR (file names above)

NOTE: an earlier version pointed temporary (4100) and permanent (4200)
grassland to the same merged "Grassland" map. Since cropmapping.hcat4_hrl_mapping gives 4100/4200
their own names, step 5 draws separate F1 and stability maps, used here.

Usage      : python 06_combine_f1_maps.py           # F1 and stability figures
             python 06_combine_f1_maps.py f1        # F1 figures only (or: cv)
"""

import sys
from pathlib import Path
from string import ascii_lowercase

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config  # noqa: E402

VARIABLES = {
    "f1": {
        "input_dir": config.F1_GRID_MAP_DIR,
        "pattern": "f1_map_CroP_0.png",
        "label": "F1 score",
        "range": (0.5, 1.0),
    },
    "cv": {
        "input_dir": config.F1_STABILITY_MAP_DIR,
        "pattern": "f1stabilitymap_CroP.png",
        "label": "F1 score coefficient of variation, 2017–2023",
        "range": (0.0, 1.0),
    },
}

# code: (file name part, display name)
CROPS = {
    1110: ("Wheat", "Wheat"),
    1120: ("Barley", "Barley"),
    1130: ("Maize", "Maize"),
    1140: ("Rice", "Rice"),
    1150: ("OtherCereals", "Other Cereals"),
    1210: ("FreshVegetables", "Fresh Vegetables"),
    1220: ("DryPulses", "Dry Pulses"),
    1310: ("Potatoes", "Potatoes"),
    1320: ("SugarBeet", "Sugar Beet"),
    1410: ("Sunflower", "Sunflower"),
    1420: ("Soybeans", "Soybeans"),
    1430: ("Rapeseed", "Rapeseed"),
    1440: ("Flax,cottonandhemp", "Flax"),
    2100: ("Grapes", "Grapes"),
    2200: ("Olives", "Olives"),
    2310: ("Fruits", "Fruits"),
    2320: ("Nuts", "Nuts"),
    3100: ("Unclassifiedarablecrop", "Unclassified arable crop"),
    3200: ("Unclassifiedpermanentcrop", "Unclassified permanent crop"),
    4100: ("TemporaryGrassland", "Temporary grassland"),
    4200: ("PermanentGrassland", "Permanent grassland"),
}

CROP_SETS = {
    "selected": [1110, 1120, 1130, 1430, 1410, 4200],
    "all": list(CROPS.keys()),
}

# Figure width = printable A4 width
A4_WIDTH = 8.27  # inches
MARGIN = 2.0 / 2.54  # 2 cm
CBAR_WIDTH, CBAR_PAD = 0.20, 0.15


def make_figures(var_name, set_name):
    var = VARIABLES[var_name]
    crop_codes = CROP_SETS[set_name]
    if set_name == "selected":
        nrows, ncols, label_fontsize = 2, 3, 13
        pages, suffixes = [crop_codes], ["6crops"]
    else:
        nrows, ncols, label_fontsize = 4, 3, 10
        pages, suffixes = [crop_codes[:12], crop_codes[12:24]], ["allcrops_part1", "allcrops_part2"]

    panel_width = (A4_WIDTH - 2 * MARGIN - CBAR_WIDTH - CBAR_PAD) / ncols
    fig_height = nrows * panel_width + 2 * MARGIN

    for page_number, (page_crops, suffix) in enumerate(zip(pages, suffixes)):
        fig, axes = plt.subplots(nrows, ncols, figsize=(A4_WIDTH, fig_height), constrained_layout=True)
        axes = np.atleast_1d(axes).ravel()
        letter_offset = page_number * (nrows * ncols)  # lettering continues across pages

        for i, (ax, crop_code) in enumerate(zip(axes, page_crops)):
            file_name, display_name = CROPS[crop_code]
            filename = var["input_dir"] / var["pattern"].replace("CroP", file_name)
            if not filename.exists():
                raise FileNotFoundError(filename)
            ax.imshow(mpimg.imread(filename))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.text(0.02, 0.98, f"{ascii_lowercase[letter_offset + i]}) {display_name}",
                    transform=ax.transAxes, ha="left", va="top", fontsize=label_fontsize,
                    fontweight="bold", color="black",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.80, pad=2))

        for ax in axes[len(page_crops):]:
            ax.set_visible(False)

        sm = ScalarMappable(norm=Normalize(*var["range"]), cmap="viridis")
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=axes, location="right", fraction=0.025, pad=0.02)
        cbar.set_label(var["label"], fontsize=11)
        cbar.set_ticks(np.linspace(var["range"][0], var["range"][1], 6))

        output = config.FIGURES_DIR / (Path(var["pattern"]).stem.replace("_CroP", "") + f"_{suffix}.png")
        fig.savefig(output, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {output}")


def main():
    config.ensure_dir(config.FIGURES_DIR)
    var_names = sys.argv[1:] or ["f1", "cv"]
    for var_name in var_names:
        for set_name in ("selected", "all"):
            make_figures(var_name, set_name)


if __name__ == "__main__":
    main()
