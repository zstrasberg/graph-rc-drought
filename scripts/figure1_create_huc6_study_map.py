import argparse
import os
import time
from pathlib import Path
import sys

import geopandas as gpd
import matplotlib.pyplot as plt
import yaml
from pygeohydro import WBD
from pyogrio import read_dataframe
from shapely.geometry import box

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.paths import PAPER_FIGURES_ROOT



# ------------------------------------------------------------
# Figure 1: Study-region map
# ------------------------------------------------------------
HUC6_BASINS = {
    "san_joaquin": {
        "huc6": "180400",
        "label": "San Joaquin",
        "abbrev": "SJ",
    },
    "white_yampa": {
        "huc6": "140500",
        "label": "White-Yampa",
        "abbrev": "WY",
    },
    "rio_grande_elephant_butte": {
        "huc6": "130202",
        "label": "Rio Grande-Elephant Butte",
        "abbrev": "RGEB",
    },
    "smoky_hill": {
        "huc6": "102600",
        "label": "Smoky Hill",
        "abbrev": "SH",
    },
    "puget_sound": {
        "huc6": "171100",
        "label": "Puget Sound",
        "abbrev": "PS",
    },
}

COLOR_CONFIG_PATH = REPO_ROOT / "src" / "configs" / "region_colors.yaml"

DEFAULT_OUTPUT_DIR = Path(os.environ.get("FIGURE_OUTPUT_DIR", str(PAPER_FIGURES_ROOT)))
DEFAULT_DPI = int(os.environ.get("FIGURE_DPI", "400"))
OUTPUT_FILENAME = "figure1_five_huc6_basins_us_states_map.png"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Create Figure 1 (figure1_five_huc6_basins_us_states_map.png) for the paper. "
            "Only a PNG is saved. Output directory and DPI can be controlled "
            "externally via --output-dir/--dpi or the FIGURE_OUTPUT_DIR/FIGURE_DPI "
            "environment variables."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory in which to save the PNG figure.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=DEFAULT_DPI,
        help="PNG export resolution in dots per inch.",
    )
    return parser.parse_args()


def load_region_colors():
    with open(COLOR_CONFIG_PATH, "r") as f:
        color_cfg = yaml.safe_load(f)

    return {
        region: color_cfg["regions"][region]["color"]
        for region in HUC6_BASINS
    }


def get_basins(region_colors, attempts=5):
    """Download the five HUC6 polygons, retrying temporary service failures."""
    wbd = WBD("huc6")

    huc_ids = [v["huc6"] for v in HUC6_BASINS.values()]
    huc_labels = {v["huc6"]: v["label"] for v in HUC6_BASINS.values()}
    huc_label_text = {v["huc6"]: f"{v['label']} ({v['abbrev']})" for v in HUC6_BASINS.values()}
    huc_region_names = {v["huc6"]: k for k, v in HUC6_BASINS.items()}

    last_error = None

    for attempt in range(1, attempts + 1):
        try:
            print(f"Downloading HUC6 polygons: attempt {attempt}/{attempts}")
            basins = wbd.byids("huc6", huc_ids)
            break
        except Exception as exc:
            last_error = exc

            if attempt == attempts:
                print("HUC6 download failed after all retry attempts.")
                raise

            wait_seconds = 15 * attempt
            print(
                f"HUC6 service request failed on attempt {attempt}. "
                f"Retrying in {wait_seconds} seconds..."
            )
            print(f"Service error: {exc}")
            time.sleep(wait_seconds)
    else:
        raise last_error

    possible_huc_cols = ["huc6", "huc_6", "HUC6", "huc"]
    huc_col = next((c for c in possible_huc_cols if c in basins.columns), None)

    if huc_col is None:
        raise ValueError(
            f"Could not find HUC6 column. Available columns are: {basins.columns.tolist()}"
        )

    basins["huc6"] = basins[huc_col].astype(str).str.zfill(6)
    basins["label"] = basins["huc6"].map(huc_labels)
    basins["label_text"] = basins["huc6"].map(huc_label_text)
    basins["region"] = basins["huc6"].map(huc_region_names)
    basins["plot_color"] = basins["region"].map(region_colors)
    return basins


def get_states():
    states_url = (
        "https://www2.census.gov/geo/tiger/GENZ2023/shp/"
        "cb_2023_us_state_20m.zip"
    )
    states = read_dataframe(states_url)

    exclude = {
        "02",  # Alaska
        "15",  # Hawaii
        "60",  # American Samoa
        "66",  # Guam
        "69",  # Northern Mariana Islands
        "72",  # Puerto Rico
        "78",  # U.S. Virgin Islands
    }
    states = states[~states["STATEFP"].isin(exclude)].copy()
    return states


def main():
    args = parse_args()
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / OUTPUT_FILENAME

    region_colors = load_region_colors()
    basins = get_basins(region_colors)
    states = get_states()

    # Clip display to the western/central CONUS, cutting off everything east of 95°W.
    clip_geom = box(-125.0, 24.0, -95.0, 50.5)
    states = states.to_crs("EPSG:4326")
    basins = basins.to_crs("EPSG:4326")
    states = states.clip(clip_geom)
    basins = basins.clip(clip_geom)

    target_crs = "EPSG:5070"
    states = states.to_crs(target_crs)
    basins = basins.to_crs(target_crs)

    xmin, ymin, xmax, ymax = states.total_bounds
    xpad = (xmax - xmin) * 0.015
    ypad = (ymax - ymin) * 0.03

    fig, ax = plt.subplots(figsize=(14.5, 8.5))

    states.plot(
        ax=ax,
        color="#F7F7F7",
        edgecolor="#A8A8A8",
        linewidth=0.9,
        zorder=1,
    )

    for _, row in basins.iterrows():
        gpd.GeoSeries([row.geometry], crs=basins.crs).plot(
            ax=ax,
            color=row["plot_color"],
            edgecolor="#3F3F3F",
            linewidth=1.6,
            alpha=0.82,
            zorder=3,
        )

    for _, row in basins.iterrows():
        bxmin, bymin, bxmax, bymax = row.geometry.bounds
        label_x = 0.5 * (bxmin + bxmax)
        basin_height = bymax - bymin

        if row["region"] == "puget_sound":
            label_y = bymin - max(0.18 * basin_height, 45000)
            va = "top"
        else:
            label_y = bymax + max(0.20 * basin_height, 50000)
            va = "bottom"

        ax.text(
            label_x,
            label_y,
            row["label_text"],
            fontsize=14,
            ha="center",
            va=va,
            bbox=dict(
                boxstyle="round,pad=0.24",
                facecolor="white",
                edgecolor="none",
                alpha=0.90,
            ),
            zorder=5,
        )

    ax.set_xlim(xmin - xpad, xmax + xpad)
    ax.set_ylim(ymin - ypad, ymax + ypad)
    ax.axis("off")

    plt.tight_layout()
    plt.savefig(out_png, dpi=args.dpi, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    print(f"Saved Figure 1 PNG to: {out_png}")
    print(f"DPI: {args.dpi}")


if __name__ == "__main__":
    main()
