#!/bin/bash

set -euo pipefail

STAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$STAGE_DIR/../common_paths.sh"
FORECAST_ROOT="$FINAL_GRC_FORECAST_ROOT"
FIGURE_OUTPUT_DIR="$PAPER_FIGURE_ROOT"
if [[ -d "$RESULTS_ROOT/persistence_baselines/damped" ]]; then
    DP_ROOT="$RESULTS_ROOT/persistence_baselines/damped"
else
    DP_ROOT="$REFERENCE_RESULTS_ROOT/persistence_baselines/damped"
fi

cd "$REPO_ROOT"


export FIGURE_OUTPUT_DIR
export FIGURE_DPI=400
mkdir -p "$FIGURE_OUTPUT_DIR"

echo "=== Paper figures ==="
echo "Output directory: $FIGURE_OUTPUT_DIR"
echo "Start: $(date)"

echo
echo "=== Figure 1: HUC6 study map ==="
"$HYTEST_PYTHON" scripts/figure1_create_huc6_study_map.py \
    --output-dir "$FIGURE_OUTPUT_DIR" \
    --dpi 400

echo
echo "=== Figures 2-11 and appendix ==="

echo "Figure 2"
"$GRC_PYTHON" scripts/figure2_create_climatology_figure.py \
    --output-dir "$FIGURE_OUTPUT_DIR" \
    --dpi 400

echo "Figures 3, 8, and 9"
"$GRC_PYTHON" scripts/figure3_8_9_create_all_fcst_fig_paper.py \
    --forecast-root "$FORECAST_ROOT" \
    --dp-root "$DP_ROOT" \
    --output-dir "$FIGURE_OUTPUT_DIR" \
    --dpi 400 \
    --n-lags 13

echo "Figure 4"
"$GRC_PYTHON" scripts/figure4_create_gridcell_significance_figures.py \
    --stats-dir "$RESULTS_ROOT/gridcell_significance" \
    --output-dir "$FIGURE_OUTPUT_DIR" \
    --dpi 400 \
    --n-lags 13

echo "Figure 5"
"$GRC_PYTHON" scripts/figure5_create_PCA_and_feature_importance_figures.py \
    --output-dir "$FIGURE_OUTPUT_DIR" \
    --dpi 400

echo "Figure 6"
"$GRC_PYTHON" scripts/figure6_create_predictor_figure.py \
    --output-dir "$FIGURE_OUTPUT_DIR" \
    --dpi 400

echo "Figure 7"
"$GRC_PYTHON" scripts/figure7_create_directional_hit_rate_figures.py \
    --forecast-root "$FORECAST_ROOT" \
    --output-dir "$FIGURE_OUTPUT_DIR" \
    --dpi 400 \
    --skip-regional-diagnostics

echo "Figure 10"
"$GRC_PYTHON" scripts/figure10_create_acf_vs_error_seasonal_scatterplots.py \
    --output-dir "$FIGURE_OUTPUT_DIR" \
    --dpi 400

echo "Figure 11"
"$GRC_PYTHON" scripts/figure11_create_murphy_decomposition_figure.py \
    --input-csv "$RESULTS_ROOT/murphy_decomposition/murphy_pooled_by_lead.csv" \
    --output-dir "$FIGURE_OUTPUT_DIR" \
    --dpi 400

echo "Appendix: raw vs damped persistence"
"$GRC_PYTHON" scripts/create_raw_vs_damped_persistence_figure.py

echo
echo "Finished: $(date)"
