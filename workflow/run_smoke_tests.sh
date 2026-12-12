#!/bin/bash
set -euo pipefail
WORKFLOW_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$WORKFLOW_DIR/common_paths.sh"
cd "$REPO_ROOT"

for stage in \
    01_preprocess_smoke_test.sh \
    03_grc_smoke_test.sh \
    04_persistence_smoke_test.sh \
    06_esn_smoke_test.sh
do
    echo
    echo "============================================================"
    echo "Running smoke stage: $stage"
    echo "============================================================"
    bash "$WORKFLOW_DIR/stages/smoke/$stage"
done
