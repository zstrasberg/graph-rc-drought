#!/bin/bash
set -euo pipefail

# CARC-specific environment adapter. The canonical stage scripts do not know
# about modules or Conda environment names; this wrapper resolves interpreters.
module load miniconda3

if [[ -z "${GRAPH_RC_GRC_PYTHON:-}" ]]; then
    GRAPH_RC_GRC_PYTHON="$(conda run -n torch_grc_env python -c 'import sys; print(sys.executable)')"
fi
if [[ -z "${GRAPH_RC_HYTEST_PYTHON:-}" ]]; then
    GRAPH_RC_HYTEST_PYTHON="$(conda run -n new_hytest_env python -c 'import sys; print(sys.executable)')"
fi

export GRAPH_RC_GRC_PYTHON GRAPH_RC_HYTEST_PYTHON
