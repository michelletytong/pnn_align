#!/usr/bin/env bash
# Create the Cellpose environment used for the histology-DAPI nucleus segmentation (pnn_align step 'segment').
# Usage: scripts/setup_cellpose.sh [venv_dir]   (default ./cellpose-env). Needs python 3.12 on PATH (or set PYTHON=/path/to/python3.12).
# Then set  dapi.python: <venv_dir>/bin/python  in your config. The Cellpose-SAM v2 weights (cpsam_v2) are downloaded by Cellpose
# itself on first use and cached in ~/.cellpose/models; nothing else is fetched.
set -euo pipefail
VENV="${1:-cellpose-env}"
PY="${PYTHON:-python3.12}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
"$PY" -m venv "$VENV"
"$VENV/bin/pip" install --quiet --upgrade pip
"$VENV/bin/pip" install --quiet -r "$HERE/envs/cellpose-requirements.txt"
"$VENV/bin/python" - <<'PY'
import importlib.metadata as m, torch
print("cellpose", m.version("cellpose"), "| torch", torch.__version__)
PY
echo "Cellpose environment ready: $VENV/bin/python  (put this in dapi.python)"
