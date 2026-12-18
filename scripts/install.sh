#!/usr/bin/env bash
# Install everything pnn_align needs, inside this folder. Safe to re-run: finished parts are skipped.
# Usage: scripts/install.sh [--cpu]      --cpu  use the CPU-only torch build for the detector (the default on macOS)
# It does NOT install system software (git, python, conda); if one is missing it stops and says what to install.
# Creates: .venv (pipeline), envs/detector-env (python 3.8), detector/ (code + weights), cellpose-env (python 3.12),
# then writes config/my.local.yaml with the paths filled in.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
have() { command -v "$1" >/dev/null 2>&1; }
step() { printf '\n== %s\n' "$*"; }
die()  { printf 'STOP: %s\n' "$*" >&2; exit 1; }

EXTRA=()
if [ "${1:-}" = "--cpu" ] || [ "$(uname -s)" = Darwin ]; then EXTRA=(--extra-index-url https://download.pytorch.org/whl/cpu); fi

step "Checking this computer"
scripts/check_system.sh || die "fix the [MISSING] items above, then run this again."

step "1/4 Pipeline environment (.venv)"
# conda-style installer, used when a needed python version is not on PATH
CONDA=""; for t in conda mamba micromamba; do have "$t" && { CONDA="$t"; break; }; done
conda_python() {   # conda_python <version> <dir>: create (once) a conda env with that python, print its interpreter
  [ -x "$2/bin/python" ] || "$CONDA" create -y -q -p "$2" "python=$1" >&2
  echo "$2/bin/python"; }
PIPE_PY=""; for v in 3.13 3.12 3.11 3.10; do have "python$v" && { PIPE_PY="python$v"; break; }; done
[ -n "$PIPE_PY" ] || PIPE_PY="$(conda_python 3.12 envs/python3.12)"
[ -d .venv ] || "$PIPE_PY" -m venv .venv
.venv/bin/pip install --quiet --upgrade pip
.venv/bin/pip install --quiet -r envs/pipeline-requirements.txt
.venv/bin/pip install --quiet -e .

step "2/4 Detector environment (python 3.8, envs/detector-env)"
if [ ! -x envs/detector-env/bin/python ]; then
  if [ -n "$CONDA" ]; then "$CONDA" create -y -q -p envs/detector-env python=3.8
  else python3.8 -m venv envs/detector-env; fi
fi
envs/detector-env/bin/pip install --quiet --upgrade pip
envs/detector-env/bin/pip install --quiet -r envs/detector-requirements.txt "${EXTRA[@]}"

step "3/4 Detector code and verified weights (~330 MB)"
scripts/setup_detector.sh detector

step "4/4 Cellpose environment (python 3.12)"
if [ ! -x cellpose-env/bin/python ]; then
  if have python3.12; then CP_PY=python3.12; else CP_PY="$(conda_python 3.12 envs/python3.12)"; fi
  PYTHON="$CP_PY" scripts/setup_cellpose.sh cellpose-env
fi

step "Writing config/my.local.yaml"
if [ -f config/my.local.yaml ]; then echo "config/my.local.yaml exists; not overwriting."
else
  sed -e "s|python: /path/to/envs/cpn/bin/python|python: $PWD/envs/detector-env/bin/python|" \
      -e "s|python: /path/to/cellpose-env/bin/python|python: $PWD/cellpose-env/bin/python|" \
      config/example.yaml > config/my.local.yaml
  echo "Wrote config/my.local.yaml. Still to set by you: paths.subject and out_dir."
fi

step "Self-test"
.venv/bin/python -m pytest -q
echo
echo "Done. Put your data in data/<subject>/ (see data/README.md), edit config/my.local.yaml, then:"
echo "  .venv/bin/pnn_align --config config/my.local.yaml"
