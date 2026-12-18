#!/usr/bin/env bash
# Read-only inventory: does this computer meet what pnn_align needs? Installs and changes nothing.
# Usage: scripts/check_system.sh        Exit code 0 = everything required is present, 1 = something is missing.
# Run scripts/install.sh to fix what is reported as MISSING.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# ---- requirements (edit here) ----
MIN_FREE_GB=15          # detector weights ~0.3 GB, Cellpose weights ~1.2 GB, three environments ~6 GB, plus room for outputs
MIN_RAM_GB=16           # Cellpose-SAM on a whole section; less may work but is untested
MISSING=0

ok()   { printf '  [ ok ]  %s\n' "$*"; }
warn() { printf '  [warn]  %s\n' "$*"; }
miss() { printf '  [MISSING]  %s\n' "$*"; MISSING=1; }
have() { command -v "$1" >/dev/null 2>&1; }

echo "Computer"
ok "$(uname -s) $(uname -m)"
case "$(uname -s)" in Darwin|Linux) ;; *) warn "only macOS and Linux have been tested; on Windows use WSL";; esac

free_gb=$(df -Pk . | awk 'NR==2{printf "%d", $4/1024/1024}')
[ "$free_gb" -ge "$MIN_FREE_GB" ] && ok "free disk space: ${free_gb} GB" || miss "free disk space: ${free_gb} GB (need ${MIN_FREE_GB} GB)"

if [ "$(uname -s)" = Darwin ]; then ram_gb=$(( $(sysctl -n hw.memsize) / 1073741824 ))
else ram_gb=$(awk '/MemTotal/{printf "%d", $2/1024/1024}' /proc/meminfo); fi
[ "$ram_gb" -ge "$MIN_RAM_GB" ] && ok "memory: ${ram_gb} GB" || warn "memory: ${ram_gb} GB (${MIN_RAM_GB} GB recommended)"

echo "Command-line tools"
for t in git curl unzip; do have "$t" && ok "$t" || miss "$t"; done
have sha256sum || have shasum && ok "sha256sum/shasum (checks the downloaded weights)" || miss "sha256sum or shasum"

echo "Python"
pipe_py=""
for v in 3.13 3.12 3.11 3.10; do have "python$v" && { pipe_py="python$v"; break; }; done
[ -n "$pipe_py" ] && ok "pipeline: $pipe_py (needs 3.10-3.13)" || warn "pipeline: no python 3.10-3.13 on PATH (conda will supply 3.12 if present)"
CONDA=""; for t in conda mamba micromamba; do have "$t" && { CONDA="$t"; break; }; done
[ -n "$CONDA" ] && ok "conda-style installer: $CONDA (can supply python 3.8 and 3.12)"
have python3.12 && ok "Cellpose: python3.12" || { [ -n "$CONDA" ] && ok "Cellpose: python 3.12 will come from $CONDA" || miss "Cellpose: python3.12 not on PATH (install it, or install conda/miniforge)"; }
have python3.8 && ok "detector: python3.8" || { [ -n "$CONDA" ] && ok "detector: python 3.8 will come from $CONDA" || miss "detector: needs python 3.8 (install conda/miniforge, or python3.8)"; }

[ -z "$pipe_py" ] && [ -z "$CONDA" ] && miss "pipeline: need python 3.10-3.13 or conda"

echo "Network (needed once, for downloads)"
for u in https://github.com https://pypi.org https://huggingface.co; do
  curl -fsI --max-time 8 "$u" >/dev/null 2>&1 && ok "$u reachable" || miss "$u not reachable"
done

echo "What is already installed here"
[ -d .venv ] && ok "pipeline environment: .venv" || warn "pipeline environment: not created yet"
[ -x envs/detector-env/bin/python ] && ok "detector environment: envs/detector-env" || warn "detector environment: not created yet"
[ -f detector/pretrained/pnn_v2_fasterrcnn_640/best.pth ] && ok "detector code + weights: detector/" || warn "detector code + weights: not downloaded yet"
[ -x cellpose-env/bin/python ] && ok "Cellpose environment: cellpose-env" || warn "Cellpose environment: not created yet"
ls "$HOME"/.cellpose/models/cpsam* >/dev/null 2>&1 && ok "Cellpose weights cached in ~/.cellpose/models" || warn "Cellpose weights: downloaded on first run (~1.2 GB)"
n=$(find data -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l | tr -d ' ')
[ "$n" -gt 0 ] && ok "data/: $n subject folder(s)" || warn "data/: no subject folders yet (see data/README.md)"

echo
if [ "$MISSING" -eq 0 ]; then echo "Everything required is present. Next: scripts/install.sh"; else echo "Something required is missing (see [MISSING] above). install.sh will tell you what to install first."; fi
exit "$MISSING"
