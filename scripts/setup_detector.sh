#!/usr/bin/env bash
# Fetch the PNN detector (ciampluca/counting_perineuronal_nets, Apache-2.0) at the commit used for the published results,
# download the pretrained weights and verify them. Usage: scripts/setup_detector.sh [target_dir]   (default ./detector)
# WEIGHTS_URL can be overridden (e.g. a file:// URL to a copy you already have).
set -euo pipefail
TARGET="${1:-detector}"
COMMIT="9ea18287b612b8ba6da7cbe614a5f34be5a33292"
WEIGHTS_URL="${WEIGHTS_URL:-https://github.com/ciampluca/counting_perineuronal_nets/releases/download/v0.5/pnn_v2_fasterrcnn_640.zip}"
WEIGHTS_SHA256="144e6fc436fe932ab9a65921c7a19c0f6fb3f62850a7c2f3d06f9d355ec305e7"   # best.pth inside the zip

if [ ! -d "$TARGET/.git" ]; then
  git clone https://github.com/ciampluca/counting_perineuronal_nets.git "$TARGET"
fi
git -C "$TARGET" checkout --quiet "$COMMIT"

mkdir -p "$TARGET/pretrained"
if [ ! -f "$TARGET/pretrained/pnn_v2_fasterrcnn_640/best.pth" ]; then
  tmp="$(mktemp -d)"
  curl -fL "$WEIGHTS_URL" -o "$tmp/w.zip"
  unzip -q "$tmp/w.zip" -d "$TARGET/pretrained"
  rm -rf "$tmp"
fi

if command -v sha256sum >/dev/null; then got="$(sha256sum "$TARGET/pretrained/pnn_v2_fasterrcnn_640/best.pth" | cut -d' ' -f1)"
else got="$(shasum -a 256 "$TARGET/pretrained/pnn_v2_fasterrcnn_640/best.pth" | cut -d' ' -f1)"; fi
if [ "$got" != "$WEIGHTS_SHA256" ]; then echo "weights checksum mismatch: $got" >&2; exit 1; fi
echo "detector ready in $TARGET (commit ${COMMIT:0:8}, weights verified)"
