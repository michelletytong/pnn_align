# Changelog

## Unreleased
- **One installer for macOS, Linux and Windows:** `scripts/install.py` (run with `uv run --no-project` or any Python 3.8+) replaces
  `scripts/install.sh`, `scripts/check_system.sh`, `scripts/setup_detector.sh` and `scripts/setup_cellpose.sh`, all removed. It
  needs only git. It uses [uv](https://docs.astral.sh/uv/), downloading a pinned copy into `.tools/` if uv is not installed, and uv
  supplies the exact Python of each environment (pipeline 3.13, detector 3.8, Cellpose 3.12). conda, a system `python3.12` and the
  `python3-venv` package are no longer needed. The detector environment is `./detector-env`.
- The installer checks the computer first, including a real compile test (`--check` reports only), writes `config/my.local.yaml` and runs the tests at the end.
- `--uninstall` removes what the installer created in the repository folder (asks first).
- Install problems fixed: `torchsort` failing because torch was not installed yet; packages being compiled from source because the
  environment was created with a Python that has no prebuilt wheels; torch 1.11 failing to load on Linux with glibc 2.41 or newer.
  On Linux the CPU builds of torch are installed by default (`--gpu` for the CUDA builds).

## 0.3.0
- **Renamed output files** of the PNN detector (Faster R-CNN) with a `PNNfcnn_` prefix: `detections_raw.csv` -> `PNNfcnn_raw.csv`, `detections.csv` -> `PNNfcnn_called.csv`, `detections_matched.csv` -> `PNNfcnn_matched.csv`, `unassigned_detections.csv` -> `PNNfcnn_unassigned.csv`, `wfa_u8.tif` -> `PNNfcnn_input_wfa_u8.tif`, `detector.log` -> `PNNfcnn_detector.log`, `qc_matches.png` -> `PNNfcnn_qc_matches.png`. Column names inside the files are unchanged.
- **Renamed** the package and command from `pnnpipe` to `pnn_align` (`python -m pnn_align`). Manifests written by earlier versions record the version under the key `pnnpipe`; new ones use `pnn_align`.
- New step `segment` (first step, every section): Cellpose-SAM v2 (`cpsam_v2`) segmentation; the weights SHA-256 is recorded in `dapi_segmentation.json` of the histology DAPI in its own environment
  (`dapi.*` config, `scripts/setup_cellpose.sh`, `envs/cellpose-requirements.txt`). **Breaking:** the DAPI step is on by default, so a
  config needs `dapi.python` (or `dapi.mask_path`, or `dapi: {enabled: false}`).
- Match step adds `dapi_iou` and `keep_dapi_iou` (IoU >= 0.3) to `cells.csv`; excluded cells are kept and flagged, not removed.
  Section QC in `summary.csv` (nucleus counts, match rates, DAPI-only nuclei, DAPI-only blocks) and a warning for suspect tissue.
- Figures for manual inspection: `qc_dapi_examples.png/.csv`, `qc_dapi_overview.png`; the run says they were saved.
- PNN columns and results are unchanged by this version (checked on 12 sections).

## 0.2.0
- Matching: tie-break by distance to the detector box centre among rings within 80% of the best (`match.ring_pick_fraction`).
- New status `flagged` for PNN cells whose net is off-centre from the matched nucleus (`match.max_net_offset`, 0.5);
  new columns `pnn_offset_px`, `pnn_offset_norm`, `pnn_status_before_flag`, `pnn_flag`; `n_ring_tied` in `PNNfcnn_matched.csv`;
  `n_flagged_cells` in `summary.csv`. QC galleries show flagged cells with a magenta border.
- Manifests no longer contain the home directory. `summarize` works when the cell table has no `class_name`.
- Repo: example config, pinned environments, detector setup script, input and decision docs.

## 0.1.0
- First version: detection (pretrained Faster R-CNN), PNN call, nucleus-mask matching with ring override, QC galleries, manifests.
