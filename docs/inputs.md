# Inputs

For each section the pipeline reads three files (paths in the config, `{section}` is replaced by the section number).
**None of them are produced by this repository, and no data is included in it.**
If the config leaves these paths out, they default to `data/<subject>/` (see [../data/README.md](../data/README.md); that folder is git-ignored).

## 1. Aligned image (`paths.aligned_tif`)
- A multi-channel TIFF, shape `(C, H, W)`, any integer dtype, at least 2 channels.
- Channel 0 = DAPI, channel 1 = WFA (configurable under `channels`). The WFA channel is stretched to 8 bit
  (1st to 99.8th percentile of non-zero pixels) before detection because the detector expects 0-255.
- Frame: `[row, col]`. This is the frame in which the cell table's `x_loc` / `y_loc` are given.

## 2. Cell table (`paths.cell_info`)
- A CSV with one row per Xenium cell. Required columns: `mask_id` (the cell label in the Xenium cell mask),
  `geometry` (`POINT (x y)`, Xenium pixels at full resolution), `x_loc` (= row in the aligned frame) and `y_loc` (= column).
  In our data `x_loc`, `y_loc` equal `geometry // 4`. Pixel size in the aligned frame was inferred (about 0.85 um), not confirmed.
- Any other columns are carried through unchanged. `class_name` and `subclass_name` (cell types) are used only for the
  summary table. Older columns `wfa_disk`, `wfa_ring1`, `wfa_ring2`, `pnn_mask` (an earlier ring-ratio PNN call) are dropped.

## 2b. DAPI nucleus masks (optional, `dapi.mask_path`)
- By default the pipeline makes them: Cellpose runs on channel `channels.dapi` of the aligned image (every section).
- To use your own, give `dapi.mask_path` a template with `{section}`: a 2-D integer label tif (0 = background) in the aligned
  `[row, col]` frame, the same shape as the aligned image.

## 3. Xenium label masks (`paths.xenium_zip`)
- A zipped spatialdata zarr (`*.zarr.zip`, zarr v3) with `labels/nucleus_labels/<level>` and `labels/cell_labels/<level>`.
  `match.label_level = "2"` is the pyramid level at about 1/4 of full resolution, the resolution of the aligned image.
- The arrays are `[y, x]` and are transposed on load to the aligned `[row, col]` frame. The orientation is verified for
  every section: DAPI must be at least 5 times brighter inside nuclei than outside (about 14x when right, about 1.6x when flipped).
- Nucleus ids are not cell ids; each nucleus is linked to the cell mask that holds most of its pixels.

## Where ours came from
For our development dataset, the aligned images and the cell table came from the lab's Code Ocean capsule (registration of the
histology to the Xenium section and cell-type mapping); the label masks come from the processed Xenium output of the same
subject. Another group must supply equivalent inputs in the formats above.
