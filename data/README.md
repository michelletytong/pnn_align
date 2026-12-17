# data/

Put your input files here. Everything in this folder except this README is git-ignored, so no data is ever committed.

```
data/
  <subject>/
    aligned_images/section_N_aligned.tif          aligned image, channel 0 = DAPI, channel 1 = WFA
    CELL_INFO/section_N_cell_mapp_with_pnn.csv    one row per Xenium cell
    xenium/section_N.zarr.zip                     Xenium label masks (nucleus + cell)
```

`N` is the section number. If your config leaves out `paths.aligned_tif`, `paths.cell_info` and `paths.xenium_zip` (as
`config/example.yaml` does), the pipeline looks for the files exactly as above, using the `subject` from the config.
Run the command from the repository's top folder, because `data/` is found relative to where you run it. File formats are described in [../docs/inputs.md](../docs/inputs.md).

You can keep your data somewhere else instead (for example on a shared drive):
just set those three paths in the config.
