# pnn_align: Stage 1

## Pipeline at a glance

Each step lists the source file in `src/pnn_align/` that does the work.

```
INPUTS (made upstream)           STEPS (per section)                              OUTPUTS (output/<subject>/section_N/)
──────────────────────           ───────────────────                              ─────────────────────────────────────

┌ Own DAPI masks ┐  - - - - ┐
│   (optional)   │          ▼
└────────────────┘   ┌───────────────────────────────┐
                     │ 0  segment                    │ ─────────────────────►  dapi_nuclei.tif
┌────────────────┐   │ Cellpose finds nuclei in the  │                         dapi_segmentation.json
│ Aligned image  │─DAPI► DAPI channel                │                         cellpose.log
│ ch0 DAPI       │   │ dapi.py, cellpose_worker.py   │
│ ch1 WFA        │   │ (Cellpose env, 30-50 min)     │
│                │   └───────────────┬───────────────┘
│                │                   ┆ dapi_nuclei.tif (dashed route to match)
│                │   ┌───────────────────────────────┐
│                │─WFA► 1a  detect                   │ ─────────────────────►  PNNfcnn_raw.csv
└────────────────┘   │ Faster R-CNN draws PNN boxes  │                         PNNfcnn_input_wfa_u8.tif
                     │ detect.py (detector env)      │                         PNNfcnn_detector.log
                     └───────────────┬───────────────┘
                                     │ boxes + scores
                     ┌───────────────▼───────────────┐
                     │ 1b  call                      │ ─────────────────────►  PNNfcnn_called.csv
                     │ score + WFA ring:             │
                     │ pnn or uncertain              │
                     │ calls.py                      │
                     └───────────────┬───────────────┘
                                     │ calls
                     ┌───────────────▼───────────────┐
┌────────────────┐   │ 2  match                      │ ═════════════════════►  ★ cells.csv  (THE RESULT)
│ Cell table     │──►│ box -> Xenium cell            │                         PNNfcnn_matched.csv
│ (.csv)         │   │ net-offset: pnn / flagged     │                         PNNfcnn_unassigned.csv
└────────────────┘   │ DAPI check: dapi_iou,         │                         dapi_blocks.csv
┌────────────────┐   │   keep_dapi_iou               │
│ Xenium label   │──►│ match.py, dapi.py             │◄┈┈┈┈ dapi_nuclei.tif
│ masks (.zarr)  │   └───────────────┬───────────────┘
└────────────────┘                   │ cells.csv + masks
                     ┌───────────────▼───────────────┐
                     │ 4  quality check              │ ─────────────────────►  PNNfcnn_qc_matches.png
                     │ figures to check by eye;      │                         qc_dapi_examples.png/.csv
                     │ marks cells in suspect regions│                         qc_dapi_overview.png
                     │ qc.py, dapi.py, pipeline.py   │                         (+ in_suspect_region, keep_cell in cells.csv)
                     └───────────────────────────────┘

Every section also writes:  manifest.json  (settings, versions, hashes, timing)   -> manifest.py
                            ../summary.csv (one row per section)
```

Dashed lines (`- - -`, `┆`, `┈`) mark the optional input and the `dapi_nuclei.tif` route to `match`. `call` and `match` also read the
WFA channel; those arrows are left out to keep the picture readable.

Files that support every step: `pipeline.py` (runs the steps per section and skips finished ones), `cli.py` (the
`python -m pnn_align` command), `config.py` (reads the config file), `data_io.py` (loads the images, masks and cell table),
`manifest.py` (records settings, versions and hashes).

## What this does, in plain terms

Some neurons are wrapped in a mesh of extracellular material called a **perineuronal net (PNN)**. We can see PNNs in a
histology image stained with WFA. We can see each cell's gene expression in a Xenium experiment on the same tissue slice.
This program connects the two. For every Xenium cell it answers: *is there a PNN around this cell?*

It also checks how well each cell's nucleus in the Xenium data lines up with the nuclei seen in the histology DAPI image. The
slice is re-stained and imaged after Xenium, and it can move or fold on the slide. Where the two images disagree, the WFA
signal measured around a Xenium cell is less trustworthy.

**You give it:** the aligned WFA and DAPI images and a table of Xenium cells (see [docs/inputs.md](docs/inputs.md)).
**You get back:** one table per tissue section (`cells.csv`). Each row is one Xenium cell. The `pnn_status` column says:

| `pnn_status` | Meaning |
|---|---|
| `pnn` | A net was detected and it wraps this cell. |
| `flagged` | A net was detected nearby but it doesn't seem to belong to this cell. Leave these cells out of both the PNN-positive and PNN-negative groups, or include them on purpose. |
| `uncertain` | The detector found something faint. We aren't sure it's a real net. |
| `no_detection` | No net was found near this cell. |

Four more columns describe the nucleus check: `dapi_iou` (how well the nuclei overlap, 0 to 1), `keep_dapi_iou` (True if
`dapi_iou` is at least 0.3), `in_suspect_region` (True if the cell lies in a possibly folded or damaged part of the section) and
**`keep_cell`** (True if the IoU is good *and* the cell is outside every suspect region). `keep_cell` is the column to filter on.

## Words used in this README

| Term | What it means here |
|---|---|
| **Detector / Faster R-CNN** | A neural network that looks at an image and draws boxes around objects. Here the objects are PNNs. |
| **Score** | How confident the detector is in a box. It is *not* a true probability, and it can't be compared across sections. |
| **Segmentation** | Labelling every pixel with the object it belongs to (here, each nucleus), like painting each nucleus a different colour. |
| **Mask / label image** | The result of segmentation: an image where each pixel holds the ID number of the nucleus or cell it belongs to (0 = background). |
| **IoU** (intersection over union) | How well two outlines overlap: (area they share) ÷ (area covered by either). 1 means identical and 0 means no overlap. |
| **Ring** | A thin band of pixels just outside a nucleus. A real net shows up as bright WFA signal in this band. |
| **Hash** | A short fingerprint computed from a file or a set of settings. If the input changes at all, the fingerprint changes. We use hashes to check we have the right file (SHA-256, git commit hash) and to skip work that is already done. |
| **Environment** | A separate, self-contained installation of Python and its libraries. This project uses three, because the tools need different versions. |
| **Config file** | A text file (`.yaml`) where you list your file paths and settings, so you don't have to edit the code. |
| **CLI flag** | An option you add after a command, such as `--force`. |

## What it does, step by step

The program runs a series of steps on each section, one after another. Each step reads the previous step's output.

| Step | Name | What happens |
|---|---|---|
| 0 | `segment` | **Every section:** Cellpose-SAM v2 (`cpsam_v2`, default diameter, CPU) segments the histology DAPI channel into nuclei (`dapi_nuclei.tif`). About 30-50 min per section on a laptop CPU. Skipped if `dapi.enabled: false`; replaced by precomputed label tifs if `dapi.mask_path` is set. |
| 1a | `detect` | The WFA channel is converted to 8-bit (1st-99.8th percentile of non-zero pixels) and passed to the pretrained Faster R-CNN (`pnn_v2_fasterrcnn_640`). All boxes are kept (score >= 0). |
| 1b | `call` | A box with score >= 0.5 is a `PNN_detector` call. A lower-scoring box becomes `PNN_ring` if the WFA ring around its cell has ring ratio AND coverage >= the 25th percentile of that section's `PNN_detector` boxes. Everything else is `uncertain`. |
| 2 | `match` | Links each box to a cell through the Xenium nucleus and cell masks. PNN calls use the **ring method** (below); `uncertain` ones use the box centre only. |
| 4 | `qc` | Draws pictures so *you* can check the results by eye (see [Where to find the figures](#where-to-find-the-figures-for-manual-inspection)). |

### How a box gets matched to a cell

A box is only a rectangle, so we have to decide which cell it belongs to. Several nuclei can sit under one box. For each
nucleus whose centre lies within 20 px of the box centre, we measure the WFA signal in a 1-6 px shell around it (compared with a
10-18 px background band). The nucleus with the strongest ring wins, because a net should wrap tightly around its cell.
Rings scoring at least 80% of the best ring (`match.ring_pick_fraction`) count as tied, and the **tied nucleus nearest the box
centre wins**. A clearly stronger ring still wins outright. The ring choice **overrides** the box-centre match
(`pnn_match_type = ring_override`). The box centre is only the fallback (`in_nucleus`, `in_cell`, `near_nucleus` <= 6 px).

Nucleus IDs are not cell IDs: each nucleus is linked to the cell mask that holds most of its pixels. A cell keeps at most one
detection (PNN call first, then score).

### The net-offset check (`flagged`)

A matched net should wrap its nucleus. For each PNN cell the program finds the bright WFA signal around the nucleus (signal
> 1.15 x background, within 20 px of the nucleus edge). It then measures how far the centre of mass of that bright region lies from
the nucleus centre, divided by the size of the bright region (`pnn_offset_norm`).

If this is above `match.max_net_offset` (0.5), the net is not around the cell: the status becomes `flagged` and
`pnn_flag = net_off_centre`. The earlier status stays in `pnn_status_before_flag`. The 0.5 cutoff was set by reviewing galleries
of the development dataset. Set the threshold to 0 to disable the check. Uncertain cells are never flagged.

### The DAPI nucleus check

The Xenium nuclei and the histology DAPI come from two separate imaging runs, so they can disagree. Per Xenium cell:

- `dapi_iou` is the best IoU between any of its nuclei and a Cellpose nucleus.
- `keep_dapi_iou` is `dapi_iou >= dapi.min_iou` (0.3).

Cells with `keep_dapi_iou = False` stay in the table (like `flagged`); you decide whether to use them. A nucleus whose best IoU
is below `dapi.only_iou` (0.1) has no counterpart. It is either "DAPI-only" (a Cellpose nucleus without a Xenium nucleus) or
"Xenium-only". DAPI-only nuclei are not in the cell table and are left out of the DAPI-side match rates.

The program also divides the section into square blocks of `dapi.block_px` (100) px. A block is a **suspect region** when at least
30% of the DAPI nuclei in it are DAPI-only (drawn **magenta** in `qc_dapi_overview.png`) or at least 30% of the Xenium nuclei in it are
Xenium-only (drawn **cyan**). These mark possible folded, moved or damaged tissue. Sections with 20 or more DAPI-only blocks get a warning.

- The quality-check step (step 4) adds the two columns below to `cells.csv`, so run it before filtering.
- `in_suspect_region` is True for every cell that lies inside one of the squares drawn in that figure.
- `keep_cell` is `keep_dapi_iou` and not `in_suspect_region`. Every cell and PNN inside a suspect region is excluded, and the cells
  elsewhere in the section are kept wherever their IoU is good.

## Install

One command sets up everything, on macOS, Linux and Windows. The only thing you need beforehand is
[git](https://git-scm.com/downloads), plus either [uv](https://docs.astral.sh/uv/getting-started/installation/) or any Python 3.8+
to start the installer:

```bash
uv run --no-project scripts/install.py      # if you have uv
python3 scripts/install.py                  # if you have Python instead (Windows: py scripts\install.py)
```

To see what your computer has first, without changing anything, add `--check`.

The installer takes roughly 5-15 minutes and about 5 GB of disk, and can be re-run safely. It:

1. checks disk space, memory, git and uv. If uv is missing it downloads a pinned, checksum-verified copy into `.tools/` in this
   folder. Nothing is installed system-wide.
2. builds the three environments below. uv supplies the exact Python each one needs, using one already on your machine or
   downloading a private copy, so you do not need conda or any particular Python.
3. fetches the detector code into `detector/`, at the commit used for the published results, and downloads and verifies the
   pretrained weights (about 330 MB).
4. writes `config/my.local.yaml` with the environment paths filled in (an existing file is never overwritten).
5. runs the tests on synthetic data.

| Environment | Folder | Python | Used for |
|---|---|---|---|
| pipeline | `.venv` | 3.13 | the program itself (`envs/pipeline-requirements.txt`) |
| detector | `detector-env` | 3.8 (with torch 1.11) | the PNN detector (`envs/detector-requirements.txt`) |
| Cellpose | `cellpose-env` | 3.12 | the DAPI nucleus step (`envs/cellpose-requirements.txt`) |

Three environments are needed because the tools require different versions. The detector and Cellpose are called as external
processes (`detector.python` and `dapi.python` in the config).

Options and things to know:

- `--only pipeline,detector-env,detector,cellpose` installs just the parts you list. `--no-test` skips the tests.
- An environment folder that already exists with a different Python is left alone and reported. Add `--recreate` to rebuild it.
- `--uninstall` deletes the three environments, `detector/` and `.tools/` after asking (with `--only`, just those parts). It
  leaves your configs, `data/`, `output/`, the Cellpose weights in `~/.cellpose/models` and uv's own downloads alone.
- **Linux:** torch is installed as the CPU build, which is what the pipeline uses by default. Add `--gpu` for the CUDA builds.
- **C++ compiler (optional):** two packages of the detector environment (`torchsort`, `cffi`) have to be compiled on some
  platforms. PNN detection does not use them. The installer tests the compiler first by building a small program. If there is
  none, or it does not work, it says so and leaves those packages out. If the compiler works, any install error stops the
  installer; nothing is skipped silently. `--no-compile` leaves them out on purpose.
- **Windows:** the installer has been tested on macOS (Apple silicon) and Linux (x86_64). On Windows it has not been tested yet.

### Manual install with conda

If you prefer conda (or your cluster provides it), you can build the three environments yourself. The pipeline only needs the path
of each environment's Python in the config, so it does not matter which tool created them.

```bash
# 1. the pipeline
conda create -y -n pnn_align python=3.13 && conda activate pnn_align
pip install -r envs/pipeline-requirements.txt && pip install -e .

# 2. the detector. torch must go in first: torchsort is built from source and needs it
conda create -y -n pnn_detector python=3.8 && conda activate pnn_detector
pip install torch==1.11.0 torchvision==0.12.0      # Linux, CPU only: add --extra-index-url https://download.pytorch.org/whl/cpu
pip install -r envs/detector-requirements.txt      # same --extra-index-url here if you used it above

# 3. Cellpose
conda create -y -n pnn_cellpose python=3.12 && conda activate pnn_cellpose
pip install -r envs/cellpose-requirements.txt

# 4. the detector code and verified weights (this part of the installer uses neither uv nor conda)
python scripts/install.py --only detector
```

Then copy `config/example.yaml` to `config/my.local.yaml` and set `detector.python` and `dapi.python` to the two interpreters
(`conda run -n pnn_detector which python` and `conda run -n pnn_cellpose which python` print them), and run the pipeline from the
`pnn_align` environment.

Step 2 needs a working C++ compiler for `torchsort` (and for `cffi` on Apple silicon). Without one, delete the `torchsort` and
`cffi` lines from a copy of `envs/detector-requirements.txt` and add `--no-deps` to that install; PNN detection does not use them.
The installer's other fixes (such as torch 1.11 on Linux with glibc 2.41 or newer) are not applied on this route.

The Cellpose-SAM v2 weights (`cpsam_v2`, about 1.2 GB) are downloaded by Cellpose itself on first use and cached in
`~/.cellpose/models`. Their SHA-256 hash (recorded in every `dapi_segmentation.json`) was
`0f1cc3f7ecdd8a037a57c6c48d9d8921391be4cbce3fa9f13c3e3a2e1253c667` for the masks we used to develop the pipeline.

## Run

Put your input files in `data/<subject>/` (layout in [data/README.md](data/README.md); the folder is git-ignored). If the config does not
set `paths.aligned_tif`, `paths.cell_info` and `paths.xenium_zip`, the pipeline looks there. Run it from this repository's top folder.
If your files are elsewhere, set those three paths in the config.

```bash
cp config/example.yaml config/mysubject.local.yaml          # edit the paths; *.local.yaml is git-ignored
python -m pnn_align --config config/mysubject.local.yaml                         # all sections found in the data folder (the default)
python -m pnn_align --config config/mysubject.local.yaml --sections 1,3,5-8      # only these; --force redoes, --steps segment,detect,call,match,qc

# the same config for another subject (its files in data/<other_subject>/):
python -m pnn_align --config config/mysubject.local.yaml --subject <other_subject> --sections 1-4
```

`--subject` replaces `paths.subject` in the config, so one config can serve every subject (paths may also contain `{subject}`).
`--sections` picks which sections to run. The default, `all`, runs every section that has an aligned image (a file matching `paths.aligned_tif`)
in the data folder, and runs all five steps on each. `--force` redoes steps even if their results already exist. `--steps` runs only the
steps you list.

Rough run time per section on a laptop CPU (measured on our development dataset): `segment` (Cellpose) 30-50 minutes, `detect` about
1 minute, `call`, `match` and `qc` a few seconds each. `segment` dominates, and is skipped when a precomputed mask is
configured (`dapi.mask_path`).

Inputs are described in [docs/inputs.md](docs/inputs.md). They are produced upstream; this repository does not create them
and does not contain data. Xenium label masks are read directly from the `.zarr.zip` files; nothing is extracted.

Tests: `python -m pytest -q` runs on synthetic data. Two regression tests need our real development data (not included in this repository) and are skipped
unless `PNN_ALIGN_TEST_CONFIG` points at a config for it.

How each rule and threshold was chosen, and what has not been verified: [docs/decisions.md](docs/decisions.md).

## Where to find the figures for manual inspection

Step 4 (`qc`) writes them for every section it runs. Open them before trusting the `dapi_*` columns. When the run finishes it
prints a reminder with the full paths of the two DAPI figures; `PNNfcnn_qc_matches.png` is in the same folder. They sit in the
section's output folder, `output/<subject>/section_N/`:

| File | What to look at |
|---|---|
| `qc_dapi_examples.png` (+ `qc_dapi_examples.csv`, the table behind it) | One column per IoU band (0.08-0.15, 0.25-0.35, 0.45-0.55, 0.65-0.75, 0.85-1.0), 3 randomly chosen nucleus pairs each. Cyan = Xenium nucleus, magenta = Cellpose nucleus, IoU printed on the tile. Check that the outlines at IoU >= 0.3 (the cutoff for `keep_dapi_iou`) really are the same nucleus. The pick is random but seeded (`dapi.example_seed`), so a rerun shows the same tiles. |
| `qc_dapi_overview.png` (+ `dapi_blocks.csv`) | The whole section with the DAPI-only blocks marked: possible folded, moved or damaged tissue. Sections with 20 or more such blocks also get a warning in `summary.csv`. |
| `PNNfcnn_qc_matches.png` | Every PNN cell, then every flagged one (magenta border), to check the PNN-to-cell matches. |

To see them again without rerunning anything, open those files; they are only rewritten when step 4 runs again. To rerun only
the drawing, use `--steps qc` (it reads the saved output of steps 0-3 and takes seconds, not the Cellpose time), e.g.
`python -m pnn_align --config config/x.local.yaml --sections 12 --steps qc --force`.

## Outputs (`output/<subject>/section_N/`)

| File | Content |
|---|---|
| `cells.csv` | **the result**: all input cell columns + `pnn_status`, `pnn_rule`, `pnn_match_type`, `pnn_det_id`, `pnn_det_score`, `pnn_ring_ratio`, `pnn_ring_cov`, `pnn_offset_px`, `pnn_offset_norm`, `pnn_status_before_flag`, `pnn_flag`, **`dapi_iou`, `keep_dapi_iou`, `in_suspect_region`, `keep_cell`**, ... (old `pnn_mask` / `wfa_*` columns are dropped on purpose) |
| `PNNfcnn_raw.csv` | **PNNfcnn** = the pretrained Faster R-CNN PNN detector. This is its direct output, one row per detection (box centre `X`, `Y`, `score`). Every PNN-detector file is prefixed `PNNfcnn_` |
| `PNNfcnn_called.csv` | every detection with score, ring features and `call` |
| `PNNfcnn_matched.csv` | per detection: point-based vs ring-based nucleus, chosen cell, match type |
| `PNNfcnn_unassigned.csv` | detections that reached no cell (never silently dropped) |
| `PNNfcnn_input_wfa_u8.tif`, `PNNfcnn_detector.log`, `PNNfcnn_qc_matches.png` | the 8-bit WFA image fed to the detector, the detector's log, and the PNN-to-cell match gallery |
| `dapi_nuclei.tif`, `dapi_segmentation.json`, `cellpose.log` | Cellpose nucleus labels of the histology DAPI, its versions and settings |
| `dapi_blocks.csv` | per 100 px block: nuclei of each method and how many have no counterpart (the data behind `qc_dapi_overview.png`) |
| `qc_dapi_examples.png/.csv`, `qc_dapi_overview.png` | figures for manual inspection (and the table behind the examples) |
| `manifest.json` | parameters, software versions, detector git hash + weights SHA-256, per-step hash and timing, warnings |
| `../summary.csv` | one row per section (counts, thresholds, % Pvalb among PNN cells, non-neuronal PNN cells, DAPI nucleus counts and match rates, cells excluded by `keep_dapi_iou`, cells in suspect regions and in total (`n_cells_in_suspect_regions`, `n_cells_excluded_total`), DAPI-only blocks, warnings, errors) |

Steps are skipped when their inputs and parameters are unchanged (this is checked with a chain of hashes stored in the
manifest). A failing section is recorded in `summary.csv` and the others keep going (exit code 1).

## Joining with other datasets

`cells.csv` has cell types and PNN calls but **no measurements from other datasets**, such as gene expression counts or calcium-imaging
traces. To ask, for example, which genes differ between PNN cells and other cells, or how PNN cells respond in an imaging session, join
`cells.csv` with a table that has one row per cell, on an ID that both tables share.

| ID column in `cells.csv` | What it is | Use it to join with |
|---|---|---|
| `cell_id` | The Xenium cell ID, e.g. `aaabglbi-1` | Any table that uses Xenium cell IDs, such as a Xenium cell-by-gene table (one row per cell, one column per gene) |
| `mask_id` | The cell's number in the Xenium cell mask (1, 2, 3, ...); this pipeline uses it internally | Anything else keyed by the label number of the cell mask |
| `row_aligned`, `col_aligned` | The cell's position in the aligned image, in pixels | Data from another modality, such as calcium imaging, that has no Xenium cell IDs: first match its cells to Xenium cells by position, then join on `cell_id` |

`cell_id` and `mask_id` are unique within a section. This pipeline never reads your other dataset, so **check that the IDs overlap before
you trust the join** (step 2 of the example below does this). Matching cells from another modality to Xenium cells (registration, and
choosing a distance cutoff) is outside this pipeline.

The example uses a Xenium cell-by-gene table; any table indexed by `cell_id` works the same way.

```python
import pandas as pd

# 1. the result of this pipeline for one section (run it through step 4 first, so the keep_cell column exists)
cells = pd.read_csv("output/<subject>/section_8/cells.csv", low_memory=False)

# 2. your other dataset: one row per cell, indexed by Xenium cell ID (here a cell-by-gene table, one column per gene)
other = pd.read_csv("section_8_expression.csv", index_col="cell_id")      # or build it from your own data
print("cells found in the other table:", cells.cell_id.isin(other.index).mean())   # should be close to 1.0

# 3. keep cells with good DAPI agreement that are outside suspect regions, and drop uncertain / flagged cells
use = cells[cells.keep_cell & cells.pnn_status.isin(["pnn", "no_detection"])]

# 4. attach the PNN status to the other data of each cell
joined = use[["cell_id", "pnn_status"]].join(other, on="cell_id", how="inner")
print(joined.groupby("pnn_status").size())            # how many cells in each group
```

Things to keep in mind:
- **Filter with `keep_cell`.** It is False for cells whose nucleus does not agree with the histology DAPI and for cells inside
  possibly folded or damaged tissue (see [The DAPI nucleus check](#the-dapi-nucleus-check)).
- **Decide what to do with `flagged` and `uncertain` cells.** Leave them out of both groups (as above) or include them on purpose.
- **Join one section at a time.** IDs are only unique within a section, so add a `section` column before you combine sections.

## Conventions and assumptions to know about

- **Cellpose settings.** Cellpose is called with the stated `dapi.*` settings (model, diameter, batch size, our own 1-99.8 percentile
  normalisation). Every other `eval()` option is left at the pinned Cellpose version's default (for 4.2.1.1: `flow_threshold` 0.4,
  `cellprob_threshold` 0.0, `min_size` 15, ...). The values in force are written to `eval_defaults` in each `dapi_segmentation.json`.
- **Image orientation.** Aligned images are `[row, col]`; Xenium labels (level `2`, ~1/4 resolution) are `[y, x]` and are
  **transposed** on load. The orientation is verified for every section: DAPI must be >= 5x brighter inside nuclei than outside
  (about 14x when correct, about 1.6x when flipped), otherwise the section fails loudly.
- **Cell table input.** It is a CELL_INFO-style CSV (needs `mask_id`, `geometry`, `x_loc` = row, `y_loc` = col). Cell types come
  from it unchanged. Building that table from the Xenium data is not part of this package yet.
- **DAPI masks.** The DAPI nucleus step runs Cellpose on the aligned DAPI channel. Its masks must be in the aligned frame; a mask
  of another shape is an error. Cellpose tends to miss nuclei in dense, blurred or overexposed spots (about 16-25% of Xenium
  nuclei have no Cellpose partner at IoU 0.3), so `keep_dapi_iou = False` is a statement about agreement, not proof that the
  Xenium cell is wrong.
- **Pixel size.** About 0.85 um in the aligned frame (inferred from `x_loc = geometry // 4`; not confirmed), so all radii are in
  pixels and no micron conversion is done.
- **Detector input and score.** The detector runs on the *aligned* WFA image, not the original scan. Its score is not a probability
  and is not comparable across sections; that is why `uncertain` exists.
- **How thresholds were chosen.** The detector score cutoff and the ring-promotion rule were chosen by eye-review on two sections of
  our development dataset; the matching tie-break was reviewed on the same two sections; the net-offset cutoff was reviewed on
  galleries across all sections. Details and what remains unverified: [docs/decisions.md](docs/decisions.md).

## How this was developed

The code was written with the help of Claude (Anthropic) in Claude Code, and every decision about thresholds and rules was reviewed by
the data owner (see [docs/decisions.md](docs/decisions.md)). The pre-publication checks used the
[reproducible-bio skill](https://github.com/michelletytong/reproducible-bio), which follows the code-sharing guidelines of
Abdill, Talarico and Grieneisen (2024), "A how-to guide for code sharing in biology", PLOS Biology 22(9):e3002815
([doi:10.1371/journal.pbio.3002815](https://doi.org/10.1371/journal.pbio.3002815)).

## Credits and license

Detection uses the pretrained Faster R-CNN of [ciampluca/counting_perineuronal_nets](https://github.com/ciampluca/counting_perineuronal_nets)
(Apache-2.0; please cite their paper). It is fetched at a pinned commit, not copied into this repository.

The code in this repository is released under the [MIT License](LICENSE). The license covers the code only: it does not cover
data, the derived test tables, or the third-party model weights (Cellpose `cpsam_v2` and the PNN detector), which keep their own terms.
