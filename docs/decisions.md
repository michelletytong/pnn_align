# Decision log

How each rule was chosen, on what evidence, and what has not been checked. The scientist who owns the data reviewed the
galleries listed here by eye. Nothing below is a measured error rate unless it says so.

"Development dataset" means the one subject the thresholds were developed on. Its identity, section numbers and exact counts are
left out on purpose: the evidence is described in words, and the parameter values (the numbers that appear in `config/example.yaml`) are given exactly.

## 1. Detector
- **Choice:** the pretrained Faster R-CNN `pnn_v2_fasterrcnn_640` from ciampluca/counting_perineuronal_nets (commit and
  weights checksum in `scripts/setup_detector.sh`), applied unchanged. It was tried on our slide-scanner images before any training.
- **Evidence:** on a first section the high-score ("red", score >= 0.5) boxes were reviewed and judged to be PNNs. The lower-score
  boxes ("yellow") are a mix of real and not-real PNNs, and the mix depends on the section (reviewed on two sections).
- **Input detail:** the detector needs 8-bit input; on 16-bit input it returned nothing. Its score is not a probability and
  is not comparable across sections.

## 2. PNN call (`PNN_detector`, `PNN_ring`, `uncertain`)
- **Rule:** `PNN_detector` if score >= 0.5. A lower-scoring box becomes `PNN_ring` if the WFA ring around its cell has ring
  ratio AND coverage >= the 25th percentile of that section's `PNN_detector` boxes. The rest are `uncertain`.
- **Evidence:** galleries of all PNN_detector and PNN_ring cells in two sections were reviewed; the reviewer found no
  false positives among them. Some real PNNs remain in `uncertain`. **Recall was not measured.**
- **Not verified:** the other sections were not reviewed tile by tile. The thresholds were set on the two reviewed sections.

## 3. Matching a detection to a cell
- **Rule:** the Xenium nucleus masks are used. For each PNN-called detection every nucleus with centroid within 20 px of the
  box centre is scored by the WFA ring around it (1-6 px shell vs 10-18 px background, score = ratio x (0.5 + coverage over
  12 sectors)). The ring choice overrides the box-centre match. One detection per cell.
- **Evidence:** galleries of the matches in the same two sections were reviewed: judged "near perfect", with one known mismatch.

## 4. Tie-break by distance to the box centre
- **Problem:** in roughly a fifth of detections the second-best ring scored within 25% of the best, so the winner was nearly arbitrary.
- **Rule:** rings scoring >= 80% of the best are tied; the tied nucleus nearest the box centre wins (`match.ring_pick_fraction`).
- **Evidence:** it changes a small share of PNN detections (about 8% overall in the development dataset), always near
  ties. Side-by-side galleries of the changes in two sections were reviewed: the new rule
  was judged better. Few boxes contain a second PNN detection, so the near ties are mostly one net touching several nuclei.
- **Not verified:** the 80% value was not tuned; other sections were not reviewed.

## 5. Net-offset flag
- **Problem:** some matched nets are not around their cell (a net whose owner is out of the Xenium plane, or not segmented).
- **Measure:** the distance from the nucleus centre to the centre of mass of the bright WFA (> 1.15 x background, within
  20 px of the nucleus edge), divided by the size of the bright region (`pnn_offset_norm`).
- **Rule:** above 0.5 the status becomes `flagged` (`match.max_net_offset`); the earlier status is kept in `pnn_status_before_flag`.
- **Evidence:** galleries of the most centred and the most off-centre L2/3 IT cells, and a ladder gallery across offset
  levels 0.2-0.3, 0.3-0.4, 0.4-0.5 and >0.5 over all cell types, were reviewed. The reviewer judged that above 0.5 the
  matches are errors. No tile in the 0.4-0.5 block was called wrong, but offsets between 0.4 and 0.5 may still hide errors.
- A few percent of the PNN cells are flagged in the development dataset, spread over Pvalb, L2/3 IT and other cell types.

## 6. DAPI nucleus check and the IoU filter
- **Problem:** the histology (WFA) is re-processed after Xenium; the slice can move or fold. Cells whose nucleus does not agree with the
  histology DAPI have less reliable WFA measurements.
- **Method:** Cellpose-SAM v2 (`cpsam_v2`, default diameter, CPU; the Apple GPU backend crashed with the pinned torch; a fixed diameter of 11 or 15 was several times
  slower with the same counts on a 600 x 600 px test crop) on the DAPI channel. IoU of every Xenium nucleus with every overlapping Cellpose nucleus.
- **Alignment evidence:** tile cross-correlation and matched-pair centroids show that the two nucleus sets agree to
  within about 1 px everywhere. No section-wide shift.
- **Rule:** `keep_dapi_iou = dapi_iou >= 0.3`. Chosen by the data owner from three options (any overlap, IoU 0.3, IoU 0.5; they excluded roughly
  a twelfth, a fifth and a third of the cells), after seeing example tiles at IoU 0.1 to 0.9. IoU 0.3 excludes only a few percent of the PNN cells.
- **Evidence it matters:** as the IoU requirement rises, the share of cells with a PNN rises steeply, the share of PNN cells that are
  `flagged` falls several-fold, and the median net offset falls. The trend is the same in tissue with no suspect blocks, so it is not
  only damaged regions. IoU alone predicts a single cell's offset poorly (Spearman about -0.1).
- **DAPI-only nuclei** (best IoU < 0.1; a few percent of Cellpose nuclei) are not in the cell table and are left out of the DAPI-side counts.
  **Xenium-only nuclei** (about a tenth of Xenium nuclei) are mostly real DAPI that Cellpose missed in dense, blurred or overexposed spots (their DAPI is on average half as bright as
  matched nuclei but above tissue median in nearly all), so a Xenium-only nucleus on its own is not a tissue-damage signal; almost none of them carry a PNN match.
  A whole block where at least 30% of the Xenium nuclei are Xenium-only (a cyan region) is different: the DAPI there is missing or poor over an area, which is what
  folded, torn or out-of-focus tissue looks like (see "Exclusion by region" below).
- **Suspect tissue:** blocks (100 px, step 50) where >= 30% of DAPI nuclei (and >= 5) have no Xenium nucleus. Most sections have none; a few have many (visible haze, a gap and a straight band in the DAPI); warning at >= 20.
  Only a small fraction of the PNN/flagged cells lie in suspect blocks.
- **Exclusion by region (added after review of the overview figures):** the data owner reviewed the overview figures and judged that the magenta (DAPI-only) and cyan (Xenium-only) squares of `qc_dapi_overview.png` both pick out folded or damaged tissue well, so every cell inside either colour (`in_suspect_region`) is excluded, whatever its IoU. Elsewhere the IoU rule applies. The combined flag is `keep_cell`; the quality-check step (step 4) writes both columns. In the development dataset about 2% of the cells, and well under 1% of the PNN/flagged cells, lie in suspect regions.
- **Tried and dropped:** a mask that only removed empty background; a per-nucleus local-density rule (excluded almost nothing); a crowding rule (more than 1.7x typical
  nuclei per block), which flagged normal dense layers.
- **Not verified:** only part of the development dataset's sections has been run through the DAPI step; whether low-IoU cells are mis-segmented, moved, or in another focal plane is
  not separated; two sections had a lower strict (IoU >= 0.5) match rate than the rest, and the decision is to exclude the magenta and cyan suspect regions and keep the rest by the IoU rule, so a separate explanation was not pursued; no fold was independently confirmed on the slide.

## Not verified / known limits
- Recall of the detector; the thresholds were set on two sections of one subject.
- The detector runs on the aligned, resampled image, not on the original scan. Pixel size is inferred, not confirmed.
- Two real PNNs closer than about 22 px cannot both be detected (non-maximum suppression, no two PNN detections are closer
  than 21.9 px); densely packed nets may be under-counted.
- PNN calls on L2/3 IT excitatory cells are fewer and weaker; whether some are false matches from another focal plane is
  open (see the offset flag).
- No uncertainty estimate for the calls; no second reviewer.
