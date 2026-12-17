"""Orchestration: run steps per section, skip steps whose inputs/parameters did not change, keep going on errors."""
from __future__ import annotations

import logging
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from . import dapi as dp
from . import manifest as mf
from .calls import add_ring_features, call_detections, smooth_wfa
from .config import Config, stable_hash
from .detect import detector_info, number_detections, read_detections, run_detector
from .data_io import check_frame, open_labels, read_aligned, read_cell_info, to_uint8
from .match import LabelIndex, build_cell_table, match_detections
from .qc import render_match_gallery

log = logging.getLogger(__name__)
STEPS = ("segment", "detect", "call", "match", "qc")
NONNEURONAL = "Glut|GABA"
REGION_COUNTS = ("n_cells_in_suspect_regions", "n_cells_excluded_total", "n_pnn_cells_excluded_total")   # written by the qc step


def dapi_mask_path(cfg: Config, section: int, out: Path) -> Path:
    """Where the DAPI nucleus labels of this section live: a precomputed mask (dapi.mask_path) or the one Cellpose writes."""
    return Path(cfg.dapi.mask_path.format(section=section, subject=cfg.paths.subject)).expanduser() if cfg.dapi.mask_path else out / "dapi_nuclei.tif"


def _outputs(cfg: Config, section: int, out: Path) -> dict[str, list[Path]]:
    on = cfg.dapi.enabled
    seg = [dapi_mask_path(cfg, section, out)] + ([] if cfg.dapi.mask_path else [out / "dapi_segmentation.json"])
    return {"segment": seg if on else [],
            "detect": [out / "PNNfcnn_input_wfa_u8.tif", out / "PNNfcnn_raw.csv"],
            "call": [out / "PNNfcnn_called.csv"],
            "match": [out / "cells.csv", out / "PNNfcnn_matched.csv", out / "PNNfcnn_unassigned.csv"] + ([out / "dapi_blocks.csv"] if on else []),
            "qc": [out / "PNNfcnn_qc_matches.png"] + ([out / "qc_dapi_examples.png", out / "qc_dapi_examples.csv", out / "qc_dapi_overview.png"] if on else [])}


def _step_hashes(cfg: Config, paths: dict[str, Path], det_info: dict, mask: Path) -> dict[str, str]:
    h_detect = stable_hash(cfg.normalize, cfg.channels.wfa, cfg.detector.min_score, cfg.detector.run_dir,
                           det_info.get("weights_sha256"), det_info.get("git_head"), det_info.get("git_dirty_files"),
                           mf.file_stamp(paths["aligned_tif"]) if paths["aligned_tif"].exists() else None)
    h_call = stable_hash(h_detect, cfg.call, mf.file_stamp(paths["cell_info"]) if paths["cell_info"].exists() else None)
    h_match = stable_hash(h_call, cfg.match, cfg.channels.dapi,
                          mf.file_stamp(paths["xenium_zip"]) if paths["xenium_zip"].exists() else None)
    d = cfg.dapi
    # segmentation depends on the image, the DAPI channel and the Cellpose settings (or on the precomputed mask file)
    h_segment = stable_hash(cfg.channels.dapi, d.model, d.diameter, d.device, d.batch_size, d.p_low, d.p_high, d.mask_path,
                            mf.file_stamp(mask) if d.mask_path and mask.exists() else
                            (mf.file_stamp(paths["aligned_tif"]) if paths["aligned_tif"].exists() else None))
    if d.enabled:   # appended only when on, so sections run before the DAPI step keep their cached PNN steps
        h_match = stable_hash(h_match, h_segment, d)
    h_qc = stable_hash(h_match, cfg.qc, d.enabled)
    return {"segment": h_segment, "detect": h_detect, "call": h_call, "match": h_match, "qc": h_qc}


def run_section(cfg: Config, section: int, steps=STEPS, force: bool = False, det_info: dict | None = None) -> dict:
    """Run the requested steps for one section. Returns the summary row (raises on failure)."""
    t_start = time.time()
    paths = cfg.section_paths(section)
    out: Path = paths["out"]
    out.mkdir(parents=True, exist_ok=True)
    det_info = det_info if det_info is not None else detector_info(cfg.detector)
    mask = dapi_mask_path(cfg, section, out)
    hashes = _step_hashes(cfg, paths, det_info, mask)
    man_path = out / "manifest.json"
    man = mf.load(man_path)
    man.setdefault("steps", {})
    man.update(section=section, subject=cfg.paths.subject, environment=mf.environment(), detector=det_info,
               inputs={k: str(v) for k, v in paths.items() if k != "out"})
    outs = _outputs(cfg, section, out)
    warnings: list[str] = []

    def up_to_date(step):
        s = man["steps"].get(step)
        return (not force) and s is not None and s.get("hash") == hashes[step] and all(p.exists() for p in outs[step])

    def finish(step, t0, extra=None):
        man["steps"][step] = {"hash": hashes[step], "finished": mf.now(), "seconds": round(time.time() - t0, 1),
                              **(extra or {})}
        mf.save(man_path, man)

    cache: dict = {}

    def aligned():
        if "wfa" not in cache:
            cache["dapi"], cache["wfa"] = read_aligned(paths["aligned_tif"], cfg.channels.dapi, cfg.channels.wfa)
        return cache["dapi"], cache["wfa"]

    # ---- step 0: segment the histology DAPI with Cellpose (every section) ----------------------------
    if "segment" in steps and cfg.dapi.enabled:
        if up_to_date("segment"):
            log.info("[s%d] segment: up to date", section)
        else:
            t0 = time.time()
            if cfg.dapi.mask_path:
                log.info("[s%d] segment: using precomputed mask %s", section, mask)
                dp.read_mask(mask)
                info = {"source": "precomputed", "mask": str(mask)}
            else:
                log.info("[s%d] segment: running Cellpose on the DAPI channel (slow on CPU: tens of minutes)", section)
                info = dp.segment_dapi(paths["aligned_tif"], cfg.channels.dapi, outs["segment"][0], outs["segment"][1],
                                       out / "cellpose.log", cfg.dapi)
            finish("segment", t0, {"info": info})
            for later in ("match", "qc"):
                man["steps"].pop(later, None)

    # ---- step 1a: detect -------------------------------------------------------------------------
    if "detect" in steps:
        if up_to_date("detect"):
            log.info("[s%d] detect: up to date", section)
        else:
            t0 = time.time()
            log.info("[s%d] detect: running detector", section)
            _, wfa = aligned()
            u8 = to_uint8(wfa, cfg.normalize.p_low, cfg.normalize.p_high)
            tifffile.imwrite(outs["detect"][0], u8)
            raw = run_detector(outs["detect"][0], outs["detect"][1], out / "PNNfcnn_detector.log", cfg.detector)
            finish("detect", t0, {"n_detections": int(len(raw))})
            for later in ("call", "match", "qc"):
                man["steps"].pop(later, None)

    # ---- step 1b: PNN calls ----------------------------------------------------------------------
    cells = None
    if "call" in steps:
        if up_to_date("call"):
            log.info("[s%d] call: up to date", section)
        else:
            t0 = time.time()
            raw = read_detections(outs["detect"][1])
            cells = read_cell_info(paths["cell_info"])
            _, wfa = aligned()
            det = number_detections(raw)
            det = add_ring_features(det, smooth_wfa(wfa, cfg.call), cells, cfg.call)
            det, info = call_detections(det, cfg.call)
            det.to_csv(outs["call"][0], index=False)
            if not info["promotion_enabled"]:
                warnings.append(f"ring promotion disabled ({info['n_red']} reds < min_reds)")
            finish("call", t0, {"info": info})
            for later in ("match", "qc"):
                man["steps"].pop(later, None)
    call_info = man["steps"].get("call", {}).get("info", {})

    # ---- step 2: match to cells ------------------------------------------------------------------
    if "match" in steps:
        if up_to_date("match"):
            log.info("[s%d] match: up to date", section)
        else:
            t0 = time.time()
            det = pd.read_csv(outs["call"][0])
            cells = read_cell_info(paths["cell_info"])
            dapi, wfa = aligned()
            nuc, cel = open_labels(paths["xenium_zip"], cfg.match.label_level)
            contrast = check_frame(dapi, nuc, cfg.match.min_frame_contrast)
            L = LabelIndex.build(nuc, cel)
            matched = match_detections(det, cells, L, smooth_wfa(wfa, cfg.call), cfg.match)
            table, unassigned, minfo = build_cell_table(cells, det, matched, cfg.match.max_net_offset)
            if cfg.dapi.enabled:
                comp = dp.compare(nuc.astype(np.int64), dp.read_mask(mask, nuc.shape), cfg.dapi)
                table = dp.add_dapi_columns(table, dp.cell_dapi_iou(table, L.nuc_to_cell, comp["best_xenium"]), cfg.dapi)
                comp["blocks"].to_csv(outs["match"][3], index=False)
                minfo.update(comp["info"])
                minfo["n_cells_excluded_dapi"] = int((~table.keep_dapi_iou).sum())
            table.to_csv(outs["match"][0], index=False)
            det.merge(matched, on="det_id").to_csv(outs["match"][1], index=False)
            unassigned.to_csv(outs["match"][2], index=False)
            minfo["frame_contrast"] = round(contrast, 2)
            if minfo["n_unassigned"] > 0.1 * max(len(det), 1):
                warnings.append(f"{minfo['n_unassigned']} of {len(det)} detections unassigned")
            finish("match", t0, {"info": minfo})
            man["steps"].pop("qc", None)
    minfo = man["steps"].get("match", {}).get("info", {})
    if cfg.dapi.enabled and "n_dapi_only_blocks" in minfo:
        warnings.extend(dp.warnings_for(minfo, cfg.dapi))

    # ---- QC picture ------------------------------------------------------------------------------
    if "qc" in steps:
        if up_to_date("qc"):
            log.info("[s%d] qc: up to date", section)
        else:
            t0 = time.time()
            n, figures, qc_info = render_qc(cfg, section, paths, outs, mask)
            finish("qc", t0, {"n_tiles": n, "dapi_example_figures": figures, **qc_info})

    man["warnings"] = warnings
    mf.save(man_path, man)
    qc_done = man["steps"].get("qc", {})
    figs = qc_done.get("dapi_example_figures", [])
    minfo = {**minfo, **{k: qc_done[k] for k in REGION_COUNTS if k in qc_done}}
    return summarize(cfg, section, out, call_info, minfo, warnings, time.time() - t_start, figs)


def render_qc(cfg: Config, section: int, paths: dict, outs: dict, mask: Path) -> tuple[int, list[str], dict]:
    """Step 4 (quality check): read what steps 0-3 wrote (outs), write the QC figures listed in outs['qc'] and mark the cells that
    lie in suspect regions (`in_suspect_region`, `keep_cell`; added to cells.csv). Returns (tiles drawn, figures, counts)."""
    targets = outs["qc"]
    table = pd.read_csv(outs["match"][0], low_memory=False)
    det = pd.read_csv(outs["call"][0])
    u8 = tifffile.imread(outs["detect"][0])
    nuc, cel = open_labels(paths["xenium_zip"], cfg.match.label_level)
    n = render_match_gallery(u8, nuc, cel, table, det, cfg.qc,
                             f"{cfg.paths.subject} section {section}: PNN-to-cell matches", targets[0])
    figures: list[str] = []
    info: dict = {}
    if cfg.dapi.enabled:
        dapi_img, _ = read_aligned(paths["aligned_tif"], cfg.channels.dapi, cfg.channels.wfa)
        xen, dlab = nuc.astype(np.int64), dp.read_mask(mask, nuc.shape)
        comp = dp.compare(xen, dlab, cfg.dapi)
        ex = dp.pick_examples(comp["pairs"], comp["cent_xenium"], xen.shape, cfg.dapi)
        ex.to_csv(targets[2], index=False)   # the data behind the figure
        dp.render_examples(dapi_img, xen, dlab, ex, targets[1])
        dp.render_overview(dapi_img, comp["blocks"], cfg.dapi, f"{cfg.paths.subject} section {section}", targets[3])
        figures = [str(targets[1]), str(targets[3])]
        in_region = dp.cells_in_regions(table.row_aligned.values, table.col_aligned.values, comp["blocks"], cfg.dapi)
        table = dp.add_region_columns(table.drop(columns=["in_suspect_region", "keep_cell"], errors="ignore"), in_region)
        table.to_csv(outs["match"][0], index=False)
        info = {"n_cells_in_suspect_regions": int(table.in_suspect_region.sum()),
                "n_cells_excluded_total": int((~table.keep_cell).sum()),
                "n_pnn_cells_excluded_total": int((~table.keep_cell & table.pnn_status.isin(["pnn", "flagged"])).sum())}
        log.info("[s%d] %s", section, dp.figure_message([targets[1], targets[3]]))
    return n, figures, info


def summarize(cfg, section, out: Path, call_info: dict, minfo: dict, warnings: list, seconds: float, figures: list | None = None) -> dict:
    row = {"section": section, "seconds": round(seconds, 1)}
    cells_csv = out / "cells.csv"
    row.update({k: call_info.get(k) for k in ("n_detections", "n_red", "n_PNN_detector", "n_PNN_ring", "n_uncertain",
                                              "ratio_threshold", "cov_threshold")})
    if cells_csv.exists():
        t = pd.read_csv(cells_csv, low_memory=False)
        p = t[t.pnn_status == "pnn"]
        row.update(n_cells=len(t), n_pnn_cells=len(p), n_uncertain_cells=int((t.pnn_status == "uncertain").sum()), n_flagged_cells=int((t.pnn_status == "flagged").sum()),
                   n_ring_override=int((p.pnn_match_type == "ring_override").sum()),
                   n_unassigned=minfo.get("n_unassigned"), n_duplicate_on_cell=minfo.get("n_duplicate_on_cell"),
                   frame_contrast=minfo.get("frame_contrast"))
        if "subclass_name" in t.columns and len(p):
            row["pct_pnn_pvalb"] = round(100 * p.subclass_name.fillna("").str.contains("Pvalb").mean(), 1)
            if "class_name" in t.columns:
                row["n_pnn_nonneuronal"] = int((~p.class_name.fillna("").str.contains(NONNEURONAL)).sum())
    row.update({k: minfo.get(k) for k in ("n_xenium_nuclei", "n_dapi_nuclei", "n_dapi_only", "n_xenium_only", "pct_dapi_matched_min_iou",
                                          "pct_xenium_matched_min_iou", "n_dapi_only_blocks", "n_cells_excluded_dapi",
                                          "n_cells_in_suspect_regions", "n_cells_excluded_total", "n_pnn_cells_excluded_total") if k in minfo})
    if figures:
        row["dapi_example_figures"] = ";".join(figures)
    row["warnings"] = "; ".join(warnings)
    return row


def run_sections(cfg: Config, sections: list[int], steps=STEPS, force: bool = False) -> pd.DataFrame:
    """Run many sections. A failure in one section is recorded and the others still run."""
    det_info = detector_info(cfg.detector)
    rows = []
    for s in sections:
        try:
            rows.append(run_section(cfg, s, steps, force, det_info))
        except Exception as e:   # noqa: BLE001 - report and continue; the exit code reflects failures
            log.error("[s%d] FAILED: %s", s, e)
            log.debug(traceback.format_exc())
            rows.append({"section": s, "error": f"{type(e).__name__}: {e}"})
    df = pd.DataFrame(rows)
    out_root = Path(cfg.paths.out_dir).expanduser() / cfg.paths.subject
    out_root.mkdir(parents=True, exist_ok=True)
    summary = out_root / "summary.csv"
    if summary.exists():   # merge with earlier runs so partial reruns don't erase other sections
        old = pd.read_csv(summary)
        df = pd.concat([old[~old.section.isin(df.section)], df], ignore_index=True)
    df.sort_values("section").to_csv(summary, index=False)
    return df.sort_values("section")
