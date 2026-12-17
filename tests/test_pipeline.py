import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile
import zarr

from pnn_align.cli import main, parse_sections
from pnn_align.config import load_config
from pnn_align.pipeline import run_sections

from synth import make_section

HERE = Path(__file__).parent


def write_section(root: Path, n: int, s: dict, detections: pd.DataFrame):
    root.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(root / f"aligned_{n}.tif", np.stack([s["dapi"], s["wfa"]]).astype(np.float32))
    s["cells"].to_csv(root / f"cells_{n}.csv", index=False)
    g = zarr.open_group(str(root / f"xen_{n}.zarr"), mode="w")
    for name, arr in [("nucleus_labels", s["nuc"]), ("cell_labels", s["cel"])]:
        a = g.require_group("labels").require_group(name).create_array("2", shape=arr.T.shape, dtype=arr.dtype)
        a[:] = arr.T          # stored [y, x]; pnn_align transposes into the aligned frame
    detections.to_csv(root / f"det_{n}.csv", index=False)


def make_config(tmp: Path, detector_dir: Path, dapi: bool = True, extra_dapi: str = "") -> Path:
    dapi_block = (f"dapi:\n  python: {sys.executable}\n  worker: {HERE}/fake_cellpose/worker.py\n{extra_dapi}" if dapi
                  else "dapi: {enabled: false}\n")
    (tmp / "cfg.yaml").write_text(f"""
paths:
  subject: synth
  aligned_tif: {tmp}/aligned_{{section}}.tif
  cell_info: {tmp}/cells_{{section}}.csv
  xenium_zip: {tmp}/xen_{{section}}.zarr
  out_dir: {tmp}/out
detector:
  repo: {detector_dir}
  python: {sys.executable}
  run_dir: pretrained/run
qc: {{tile_half_px: 20, scale: 2, cols: 4}}
{dapi_block}""")
    return tmp / "cfg.yaml"


@pytest.fixture
def synth_run(tmp_path, monkeypatch):
    s = make_section(ring_on="B")
    det = pd.DataFrame({"X": [44.0, 100.0], "Y": [40.0, 90.0], "class": 0, "score": [0.9, 0.2], "imgName": "x", "thr": 0.0})
    write_section(tmp_path, 1, s, det)
    monkeypatch.setenv("FAKE_DETECTIONS", str(tmp_path / "det_1.csv"))
    cfg = make_config(tmp_path, HERE / "fake_detector")
    return tmp_path, cfg


def test_parse_sections():
    assert parse_sections("1,3,5-7") == [1, 3, 5, 6, 7]


def test_end_to_end_synthetic(synth_run):
    tmp, cfgp = synth_run
    cfg = load_config(cfgp)
    df = run_sections(cfg, [1])
    assert "error" not in df.columns
    out = tmp / "out/synth/section_1"
    cells = pd.read_csv(out / "cells.csv")
    st = dict(zip(cells.mask_id, cells.pnn_status))
    assert st == {1: "no_detection", 2: "pnn", 3: "uncertain"}          # box on A, ring on B -> B; yellow on C
    assert cells.set_index("mask_id").loc[2, "pnn_match_type"] == "ring_override"
    for f in ("PNNfcnn_input_wfa_u8.tif", "PNNfcnn_raw.csv", "PNNfcnn_called.csv", "PNNfcnn_matched.csv", "cells.csv",
              "PNNfcnn_unassigned.csv", "PNNfcnn_qc_matches.png", "manifest.json", "dapi_nuclei.tif", "dapi_segmentation.json",
              "dapi_blocks.csv", "qc_dapi_examples.png", "qc_dapi_examples.csv", "qc_dapi_overview.png"):
        assert (out / f).exists(), f
    assert (tmp / "out/synth/summary.csv").exists()
    assert tifffile.imread(out / "PNNfcnn_input_wfa_u8.tif").dtype == np.uint8


def test_second_run_skips_and_param_change_reruns_only_downstream(synth_run):
    tmp, cfgp = synth_run
    cfg = load_config(cfgp)
    run_sections(cfg, [1])
    out = tmp / "out/synth/section_1"
    m1 = {f: (out / f).stat().st_mtime_ns for f in ("PNNfcnn_raw.csv", "PNNfcnn_called.csv", "cells.csv")}
    run_sections(cfg, [1])                                                # nothing changed -> nothing re-runs
    assert m1 == {f: (out / f).stat().st_mtime_ns for f in m1}
    cfg2 = load_config(cfgp.parent / "cfg.yaml")
    from dataclasses import replace
    cfg2 = replace(cfg2, match=replace(cfg2.match, ring_override=False))   # match-only change
    run_sections(cfg2, [1])
    m2 = {f: (out / f).stat().st_mtime_ns for f in m1}
    assert m2["PNNfcnn_raw.csv"] == m1["PNNfcnn_raw.csv"] and m2["PNNfcnn_called.csv"] == m1["PNNfcnn_called.csv"]
    assert m2["cells.csv"] != m1["cells.csv"]
    cells = pd.read_csv(out / "cells.csv")
    assert dict(zip(cells.mask_id, cells.pnn_match_type))[1] == "in_nucleus"   # without the override the box centre (A) wins
    run_sections(cfg2, [1], force=True)
    assert (out / "PNNfcnn_raw.csv").stat().st_mtime_ns != m1["PNNfcnn_raw.csv"]


def test_failure_in_one_section_does_not_stop_others_and_sets_exit_code(synth_run):
    tmp, cfgp = synth_run
    rc = main(["--config", str(cfgp), "--sections", "1,2"])               # section 2 has no inputs
    assert rc == 1
    summ = pd.read_csv(tmp / "out/synth/summary.csv").set_index("section")
    assert pd.isna(summ.loc[1].get("error")) and "not found" in str(summ.loc[2, "error"])
    assert (tmp / "out/synth/section_1/cells.csv").exists()


def test_detector_failure_is_reported_not_silent(synth_run, monkeypatch):
    tmp, cfgp = synth_run
    monkeypatch.setenv("FAKE_DETECTOR_FAIL", "1")
    df = run_sections(load_config(cfgp), [1])
    assert "detector failed" in df.error.iloc[0]
    assert not (tmp / "out/synth/section_1/cells.csv").exists()


def test_misaligned_labels_are_rejected(tmp_path, monkeypatch):
    s = make_section()
    s["nuc"] = np.roll(s["nuc"], 40, axis=1)     # labels no longer sit on DAPI
    det = pd.DataFrame({"X": [40.0], "Y": [40.0], "class": 0, "score": [0.9], "imgName": "x", "thr": 0.0})
    write_section(tmp_path, 1, s, det)
    monkeypatch.setenv("FAKE_DETECTIONS", str(tmp_path / "det_1.csv"))
    df = run_sections(load_config(make_config(tmp_path, HERE / "fake_detector")), [1])
    assert "DAPI contrast" in df.error.iloc[0]


# ---------- regression: must reproduce the sections 1 and 12 results that were reviewed and approved ----------
@pytest.mark.data
@pytest.mark.parametrize("section", [1, 12])
def test_reproduces_approved_pilot_results(section, tmp_path, monkeypatch):
    env = os.environ.get("PNN_ALIGN_TEST_CONFIG")
    if not env or not Path(env).exists():
        pytest.skip("no real-data config (set PNN_ALIGN_TEST_CONFIG to a config pointing at the development data)")
    cfgp = Path(env)
    cfg = load_config(cfgp)
    paths = cfg.section_paths(section)
    if not (paths["aligned_tif"].exists() and paths["xenium_zip"].exists() and paths["cell_info"].exists()):
        pytest.skip("development data not on this machine")
    from dataclasses import replace
    cfg = replace(cfg, paths=replace(cfg.paths, out_dir=str(tmp_path)),
                  detector=replace(cfg.detector, repo=str(HERE / "fake_detector"), python=sys.executable, run_dir="pretrained/run"))
    monkeypatch.setenv("FAKE_DETECTIONS", str(HERE / f"data/PNNfcnn_raw_s{section}.csv"))
    cfg = replace(cfg, dapi=replace(cfg.dapi, enabled=False))      # the approved pilot results predate the DAPI step
    df = run_sections(cfg, [section], steps=("detect", "call", "match"))
    assert "error" not in df.columns, df
    got = pd.read_csv(tmp_path / cfg.paths.subject / f"section_{section}" / "cells.csv")
    exp = pd.read_csv(HERE / f"data/expected_cells_s{section}.csv")
    m = exp.merge(got[["mask_id", "pnn_status", "pnn_match_type"]], on="mask_id", suffixes=("_exp", "_got"))
    assert len(m) == len(exp) == len(got)
    diff = m[(m.pnn_status_exp != m.pnn_status_got) | (m.pnn_match_type_exp.fillna("") != m.pnn_match_type_got.fillna(""))]
    assert diff.empty, f"{len(diff)} cells differ from the approved pilot output:\n{diff.head(10)}"


def test_summary_works_when_the_cell_table_has_no_class_name(tmp_path):
    from pnn_align.pipeline import summarize
    pd.DataFrame({"pnn_status": ["pnn", "no_detection"], "pnn_match_type": ["in_nucleus", ""],
                  "subclass_name": ["Pvalb", "Lamp5"]}).to_csv(tmp_path / "cells.csv", index=False)
    row = summarize(None, 1, tmp_path, {}, {"n_unassigned": 0}, [], 0.0)
    assert row["n_pnn_cells"] == 1 and row["pct_pnn_pvalb"] == 100.0 and "n_pnn_nonneuronal" not in row


# ---------- DAPI nucleus step ----------
def _run(tmp_path, monkeypatch, s, **kw):
    det = pd.DataFrame({"X": [44.0], "Y": [40.0], "class": 0, "score": [0.9], "imgName": "x", "thr": 0.0})
    write_section(tmp_path, 1, s, det)
    monkeypatch.setenv("FAKE_DETECTIONS", str(tmp_path / "det_1.csv"))
    cfgp = make_config(tmp_path, HERE / "fake_detector", **kw)
    return cfgp, run_sections(load_config(cfgp), [1])


def test_dapi_columns_and_section_qc(synth_run):
    tmp, cfgp = synth_run
    df = run_sections(load_config(cfgp), [1])
    assert "error" not in df.columns
    cells = pd.read_csv(tmp / "out/synth/section_1/cells.csv")
    assert (cells.dapi_iou == 1.0).all() and cells.keep_dapi_iou.all()          # the fake DAPI nuclei are the Xenium nuclei
    assert "in_suspect_region" in cells and "keep_cell" in cells and cells.keep_cell.all()   # the quality-check step adds them
    assert df.iloc[0].n_cells_excluded_total == 0 and df.iloc[0].n_cells_in_suspect_regions == 0
    row = df.iloc[0]
    assert row.n_xenium_nuclei == 3 and row.n_dapi_nuclei == 3 and row.n_dapi_only == 0 and row.n_cells_excluded_dapi == 0
    assert "MANUAL INSPECTION" in __import__("pnn_align.dapi", fromlist=["x"]).figure_message([Path("a.png")])
    assert "qc_dapi_examples.png" in row.dapi_example_figures


def test_cell_without_dapi_nucleus_is_excluded_and_dapi_only_nucleus_counted(tmp_path, monkeypatch):
    s = make_section()
    yy, xx = np.mgrid[:s["dapi"].shape[0], :s["dapi"].shape[1]]
    s["dapi"][np.hypot(yy - 90, xx - 100) <= 6] = 300.0                          # nucleus C is not visible in the histology DAPI
    s["dapi"][np.hypot(yy - 100, xx - 20) <= 5] = 4000.0                         # a DAPI nucleus that Xenium does not have
    cfgp, df = _run(tmp_path, monkeypatch, s)
    assert "error" not in df.columns, df
    cells = pd.read_csv(tmp_path / "out/synth/section_1/cells.csv").set_index("mask_id")
    assert cells.loc[3, "dapi_iou"] == 0 and not cells.loc[3, "keep_dapi_iou"]
    assert cells.loc[[1, 2], "keep_dapi_iou"].all()
    r = df.iloc[0]
    assert r.n_dapi_nuclei == 3 and r.n_dapi_only == 1 and r.n_xenium_only == 1 and r.n_cells_excluded_dapi == 1


def test_dapi_step_is_cached_and_a_min_iou_change_reruns_only_match(synth_run):
    tmp, cfgp = synth_run
    cfg = load_config(cfgp)
    run_sections(cfg, [1])
    out = tmp / "out/synth/section_1"
    f = ("dapi_nuclei.tif", "PNNfcnn_raw.csv", "cells.csv")
    m1 = {x: (out / x).stat().st_mtime_ns for x in f}
    run_sections(cfg, [1])
    assert m1 == {x: (out / x).stat().st_mtime_ns for x in f}
    run_sections(replace(cfg, dapi=replace(cfg.dapi, min_iou=0.9)), [1])
    m2 = {x: (out / x).stat().st_mtime_ns for x in f}
    assert m2["dapi_nuclei.tif"] == m1["dapi_nuclei.tif"] and m2["PNNfcnn_raw.csv"] == m1["PNNfcnn_raw.csv"]
    assert m2["cells.csv"] != m1["cells.csv"]


def test_dapi_disabled_leaves_no_dapi_columns(tmp_path, monkeypatch):
    cfgp, df = _run(tmp_path, monkeypatch, make_section(), dapi=False)
    assert "error" not in df.columns
    cells = pd.read_csv(tmp_path / "out/synth/section_1/cells.csv")
    assert "dapi_iou" not in cells.columns and not (tmp_path / "out/synth/section_1/dapi_nuclei.tif").exists()


def test_cellpose_failure_is_reported_not_silent(synth_run, monkeypatch):
    tmp, cfgp = synth_run
    monkeypatch.setenv("FAKE_CELLPOSE_FAIL", "1")
    df = run_sections(load_config(cfgp), [1])
    assert "Cellpose failed" in df.error.iloc[0]


def test_precomputed_mask_is_used_and_checked(tmp_path, monkeypatch):
    s = make_section()
    lab = np.zeros(s["nuc"].shape, np.uint32); lab[s["nuc"] > 0] = 1
    tifffile.imwrite(tmp_path / "mask_1.tif", lab)
    cfgp, df = _run(tmp_path, monkeypatch, s, extra_dapi=f"  mask_path: {tmp_path}/mask_{{section}}.tif\n")
    assert "error" not in df.columns, df
    assert not (tmp_path / "out/synth/section_1/dapi_nuclei.tif").exists()      # Cellpose was not run
    tifffile.imwrite(tmp_path / "mask_1.tif", lab[:50])                           # wrong frame -> clear error
    df = run_sections(load_config(cfgp), [1], force=True)
    assert "differs from the Xenium label frame" in df.error.iloc[0]
