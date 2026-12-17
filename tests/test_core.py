from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from pnn_align.calls import add_ring_features, call_detections, ring_features, smooth_wfa
from pnn_align.config import CallConfig, ConfigError, MatchConfig, load_config, stable_hash
from pnn_align.data_io import FrameError, InputError, check_frame, to_uint8
from pnn_align.detect import number_detections
from pnn_align.match import LabelIndex, build_cell_table, match_detections, net_offset

from synth import make_section


# ---------- normalization ----------
def test_to_uint8_range_and_dtype():
    img = np.zeros((50, 50)); img[10:40, 10:40] = np.linspace(100, 5000, 900).reshape(30, 30)
    u = to_uint8(img, 1, 99.8)
    assert u.dtype == np.uint8 and u.max() == 255 and u[0, 0] == 0


def test_to_uint8_rejects_empty_and_flat():
    with pytest.raises(InputError):
        to_uint8(np.zeros((10, 10)), 1, 99.8)
    with pytest.raises(InputError):
        to_uint8(np.full((10, 10), 7.0), 1, 99.8)


# ---------- frame validation ----------
def test_frame_ok_and_transposed_fails():
    s = make_section()
    assert check_frame(s["dapi"], s["nuc"], 5.0) > 5
    with pytest.raises(FrameError):                      # wrong shape
        check_frame(s["dapi"], s["nuc"].T, 5.0)
    sq = np.zeros((100, 100)); sq[10:20, 10:20] = 5000; sq += 300
    nuc_wrong = np.zeros((100, 100), np.uint32); nuc_wrong[60:70, 60:70] = 1   # right shape, wrong place
    with pytest.raises(FrameError):
        check_frame(sq, nuc_wrong, 5.0)


# ---------- ring features (step 1b) ----------
def test_ring_features_ring_vs_flat():
    s = make_section(ring_on="B")
    w = smooth_wfa(s["wfa"], CallConfig())
    ratio_b, cov_b = ring_features(w, 40, 62, CallConfig())
    ratio_c, cov_c = ring_features(w, 90, 100, CallConfig())
    assert ratio_b > 1.3 and cov_b > 0.9
    assert ratio_c < 1.1 and cov_c == 0


def test_ring_features_at_image_edge_is_finite_or_nan_not_error():
    w = np.random.default_rng(0).normal(300, 10, (60, 60))
    r, c = ring_features(w, 2, 2, CallConfig())
    assert np.isnan(r) or np.isfinite(r)


def _dets(scores, ratios, covs):
    return pd.DataFrame({"det_id": range(1, len(scores) + 1), "X": 0.0, "Y": 0.0, "score": scores,
                         "ring_ratio": ratios, "ring_cov": covs})


def test_call_rule_promotes_only_strong_ring_yellows():
    reds = [0.9] * 30
    d = _dets(reds + [0.2, 0.2, 0.2], [1.5] * 30 + [1.6, 1.0, 1.6], [0.9] * 30 + [0.9, 0.9, 0.2])
    out, info = call_detections(d, CallConfig())
    assert list(out.call[-3:]) == ["PNN_ring", "uncertain", "uncertain"]   # needs BOTH ratio and coverage
    assert info["promotion_enabled"] and info["n_PNN_detector"] == 30


def test_call_rule_disables_promotion_with_few_reds():
    d = _dets([0.9] * 5 + [0.2], [1.5] * 5 + [9.0], [1.0] * 5 + [1.0])
    out, info = call_detections(d, CallConfig())
    assert not info["promotion_enabled"] and out.call.iloc[-1] == "uncertain"


def test_call_rule_nan_features_never_promote():
    d = _dets([0.9] * 30 + [0.2], [1.5] * 30 + [np.nan], [0.9] * 30 + [np.nan])
    out, _ = call_detections(d, CallConfig())
    assert out.call.iloc[-1] == "uncertain"


def test_number_detections_is_deterministic_and_ranked():
    df = pd.DataFrame({"X": [1, 2, 3], "Y": [3, 2, 1], "score": [0.5, 0.9, 0.5]})
    a, b = number_detections(df), number_detections(df.iloc[::-1])
    assert list(a.score) == [0.9, 0.5, 0.5] and a.equals(b)


# ---------- matching (step 2) ----------
def _match(detections, ring_on="B", cfg=None):
    s = make_section(ring_on=ring_on)
    L = LabelIndex.build(s["nuc"], s["cel"])
    det = pd.DataFrame(detections)
    det.insert(0, "det_id", range(1, len(det) + 1))
    m = match_detections(det, s["cells"], L, smooth_wfa(s["wfa"], CallConfig()), cfg or MatchConfig())
    return s, det, m


def test_nucleus_ids_are_mapped_to_cell_ids_not_confused():
    s = make_section()
    L = LabelIndex.build(s["nuc"], s["cel"])
    assert dict(L.nuc_to_cell) == {101: 1, 102: 2, 103: 3}


def test_point_inside_nucleus_matches_that_cell():
    _, _, m = _match([dict(X=40.0, Y=40.0, score=0.9, call="PNN_detector")], ring_on="A")
    assert m.cell_mask_id[0] == 1 and m.match_type[0] == "in_nucleus"


def test_ring_overrides_box_centre_when_box_is_on_wrong_neighbour():
    # box centre sits on nucleus A, but the WFA ring wraps nucleus B -> ring wins
    _, _, m = _match([dict(X=44.0, Y=40.0, score=0.9, call="PNN_detector")], ring_on="B")
    assert m.cell_mask_id[0] == 2 and m.match_type[0] == "ring_override" and m.nucleus_point[0] == 101


def test_uncertain_detection_never_uses_ring_override():
    _, _, m = _match([dict(X=44.0, Y=40.0, score=0.2, call="uncertain")], ring_on="B")
    assert m.cell_mask_id[0] == 1 and m.match_type[0] == "in_nucleus"


def test_ring_override_can_be_switched_off():
    _, _, m = _match([dict(X=44.0, Y=40.0, score=0.9, call="PNN_detector")], ring_on="B", cfg=MatchConfig(ring_override=False))
    assert m.cell_mask_id[0] == 1


def test_far_from_everything_is_unassigned():
    _, _, m = _match([dict(X=10.0, Y=110.0, score=0.9, call="uncertain")])
    assert m.cell_mask_id[0] == -1 and m.match_type[0] == ""


def test_near_nucleus_fallback():
    # (row 40, col 48): outside nucleus A (r=5 -> col<=45) and its cell mask? cell A radius 9 covers col<=49 -> in_cell
    _, _, m = _match([dict(X=48.0, Y=40.0, score=0.2, call="uncertain")])
    assert m.cell_mask_id[0] in (1, 2) and m.match_type[0] in ("in_cell", "near_nucleus")


def test_cell_table_one_detection_per_cell_best_call_wins_and_statuses():
    s, det, m = _match([dict(X=40.0, Y=40.0, score=0.95, call="PNN_detector", ring_ratio=1.5, ring_cov=1.0),
                        dict(X=41.0, Y=41.0, score=0.20, call="uncertain", ring_ratio=1.0, ring_cov=0.0),   # same cell A
                        dict(X=100.0, Y=90.0, score=0.30, call="uncertain", ring_ratio=1.0, ring_cov=0.0)],  # cell C
                       ring_on="A")
    table, unassigned, info = build_cell_table(s["cells"], det, m)
    st = dict(zip(table.mask_id, table.pnn_status))
    assert st == {1: "pnn", 2: "no_detection", 3: "uncertain"}
    assert info["n_duplicate_on_cell"] == 1 and len(unassigned) == 0
    assert {"wfa_disk", "pnn_mask"}.isdisjoint(table.columns)               # old ring-ratio call is gone
    assert {"row_aligned", "col_aligned", "x_xenium_px", "y_xenium_px"} <= set(table.columns)
    assert table.loc[table.mask_id == 1, "pnn_det_id"].iloc[0] == 1


def test_empty_detections_give_all_no_detection():
    s = make_section()
    det = pd.DataFrame({"det_id": [], "X": [], "Y": [], "score": [], "call": [], "ring_ratio": [], "ring_cov": []})
    L = LabelIndex.build(s["nuc"], s["cel"])
    m = match_detections(det, s["cells"], L, smooth_wfa(s["wfa"], CallConfig()), MatchConfig())
    table, _, _ = build_cell_table(s["cells"], det, m)
    assert (table.pnn_status == "no_detection").all()


# ---------- config ----------
def test_config_rejects_unknown_keys_and_bad_values(tmp_path):
    base = "paths: {subject: s, aligned_tif: 'a{section}', cell_info: 'c{section}', xenium_zip: 'x{section}', out_dir: o}\ndapi: {enabled: false}\n"
    (tmp_path / "ok.yaml").write_text(base)
    assert load_config(tmp_path / "ok.yaml").paths.subject == "s"
    (tmp_path / "typo.yaml").write_text(base + "call: {red_treshold: 0.5}\n")
    with pytest.raises(ConfigError):
        load_config(tmp_path / "typo.yaml")
    (tmp_path / "bad.yaml").write_text(base + "channels: {dapi: 1, wfa: 1}\n")
    with pytest.raises(ConfigError):
        load_config(tmp_path / "bad.yaml")
    (tmp_path / "nopath.yaml").write_text("paths: {subject: s}\n")
    with pytest.raises(ConfigError):
        load_config(tmp_path / "nopath.yaml")


def test_input_paths_default_to_data_folder(tmp_path):
    (tmp_path / "d.yaml").write_text("paths: {subject: abc, out_dir: o}\ndapi: {enabled: false}\n")
    paths = load_config(tmp_path / "d.yaml").section_paths(7)
    assert paths["aligned_tif"] == Path("data/abc/aligned_images/section_7_aligned.tif")
    assert paths["cell_info"] == Path("data/abc/CELL_INFO/section_7_cell_mapp_with_pnn.csv")
    assert paths["xenium_zip"] == Path("data/abc/xenium/section_7.zarr.zip")
    (tmp_path / "o.yaml").write_text("paths: {subject: abc, out_dir: o, aligned_tif: '/x/a{section}.tif'}\ndapi: {enabled: false}\n")
    assert load_config(tmp_path / "o.yaml").section_paths(7)["aligned_tif"] == Path("/x/a7.tif")


def test_subject_override(tmp_path):
    (tmp_path / "s.yaml").write_text("paths: {subject: abc, out_dir: o, cell_info: 'c/{subject}/{section}.csv'}\ndapi: {enabled: false}\n")
    cfg = load_config(tmp_path / "s.yaml", subject="xyz")
    paths = cfg.section_paths(2)
    assert cfg.paths.subject == "xyz"
    assert paths["aligned_tif"] == Path("data/xyz/aligned_images/section_2_aligned.tif")
    assert paths["cell_info"] == Path("c/xyz/2.csv")
    assert paths["out"] == Path("o/xyz/section_2")


def test_cells_in_suspect_regions_follow_the_squares_of_the_overview():
    from pnn_align import dapi as dp
    from pnn_align.config import DapiConfig
    cfg = DapiConfig()                                                # block_px 100: the drawn square is y0+25 .. y0+75
    blocks = pd.DataFrame({"y0": [0, 200, 400], "x0": [0, 200, 400],
                           "dapi_only_region": [True, False, False], "xenium_only_region": [False, True, False]})
    row = np.array([30.0, 74.0, 76.0, 230.0, 430.0, 30.0])
    col = np.array([30.0, 74.0, 30.0, 230.0, 430.0, 76.0])
    got = dp.cells_in_regions(row, col, blocks, cfg)
    assert list(got) == [True, True, False, True, False, False]       # block 3 is in neither list of regions; 76 is outside
    assert not dp.cells_in_regions(row, col, blocks.iloc[0:0], cfg).any()
    cells = pd.DataFrame({"mask_id": [1, 2, 3]})
    out = dp.add_region_columns(dp.add_dapi_columns(cells, pd.Series([0.9, 0.9, 0.1]), cfg), np.array([False, True, False]))
    assert list(out.keep_cell) == [True, False, False]                # good IoU outside the region is kept; a region always excludes


def test_discover_sections_finds_every_aligned_image(tmp_path):
    from pnn_align.config import discover_sections
    d = tmp_path / "data" / "abc" / "aligned_images"
    d.mkdir(parents=True)
    for n in (3, 10, 2):
        (d / f"section_{n}_aligned.tif").write_bytes(b"")
    (d / "section_x_aligned.tif").write_bytes(b"")
    (d / "notes.txt").write_text("")
    (tmp_path / "c.yaml").write_text(f"paths: {{subject: abc, out_dir: o, aligned_tif: '{d}/section_{{section}}_aligned.tif'}}\ndapi: {{enabled: false}}\n")
    assert discover_sections(load_config(tmp_path / "c.yaml")) == [2, 3, 10]
    (tmp_path / "e.yaml").write_text("paths: {subject: nobody, out_dir: o, aligned_tif: '/nonexistent/s_{section}.tif'}\ndapi: {enabled: false}\n")
    with pytest.raises(ConfigError):
        discover_sections(load_config(tmp_path / "e.yaml"))


def test_stable_hash_changes_with_params():
    assert stable_hash(CallConfig()) == stable_hash(CallConfig())
    assert stable_hash(CallConfig()) != stable_hash(CallConfig(red_threshold=0.6))


# ---------- ring tie-break: nearest to the box centre among rings within ring_pick_fraction of the best ----------
def _two_rings(ring_a_extra, ring_b_extra, cfg=None):
    s = make_section(ring_on="A")
    s["wfa"] = 300.0 + np.random.default_rng(0).normal(0, 10, s["wfa"].shape)
    yy, xx = np.mgrid[:s["wfa"].shape[0], :s["wfa"].shape[1]]
    for k, extra in (("A", ring_a_extra), ("B", ring_b_extra)):
        cy, cx = s["centres"][k]
        r = np.hypot(yy - cy, xx - cx)
        s["wfa"][(r >= 7) & (r <= 10)] += extra
    L = LabelIndex.build(s["nuc"], s["cel"])
    det = pd.DataFrame([dict(det_id=1, X=44.0, Y=40.0, score=0.9, call="PNN_detector")])   # box centre 4 px from A, 18 px from B
    return match_detections(det, s["cells"], L, smooth_wfa(s["wfa"], CallConfig()), cfg or MatchConfig())


def test_tied_rings_nearest_to_box_centre_wins():
    m = _two_rings(600.0, 640.0)              # B's ring is marginally stronger, but A is much closer to the box centre
    assert m.n_ring_tied[0] == 2 and m.cell_mask_id[0] == 1
    m1 = _two_rings(600.0, 640.0, MatchConfig(ring_pick_fraction=1.0))   # 1.0 = plain best ring score
    assert m1.cell_mask_id[0] == 2


def test_clearly_stronger_ring_beats_a_nearer_weak_ring():
    m = _two_rings(80.0, 900.0)               # A's ring is faint: not tied, B wins even though it is farther
    assert m.n_ring_tied[0] == 1 and m.cell_mask_id[0] == 2


# ---------- net offset and the 'flagged' status ----------
def test_net_offset_small_when_net_wraps_the_nucleus_large_when_it_belongs_to_another():
    s = make_section(ring_on="B")
    L = LabelIndex.build(s["nuc"], s["cel"]); w = smooth_wfa(s["wfa"], CallConfig())
    _, norm_b = net_offset(L, w, 102, MatchConfig())      # nucleus B: the ring is around it
    _, norm_a = net_offset(L, w, 101, MatchConfig())      # nucleus A: the ring sits 22 px to the side, around B
    assert norm_b < 0.15 and norm_a > 0.5


def test_net_offset_is_nan_without_signal():
    s = make_section(ring_on="B")
    L = LabelIndex.build(s["nuc"], s["cel"])
    off, norm = net_offset(L, np.full_like(s["wfa"], 300.0), 103, MatchConfig())
    assert np.isnan(off) and np.isnan(norm)


def _table_with_offsets(max_offset):
    s = make_section(ring_on="B")
    det = pd.DataFrame([dict(det_id=1, X=62.0, Y=40.0, score=0.9, ring_ratio=1.5, ring_cov=1.0, call="PNN_detector"),     # on B, ring around B
                        dict(det_id=2, X=40.0, Y=40.0, score=0.9, ring_ratio=1.5, ring_cov=1.0, call="PNN_detector")])    # on A, ring is around B, not A
    L = LabelIndex.build(s["nuc"], s["cel"])
    m = match_detections(det, s["cells"], L, smooth_wfa(s["wfa"], CallConfig()), MatchConfig(ring_override=False, max_net_offset=max_offset))
    table, _, info = build_cell_table(s["cells"], det, m, max_offset)
    return table.set_index("mask_id"), info


def test_off_centre_net_is_flagged_and_keeps_its_earlier_status():
    t, info = _table_with_offsets(0.5)
    assert t.loc[2, "pnn_status"] == "pnn" and t.loc[2, "pnn_flag"] == ""
    assert t.loc[1, "pnn_status"] == "flagged" and t.loc[1, "pnn_flag"] == "net_off_centre"
    assert t.loc[1, "pnn_status_before_flag"] == "pnn" and t.loc[1, "pnn_offset_norm"] > 0.5
    assert info["n_flagged"] == 1


def test_flagging_can_be_switched_off():
    t, info = _table_with_offsets(0)
    assert t.loc[1, "pnn_status"] == "pnn" and info["n_flagged"] == 0


def test_uncertain_cells_are_never_flagged():
    s = make_section(ring_on="B")
    det = pd.DataFrame([dict(det_id=1, X=40.0, Y=40.0, score=0.2, ring_ratio=1.0, ring_cov=0.0, call="uncertain")])
    L = LabelIndex.build(s["nuc"], s["cel"])
    m = match_detections(det, s["cells"], L, smooth_wfa(s["wfa"], CallConfig()), MatchConfig())
    table, _, _ = build_cell_table(s["cells"], det, m, 0.5)
    assert table.set_index("mask_id").loc[1, "pnn_status"] == "uncertain"


def test_manifest_never_contains_the_home_directory(tmp_path):
    from pathlib import Path
    from pnn_align import manifest
    manifest.save(tmp_path / "m.json", {"aligned_tif": str(Path.home() / "data" / "a.tif")})
    text = (tmp_path / "m.json").read_text()
    assert str(Path.home()) not in text and "~/data/a.tif" in text


# ---------- DAPI nucleus agreement (pure functions) ----------
def _lab(shape, boxes):
    a = np.zeros(shape, np.int64)
    for i, (y0, y1, x0, x1) in enumerate(boxes, start=1):
        a[y0:y1, x0:x1] = i
    return a


def test_iou_of_known_overlaps():
    from pnn_align import dapi as dp
    xen = _lab((30, 30), [(0, 10, 0, 10), (20, 30, 20, 30)])
    dap = _lab((30, 30), [(0, 10, 5, 15), (0, 5, 0, 5)])           # first DAPI nucleus shares 50 px with Xenium 1 (IoU 50/150)
    p = dp.overlap_pairs(xen, dap)
    assert set(zip(p.xenium_id, p.dapi_id)) == {(1, 1), (1, 2)}
    assert np.isclose(p[(p.xenium_id == 1) & (p.dapi_id == 1)].iou.iloc[0], 50 / 150)
    assert np.isclose(p[(p.xenium_id == 1) & (p.dapi_id == 2)].iou.iloc[0], 25 / 100)
    b = dp.best_iou(np.array([1, 2]), p, "xenium_id")
    assert np.isclose(b[1], 1 / 3) and b[2] == 0.0                  # Xenium 2 overlaps nothing


def test_cell_iou_takes_best_nucleus_and_zero_without_nucleus():
    from pnn_align import dapi as dp
    from pnn_align.config import DapiConfig
    cells = pd.DataFrame({"mask_id": [1, 2, 3]})
    n2c = pd.Series({10: 1, 11: 1, 12: 2})                          # cell 1 has two nuclei, cell 3 none
    iou = dp.cell_dapi_iou(cells, n2c, pd.Series({10: 0.2, 11: 0.7, 12: 0.1}))
    assert list(iou) == [0.7, 0.1, 0.0]
    out = dp.add_dapi_columns(cells, iou, DapiConfig(min_iou=0.3))
    assert list(out.keep_dapi_iou) == [True, False, False]


def test_compare_counts_only_nuclei_and_regions():
    from pnn_align import dapi as dp
    from pnn_align.config import DapiConfig
    cfg = DapiConfig(block_px=40, block_step_px=20, region_min_nuclei=3, region_min_only=2, region_only_fraction=0.5)
    xen = np.zeros((80, 80), np.int64); dap = np.zeros((80, 80), np.int64)
    for i, (y, x) in enumerate([(5, 5), (5, 25), (25, 5), (25, 25)], start=1):
        xen[y:y + 8, x:x + 8] = i; dap[y:y + 8, x:x + 8] = i         # four nuclei seen by both methods
    for j, (y, x) in enumerate([(50, 50), (50, 62), (62, 50), (62, 62)], start=5):
        dap[y:y + 8, x:x + 8] = j                                     # a cluster only the DAPI has
    r = dp.compare(xen, dap, cfg)
    i = r["info"]
    assert (i["n_xenium_nuclei"], i["n_dapi_nuclei"], i["n_dapi_only"], i["n_xenium_only"]) == (4, 8, 4, 0)
    assert i["pct_dapi_matched_min_iou"] == 100.0 and i["n_dapi_only_blocks"] >= 1 and i["n_xenium_only_blocks"] == 0
    b = r["blocks"]
    assert b[b.dapi_only_region].eval("y0 >= 20 and x0 >= 20").all()
    assert dp.warnings_for({"n_dapi_only_blocks": 25}, DapiConfig(warn_dapi_only_blocks=20))
    assert not dp.warnings_for({"n_dapi_only_blocks": 3}, DapiConfig(warn_dapi_only_blocks=20))


def test_dapi_config_validation():
    import pytest
    from pnn_align.config import ConfigError, load_config
    base = "paths: {subject: s, aligned_tif: '/a_{section}', cell_info: '/c_{section}', xenium_zip: '/x_{section}', out_dir: /o}\n"
    import tempfile, pathlib
    def cfg(extra):
        f = pathlib.Path(tempfile.mkdtemp()) / "c.yaml"; f.write_text(base + extra); return f
    with pytest.raises(ConfigError, match="dapi.python"):
        load_config(cfg(""))                                          # DAPI step on by default needs an environment or masks
    load_config(cfg("dapi: {enabled: false}\n"))
    with pytest.raises(ConfigError, match="only_iou"):
        load_config(cfg("dapi: {python: /p, only_iou: 0.5, min_iou: 0.3}\n"))
    with pytest.raises(ConfigError, match="multiple"):
        load_config(cfg("dapi: {python: /p, block_px: 100, block_step_px: 30}\n"))
    with pytest.raises(ConfigError, match="unknown key"):
        load_config(cfg("dapi: {python: /p, min_iuo: 0.3}\n"))
