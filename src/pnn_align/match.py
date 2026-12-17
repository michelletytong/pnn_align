"""Step 2: match PNN detections to Xenium cells through the nucleus / cell masks.

For a PNN-called detection (PNN_detector / PNN_ring):
  1. box-centre match: inside a nucleus -> inside a cell mask -> nearest nucleus within max_nucleus_dist_px
  2. ring match: score every nucleus with centroid within candidate_radius_px of the box centre by its WFA shell ring
     (score = ring ratio * (0.5 + sector coverage)). Rings scoring >= ring_pick_fraction (0.8) of the best are tied and
     the tied nucleus nearest the box centre is chosen; a clearly stronger ring still wins outright.
     When the ring match and the box-centre match disagree, the ring match wins ('ring_override').
Uncertain detections use only the box-centre match. A cell takes at most one detection (PNN call first, then score).
  3. net-offset check: a PNN cell whose WFA net is centred more than max_net_offset (normalised) away from its nucleus is
     given pnn_status 'flagged' (the earlier status is kept in pnn_status_before_flag); see net_offset().
Nucleus ids are NOT cell ids; each nucleus is linked to the cell mask that holds most of its pixels.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

from .config import MatchConfig

log = logging.getLogger(__name__)

PNN_CALLS = ("PNN_detector", "PNN_ring")


@dataclass
class LabelIndex:
    nuc: np.ndarray                 # [row, col] nucleus labels
    cel: np.ndarray                 # [row, col] cell labels
    nuc_to_cell: pd.Series          # nucleus id -> cell label
    centroids: pd.DataFrame         # index nucleus id; cy, cx, area
    dist_to_nucleus: np.ndarray
    near_row: np.ndarray
    near_col: np.ndarray

    @classmethod
    def build(cls, nuc: np.ndarray, cel: np.ndarray) -> "LabelIndex":
        if nuc.shape != cel.shape:
            raise ValueError(f"nucleus {nuc.shape} and cell {cel.shape} label images differ in shape")
        m = nuc > 0
        pairs = pd.DataFrame({"nuc": nuc[m], "cell": cel[m]})
        pairs = pairs[pairs.cell > 0]
        n2c = (pairs.groupby(["nuc", "cell"]).size().reset_index(name="n")
               .sort_values(["n", "cell"], ascending=[False, True]).drop_duplicates("nuc").set_index("nuc").cell)
        rr, cc = np.nonzero(m)
        lab = nuc[rr, cc]
        cnt = np.bincount(lab)
        ids = np.nonzero(cnt)[0]
        cy = np.bincount(lab, weights=rr)[ids] / cnt[ids]
        cx = np.bincount(lab, weights=cc)[ids] / cnt[ids]
        cent = pd.DataFrame({"cy": cy, "cx": cx, "area": cnt[ids]}, index=ids)
        dist, (iy, ix) = distance_transform_edt(~m, return_indices=True)
        return cls(nuc, cel, n2c, cent, dist, iy, ix)


def _ring_score(L: LabelIndex, wfa: np.ndarray, nid: int, cy: float, cx: float, cfg: MatchConfig):
    """(score, ratio, coverage) of the WFA shell around nucleus `nid`, or None if it can't be measured."""
    H, W = L.nuc.shape
    R = int(cfg.bg_out) + 4
    r0, r1 = max(int(cy) - R, 0), min(int(cy) + R + 1, H)
    c0, c1 = max(int(cx) - R, 0), min(int(cx) + R + 1, W)
    lab = L.nuc[r0:r1, c0:c1]
    P = wfa[r0:r1, c0:c1]
    own = lab == nid
    if own.sum() < cfg.min_own_nucleus_px:
        return None
    d = distance_transform_edt(~own)
    other = (lab > 0) & ~own
    ring = (d >= cfg.shell_in) & (d <= cfg.shell_out) & ~other
    bg = (d >= cfg.bg_in) & (d <= cfg.bg_out) & (lab == 0)
    if ring.sum() < cfg.min_ring_px or bg.sum() < cfg.min_ring_px:
        return None
    bgm = np.median(P[bg])
    ratio = np.median(P[ring]) / (bgm + 1e-6)
    yy, xx = np.mgrid[r0:r1, c0:c1]
    sec = ((np.arctan2(yy - cy, xx - cx) + np.pi) / (2 * np.pi) * cfg.n_sectors).astype(int) % cfg.n_sectors
    hits = [np.median(P[ring & (sec == k)]) > cfg.sector_factor * bgm
            for k in range(cfg.n_sectors) if (ring & (sec == k)).sum() > 3]
    cov = float(np.mean(hits)) if hits else 0.0
    return ratio * (0.5 + cov), float(ratio), cov


def net_offset(L: LabelIndex, wfa: np.ndarray, nid: int, cfg: MatchConfig):
    """(offset_px, offset_norm): distance from the matched nucleus centre to the centre of mass of the bright WFA
    around it, in px and divided by the size of the bright region (nucleus radius + radius of the bright area).
    A net that belongs to the nucleus wraps it (small offset); a net of another cell lies to one side (large)."""
    H, W = L.nuc.shape
    R = int(cfg.net_offset_bg_out) + 10
    cy0, cx0 = L.centroids.loc[nid, "cy"], L.centroids.loc[nid, "cx"]
    r0, r1 = max(int(cy0) - R, 0), min(int(cy0) + R + 1, H)
    c0, c1 = max(int(cx0) - R, 0), min(int(cx0) + R + 1, W)
    lab, P = L.nuc[r0:r1, c0:c1], wfa[r0:r1, c0:c1]
    own = lab == nid
    if own.sum() < cfg.min_own_nucleus_px:
        return np.nan, np.nan
    d = distance_transform_edt(~own)
    other = (lab > 0) & ~own
    bgm = (d >= cfg.net_offset_bg_in) & (d <= cfg.net_offset_bg_out) & ~other
    if bgm.sum() < 50:
        return np.nan, np.nan
    bg = np.median(P[bgm])
    yy, xx = np.mgrid[r0:r1, c0:c1]
    reg = (d >= 1) & (d <= cfg.net_offset_window_px) & ~other
    sig = np.where(reg, np.clip(P - cfg.net_offset_factor * bg, 0, None), 0.0)
    if sig.sum() <= 0:
        return np.nan, np.nan
    off = float(np.hypot((sig * yy).sum() / sig.sum() - yy[own].mean(), (sig * xx).sum() / sig.sum() - xx[own].mean()))
    extent = np.sqrt(own.sum() / np.pi) + np.sqrt((sig > 0).sum() / np.pi)
    return off, off / extent


def match_detections(det: pd.DataFrame, cells: pd.DataFrame, L: LabelIndex, wfa_smooth: np.ndarray,
                     cfg: MatchConfig) -> pd.DataFrame:
    """One row per detection with the chosen cell (mask_id, -1 if none) and how it was chosen."""
    H, W = L.nuc.shape
    mask_ids = set(cells.mask_id.values)
    cent = L.centroids
    out = []
    for _, d in det.iterrows():
        r = min(max(int(round(d.Y)), 0), H - 1)
        c = min(max(int(round(d.X)), 0), W - 1)
        nid_point = int(L.nuc[r, c])
        cid, mtype, nid = 0, "", nid_point
        if nid_point > 0 and nid_point in L.nuc_to_cell.index:
            cid, mtype = int(L.nuc_to_cell[nid_point]), "in_nucleus"
        elif L.cel[r, c] > 0:
            cid, mtype, nid = int(L.cel[r, c]), "in_cell", 0
        elif L.dist_to_nucleus[r, c] <= cfg.max_nucleus_dist_px:
            nid = int(L.nuc[L.near_row[r, c], L.near_col[r, c]])
            if nid in L.nuc_to_cell.index:
                cid, mtype = int(L.nuc_to_cell[nid]), "near_nucleus"
        # ambiguity: distinct nuclei within a small radius of the box centre
        a = cfg.ambiguity_radius_px
        r0, r1, c0, c1 = max(r - a, 0), min(r + a + 1, H), max(c - a, 0), min(c + a + 1, W)
        win = L.nuc[r0:r1, c0:c1]
        yy, xx = np.mgrid[r0:r1, c0:c1]
        n_near = len(np.unique(win[(np.hypot(yy - r, xx - c) <= a) & (win > 0)]))

        rec = dict(det_id=d.det_id, nucleus_point=nid_point, n_nuclei_near=n_near,
                   dist_to_nucleus_px=float(L.dist_to_nucleus[r, c]), nucleus_ring=0, ring_ratio_nuc=np.nan,
                   ring_cov_nuc=np.nan, n_candidates=0, n_ring_tied=0, ring_changed=False,
                   net_offset_px=np.nan, net_offset_norm=np.nan)
        if cfg.ring_override and d.call in PNN_CALLS:
            cand = cent[np.hypot(cent.cy - d.Y, cent.cx - d.X) <= cfg.candidate_radius_px]
            scored_l = []
            for k, row in cand.iterrows():
                res = _ring_score(L, wfa_smooth, int(k), row.cy, row.cx, cfg)
                if res is not None:
                    scored_l.append((int(k), res, float(np.hypot(row.cy - d.Y, row.cx - d.X))))
            scored, best, n_tied = len(scored_l), None, 0
            if scored_l:
                top = max(t[1][0] for t in scored_l)
                # rings within `ring_pick_fraction` of the best ring are treated as tied; the tied nucleus
                # nearest the box centre wins (ties on distance: higher ring score, then lower nucleus id)
                tied = [t for t in scored_l if t[1][0] >= cfg.ring_pick_fraction * top]
                n_tied = len(tied)
                best, best_res, _ = min(tied, key=lambda t: (t[2], -t[1][0], t[0]))
            rec["n_candidates"], rec["n_ring_tied"] = scored, n_tied
            if best is not None:
                rec.update(nucleus_ring=best, ring_ratio_nuc=best_res[1], ring_cov_nuc=best_res[2],
                           ring_changed=(best != nid_point))
                if best != nid_point and best in L.nuc_to_cell.index and int(L.nuc_to_cell[best]) in mask_ids:
                    cid, mtype, nid = int(L.nuc_to_cell[best]), "ring_override", best
        if d.call in PNN_CALLS and nid > 0 and nid in cent.index and cid in mask_ids:
            rec["net_offset_px"], rec["net_offset_norm"] = net_offset(L, wfa_smooth, int(nid), cfg)
        rec.update(cell_mask_id=cid if cid in mask_ids else -1, match_type=mtype if cid in mask_ids else "",
                   nucleus_id=nid)
        out.append(rec)
    cols = ["det_id", "nucleus_point", "n_nuclei_near", "dist_to_nucleus_px", "nucleus_ring", "ring_ratio_nuc",
            "ring_cov_nuc", "n_candidates", "n_ring_tied", "ring_changed", "net_offset_px", "net_offset_norm", "cell_mask_id", "match_type", "nucleus_id"]
    res = pd.DataFrame(out, columns=cols)   # explicit columns/dtypes: a section with zero detections must not crash
    return res.astype({"det_id": "int64", "nucleus_point": "int64", "nucleus_ring": "int64", "n_ring_tied": "int64", "cell_mask_id": "int64",
                       "nucleus_id": "int64", "match_type": "object"})


def build_cell_table(cells: pd.DataFrame, det: pd.DataFrame, matched: pd.DataFrame,
                     max_net_offset: float | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Attach PNN status to every cell. Returns (cell table, unassigned detections, counters).

    A PNN cell whose net is centred too far from its nucleus (normalised offset > max_net_offset) is not a trustworthy
    match: its status becomes 'flagged' (the earlier status is kept in pnn_status_before_flag)."""
    cells = cells.copy()
    drop = [c for c in ("wfa_disk", "wfa_ring1", "wfa_ring2", "pnn_mask") if c in cells.columns]  # old ring-ratio call
    cells = cells.drop(columns=drop)
    xy = cells.geometry.str.extract(r"POINT \(([-\d.eE+]+) ([-\d.eE+]+)\)").astype(float)
    cells["x_xenium_px"], cells["y_xenium_px"] = xy[0], xy[1]
    cells = cells.rename(columns={"x_loc": "row_aligned", "y_loc": "col_aligned"})

    m = det.astype({"det_id": "int64"}).merge(matched, on="det_id", how="left")
    unassigned = m[m.cell_mask_id < 0].copy()
    assigned = m[m.cell_mask_id >= 0].copy()
    assigned["_rank"] = assigned.call.isin(PNN_CALLS).astype(int) * 10 + assigned.score
    best = assigned.sort_values(["_rank", "det_id"], ascending=[False, True]).drop_duplicates("cell_mask_id")
    n_dup = len(assigned) - len(best)

    cells["pnn_status"] = "no_detection"
    cells["pnn_rule"] = ""
    cells["pnn_match_type"] = ""
    for c in ("pnn_det_id", "pnn_nucleus_id", "pnn_det_score", "pnn_ring_ratio", "pnn_ring_cov", "pnn_nuc_dist_px", "pnn_n_nuclei_near",
              "pnn_offset_px", "pnn_offset_norm"):
        cells[c] = np.nan
    idx = pd.Series(np.arange(len(cells)), index=cells.mask_id.values)
    i = idx.loc[best.cell_mask_id.values].values
    cells.loc[cells.index[i], "pnn_status"] = np.where(best.call.isin(PNN_CALLS), "pnn", "uncertain")
    for col, src in [("pnn_rule", "call"), ("pnn_match_type", "match_type"), ("pnn_det_id", "det_id"),
                     ("pnn_nucleus_id", "nucleus_id"), ("pnn_det_score", "score"), ("pnn_ring_ratio", "ring_ratio"),
                     ("pnn_ring_cov", "ring_cov"), ("pnn_nuc_dist_px", "dist_to_nucleus_px"),
                     ("pnn_n_nuclei_near", "n_nuclei_near"), ("pnn_offset_px", "net_offset_px"),
                     ("pnn_offset_norm", "net_offset_norm")]:
        cells.loc[cells.index[i], col] = best[src].values
    cells["pnn_status_before_flag"] = cells.pnn_status
    cells["pnn_flag"] = ""
    n_flag = 0
    if max_net_offset and max_net_offset > 0:
        bad = (cells.pnn_status == "pnn") & (cells.pnn_offset_norm > max_net_offset)
        cells.loc[bad, "pnn_status"] = "flagged"
        cells.loc[bad, "pnn_flag"] = "net_off_centre"
        n_flag = int(bad.sum())
    info = {"n_flagged": n_flag, "n_unassigned": int(len(unassigned)), "n_duplicate_on_cell": int(n_dup),
            **{f"match_{k or 'none'}": int(v) for k, v in m.match_type.fillna("").value_counts().items()}}
    return cells, unassigned, info
