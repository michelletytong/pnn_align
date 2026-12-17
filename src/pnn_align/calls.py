"""Step 1b: turn raw detections into PNN calls.

  PNN_detector : detector score >= red_threshold
  PNN_ring     : score below that, but the WFA ring around the cell is as strong as the weakest
                 quarter (promote_quantile) of this section's PNN_detector ring measurements,
                 on BOTH ring ratio and ring coverage
  uncertain    : everything else (kept, never silently dropped)
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from .config import CallConfig

log = logging.getLogger(__name__)


def ring_features(img: np.ndarray, cy: float, cx: float, cfg: CallConfig) -> tuple[float, float]:
    """(ring_ratio, ring_cov) of a smoothed WFA image around (cy, cx).

    ring_ratio = median(ring) / median(background annulus); ring_cov = fraction of angular sectors whose
    median exceeds sector_factor x background. Radii in pixels of the aligned frame.
    """
    H, W = img.shape
    R = int(cfg.bg_out) + 1
    y0, y1 = max(int(cy) - R, 0), min(int(cy) + R + 1, H)
    x0, x1 = max(int(cx) - R, 0), min(int(cx) + R + 1, W)
    p = img[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dy, dx = yy - cy, xx - cx
    r = np.hypot(dy, dx)
    ring = (r >= cfg.ring_in) & (r <= cfg.ring_out)
    bg = (r >= cfg.bg_in) & (r <= cfg.bg_out)
    if not ring.any() or not bg.any():
        return np.nan, np.nan
    bgm = np.median(p[bg])
    ratio = np.median(p[ring]) / (bgm + 1e-6)
    sec = ((np.arctan2(dy, dx) + np.pi) / (2 * np.pi) * cfg.n_sectors).astype(int) % cfg.n_sectors
    hits = []
    for k in range(cfg.n_sectors):
        m = ring & (sec == k)
        hits.append(bool(m.any() and np.median(p[m]) > cfg.sector_factor * bgm))
    return float(ratio), float(np.mean(hits))


def smooth_wfa(wfa: np.ndarray, cfg: CallConfig) -> np.ndarray:
    return gaussian_filter(wfa.astype(np.float64), cfg.smooth_sigma)


def add_ring_features(det: pd.DataFrame, wfa_smooth: np.ndarray, cells: pd.DataFrame, cfg: CallConfig) -> pd.DataFrame:
    """Measure the ring around the nearest table cell (within cell_link_max_dist_px), else around the box centre.

    `cells` uses the CELL_INFO convention: x_loc = row, y_loc = col in the aligned frame.
    """
    det = det.copy()
    if det.empty:
        det["ring_ratio"] = det["ring_cov"] = det["ring_cell_dist_px"] = np.array([], dtype=float)
        return det
    tree = cKDTree(np.c_[cells.y_loc.values, cells.x_loc.values])   # (col, row)
    dist, idx = tree.query(det[["X", "Y"]].values)
    ratios, covs = [], []
    for (x, y), d, j in zip(det[["X", "Y"]].values, dist, idx):
        cy, cx = (cells.x_loc.values[j], cells.y_loc.values[j]) if d <= cfg.cell_link_max_dist_px else (y, x)
        a, b = ring_features(wfa_smooth, cy, cx, cfg)
        ratios.append(a)
        covs.append(b)
    det["ring_ratio"], det["ring_cov"], det["ring_cell_dist_px"] = ratios, covs, dist
    return det


def call_detections(det: pd.DataFrame, cfg: CallConfig) -> tuple[pd.DataFrame, dict]:
    """Add the `call` column. Returns (detections, info) where info holds the thresholds actually used."""
    det = det.copy()
    red = det.score >= cfg.red_threshold
    info = {"n_detections": int(len(det)), "n_red": int(red.sum()), "ratio_threshold": None, "cov_threshold": None,
            "promotion_enabled": False}
    det["call"] = np.where(red, "PNN_detector", "uncertain")
    if red.sum() >= cfg.min_reds:
        tr = det.loc[red, "ring_ratio"].quantile(cfg.promote_quantile)
        tc = det.loc[red, "ring_cov"].quantile(cfg.promote_quantile)
        promote = (~red) & (det.ring_ratio >= tr) & (det.ring_cov >= tc)   # NaN compares False
        det.loc[promote, "call"] = "PNN_ring"
        info.update(ratio_threshold=float(tr), cov_threshold=float(tc), promotion_enabled=True)
    else:
        log.warning("only %d detections with score >= %.2f (< min_reds=%d): ring promotion disabled",
                    int(red.sum()), cfg.red_threshold, cfg.min_reds)
    info.update({f"n_{k}": int(v) for k, v in det.call.value_counts().items()})
    return det, info
