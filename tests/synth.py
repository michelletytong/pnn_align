"""Tiny synthetic section: known nuclei, a WFA ring around one of them, and a matching cell table."""
from __future__ import annotations

import numpy as np
import pandas as pd

H, W = 120, 140


def disk(shape, cy, cx, r):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return np.hypot(yy - cy, xx - cx) <= r


def make_section(ring_on="B", seed=0):
    """Three nuclei A(40,40) B(40,62) C(90,100), radius 5. A WFA ring (r 7-10) around `ring_on`."""
    rng = np.random.default_rng(seed)
    centres = {"A": (40, 40), "B": (40, 62), "C": (90, 100)}
    nuc = np.zeros((H, W), np.uint32)
    cel = np.zeros((H, W), np.uint32)
    for i, (k, (cy, cx)) in enumerate(centres.items(), start=1):
        nuc[disk(nuc.shape, cy, cx, 5)] = 100 + i              # nucleus ids deliberately != cell ids
        cel[disk(cel.shape, cy, cx, 9) & (cel == 0)] = i       # cell ids 1..3
    nuc[nuc > 0]  # noqa
    dapi = np.where(nuc > 0, 4000.0, 300.0) + rng.normal(0, 20, (H, W))
    wfa = 300.0 + rng.normal(0, 10, (H, W))
    cy, cx = centres[ring_on]
    yy, xx = np.mgrid[:H, :W]
    r = np.hypot(yy - cy, xx - cx)
    wfa[(r >= 7) & (r <= 10)] += 600.0
    cells = pd.DataFrame({
        "mask_id": [1, 2, 3],
        "subclass_name": ["Pvalb", "Lamp5", "Astro"], "class_name": ["GABA", "GABA", "NN"],
        "geometry": [f"POINT ({cx * 4}.0 {cy * 4}.0)" for cy, cx in centres.values()],
        "x_loc": [float(cy) for cy, cx in centres.values()],   # CELL_INFO: x_loc = row, y_loc = col
        "y_loc": [float(cx) for cy, cx in centres.values()],
        "wfa_disk": 1.0, "wfa_ring1": 1.0, "wfa_ring2": 1.0, "pnn_mask": False,
    })
    return dict(dapi=dapi, wfa=wfa, nuc=nuc, cel=cel, cells=cells, centres=centres)
