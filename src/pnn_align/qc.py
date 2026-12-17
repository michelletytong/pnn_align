"""QC picture: one tile per PNN cell showing the matched cell, so a human can audit the matching."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_dilation

from .config import QCConfig

BORDER = {"PNN_detector": (0, 200, 255), "PNN_ring": (255, 150, 0)}
FLAG_BORDER = (255, 0, 255)


def _font(size: int):
    for p in ("/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _edge(mask: np.ndarray, w: int = 2) -> np.ndarray:
    return mask & ~binary_dilation(~mask, iterations=w)


def render_match_gallery(wfa_u8: np.ndarray, nuc: np.ndarray, cel: np.ndarray, cells: pd.DataFrame,
                         det: pd.DataFrame, cfg: QCConfig, title: str, out_png: Path) -> int:
    """Gallery of every PNN cell, then every flagged one (magenta border). Red cross = box centre, green = matched cell,
    yellow = all nuclei."""
    half, sc, cols = cfg.tile_half_px, cfg.scale, cfg.cols
    th = half * 2 * sc
    p = cells[cells.pnn_status.isin(["pnn", "flagged"])].assign(_f=lambda t: (t.pnn_status == "flagged").astype(int)).sort_values(["_f", "pnn_det_id"])
    d = det.set_index("det_id")
    f1, f2, ft = _font(8 * sc), _font(6 * sc), _font(11 * sc)
    head = 40 * sc
    rows = max((len(p) + cols - 1) // cols, 1)
    canvas = Image.new("RGB", (cols * th, head + rows * th), (20, 20, 20))
    dr = ImageDraw.Draw(canvas)
    dr.text((10, 8), title, font=ft, fill=(255, 255, 255))
    dr.text((10, 8 + 14 * sc), "Red cross = detector box centre; green = matched cell; yellow = Xenium nuclei; "
            "border cyan = detector PNN, orange = ring-promoted, magenta = flagged (net off-centre)", font=f2, fill=(220, 220, 220))
    pad = np.pad(wfa_u8, half)
    pc, pn = np.pad(cel, half), np.pad(nuc, half)

    def blend(t, m, col, a):
        t[m] = (t[m] * (1 - a) + np.array(col) * a).astype(np.uint8)

    def up(m):
        return np.kron(m.astype(np.uint8), np.ones((sc, sc), np.uint8)).astype(bool)

    for k, (_, row) in enumerate(p.iterrows()):
        did = int(row.pnn_det_id)
        r, c = int(round(d.loc[did, "Y"])), int(round(d.loc[did, "X"]))
        y, x = r + half, c + half
        t = np.array(Image.fromarray(pad[y - half:y + half, x - half:x + half]).resize((th, th), Image.LANCZOS).convert("RGB"))
        blend(t, _edge(up(pn[y - half:y + half, x - half:x + half] > 0)), (255, 255, 0), cfg.alpha_nucleus)
        blend(t, _edge(up(pc[y - half:y + half, x - half:x + half] == row.mask_id)), (0, 255, 0), cfg.alpha_cell)
        im = Image.fromarray(t)
        g = ImageDraw.Draw(im)
        m = th // 2
        g.line([m - 2 * sc, m, m + 2 * sc, m], fill=(255, 0, 0), width=max(sc // 2, 1))
        g.line([m, m - 2 * sc, m, m + 2 * sc], fill=(255, 0, 0), width=max(sc // 2, 1))
        flagged = row.pnn_status == "flagged"
        g.rectangle([0, 0, th - 1, th - 1], outline=FLAG_BORDER if flagged else BORDER.get(row.pnn_rule, (160, 160, 160)), width=max(sc // 2, 1))
        g.rectangle([2, 2, (66 if flagged else 50) * sc, 14 * sc], fill=(0, 0, 0))
        g.text((4, 3), f"det#{did} " + (f"FLAGGED off={row.pnn_offset_norm:.2f}" if flagged else row.pnn_match_type), font=f1, fill=(255, 0, 255) if flagged else (255, 255, 0))
        g.text((4, 3 + 8 * sc), str(row.get("subclass_name", ""))[:26], font=f2, fill=(255, 255, 255))
        canvas.paste(im, ((k % cols) * th, head + (k // cols) * th))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, optimize=True)
    return len(p)
