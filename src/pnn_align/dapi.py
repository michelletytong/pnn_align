"""Histology-DAPI nuclei (Cellpose) versus Xenium nuclei: segmentation, agreement per cell, and section-level QC.

Why: the Xenium nuclei and the histology DAPI come from two separate processes (the slice is re-stained and imaged
after Xenium and can move or fold on the slide). Where the two disagree, anything measured in the histology (the WFA /
PNN channel) around a Xenium cell is less trustworthy. This module measures that agreement.

  * segment_dapi(): runs Cellpose-SAM in its own environment (worker script, subprocess) on the DAPI channel.
  * compare(): IoU (intersection over union) of every Xenium nucleus with every overlapping DAPI nucleus.
  * add_dapi_columns(): per Xenium cell `dapi_iou` (best IoU of any of its nuclei), `keep_dapi_iou` (>= dapi.min_iou),
  * add_region_columns() (called by the quality-check step): `in_suspect_region` (inside a magenta or cyan square of
    qc_dapi_overview.png) and `keep_cell` (= keep_dapi_iou and not in_suspect_region).
    Excluded cells stay in the table; this is a flag, like pnn_status 'flagged'.
  * section_qc(): nucleus counts, match rates, DAPI-only / Xenium-only nuclei, and the blocks where one method has
    nuclei that the other does not (a sign of folded, moved or damaged tissue).
  * render_examples() / render_overview(): figures for manual inspection.

A nucleus with no counterpart in the other method (best IoU < dapi.only_iou) is called "DAPI-only" or "Xenium-only".
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from PIL import Image, ImageDraw
from scipy.ndimage import maximum_filter, minimum_filter

from .config import DapiConfig


class DapiError(RuntimeError):
    pass


EXAMPLE_BANDS = ((0.08, 0.15), (0.25, 0.35), (0.45, 0.55), (0.65, 0.75), (0.85, 1.01))   # IoU ranges shown in the figure
EXAMPLES_PER_BAND = 3


# ------------------------------------------------------------------------------------------------------------------
# segmentation (subprocess)
# ------------------------------------------------------------------------------------------------------------------
def worker_script(cfg: DapiConfig) -> Path:
    return Path(cfg.worker).expanduser() if cfg.worker else Path(__file__).with_name("cellpose_worker.py")


def segment_dapi(image_tif: Path, channel: int, out_tif: Path, info_json: Path, log_path: Path, cfg: DapiConfig,
                 crop: tuple[int, int, int, int] | None = None) -> dict:
    """Run Cellpose on one channel of a tif. Returns the worker's info (versions, settings, nucleus count)."""
    py, worker = Path(cfg.python).expanduser(), worker_script(cfg)
    for what, p in (("Cellpose python", py), ("Cellpose worker", worker), ("image", image_tif)):
        if not p.exists():
            raise DapiError(f"{what} not found: {p}")
    cmd = [str(py), str(worker), "--image", str(image_tif), "--channel", str(channel), "--out", str(out_tif),
           "--info", str(info_json), "--model", cfg.model, "--device", cfg.device, "--batch-size", str(cfg.batch_size),
           "--p-low", str(cfg.p_low), "--p-high", str(cfg.p_high)]
    if cfg.diameter is not None:
        cmd += ["--diameter", str(cfg.diameter)]
    if crop is not None:
        cmd += ["--crop", *map(str, crop)]
    out_tif.parent.mkdir(parents=True, exist_ok=True)
    for stale in (out_tif, info_json):
        if stale.exists():
            stale.unlink()   # never mistake an old file for this run's output
    with open(log_path, "w") as log:
        log.write("$ " + " ".join(cmd) + "\n")
        log.flush()
        try:
            r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=cfg.timeout_s)
        except subprocess.TimeoutExpired as e:
            raise DapiError(f"Cellpose timed out after {cfg.timeout_s}s (see {log_path})") from e
    if r.returncode != 0 or not out_tif.exists() or not info_json.exists():
        raise DapiError(f"Cellpose failed (exit {r.returncode}); see {log_path}")
    return json.loads(info_json.read_text())


def read_mask(path: Path, shape: tuple[int, int] | None = None) -> np.ndarray:
    if not Path(path).exists():
        raise DapiError(f"DAPI nucleus mask not found: {path}")
    m = tifffile.imread(path)
    if m.ndim != 2:
        raise DapiError(f"{Path(path).name}: expected a 2-D label image, got shape {m.shape}")
    if shape is not None and m.shape != tuple(shape):
        raise DapiError(f"{Path(path).name}: shape {m.shape} differs from the Xenium label frame {tuple(shape)}")
    return m.astype(np.int64)


# ------------------------------------------------------------------------------------------------------------------
# agreement between the two nucleus sets
# ------------------------------------------------------------------------------------------------------------------
def overlap_pairs(xen: np.ndarray, dapi: np.ndarray) -> pd.DataFrame:
    """One row per (Xenium nucleus, DAPI nucleus) pair that shares pixels, with IoU."""
    if xen.shape != dapi.shape:
        raise DapiError(f"label images differ in shape: {xen.shape} vs {dapi.shape}")
    m = (xen > 0) & (dapi > 0)
    p = (pd.DataFrame({"xenium_id": xen[m], "dapi_id": dapi[m]}).groupby(["xenium_id", "dapi_id"]).size().reset_index(name="n"))
    ax, ad = np.bincount(xen.ravel()), np.bincount(dapi.ravel())
    p["iou"] = p.n / (ax[p.xenium_id] + ad[p.dapi_id] - p.n)
    return p


def best_iou(ids: np.ndarray, pairs: pd.DataFrame, col: str) -> pd.Series:
    """Best IoU of each nucleus id (0 when it overlaps nothing in the other set)."""
    return pairs.groupby(col).iou.max().reindex(ids).fillna(0.0)


def centroids(labels: np.ndarray, ids: np.ndarray) -> pd.DataFrame:
    rr, cc = np.nonzero(labels)
    lab = labels[rr, cc]
    cnt = np.bincount(lab, minlength=int(ids.max()) + 1 if len(ids) else 1)
    cy = np.bincount(lab, weights=rr, minlength=len(cnt))
    cx = np.bincount(lab, weights=cc, minlength=len(cnt))
    return pd.DataFrame({"y": cy[ids] / cnt[ids], "x": cx[ids] / cnt[ids], "area": cnt[ids]}, index=ids)


def cell_dapi_iou(cells: pd.DataFrame, nuc_to_cell: pd.Series, best_xenium: pd.Series) -> pd.Series:
    """Per Xenium cell (mask_id): best IoU over its nuclei. Cells with no nucleus in the label image get 0."""
    d = pd.DataFrame({"cell": nuc_to_cell.values, "iou": best_xenium.reindex(nuc_to_cell.index).fillna(0.0).values})
    per_cell = d.groupby("cell").iou.max()
    return cells.mask_id.map(per_cell).fillna(0.0).rename("dapi_iou")


def add_dapi_columns(cells: pd.DataFrame, iou: pd.Series, cfg: DapiConfig) -> pd.DataFrame:
    out = cells.copy()
    out["dapi_iou"] = iou.round(3).values
    out["keep_dapi_iou"] = out.dapi_iou >= cfg.min_iou
    return out


def add_region_columns(cells: pd.DataFrame, in_region: np.ndarray) -> pd.DataFrame:
    """Step 4 (quality check): `in_suspect_region` and `keep_cell` (= keep_dapi_iou and not in_suspect_region)."""
    out = cells.copy()
    out["in_suspect_region"] = np.asarray(in_region, bool)
    out["keep_cell"] = out.keep_dapi_iou & ~out.in_suspect_region
    return out


# ------------------------------------------------------------------------------------------------------------------
# section-level QC
# ------------------------------------------------------------------------------------------------------------------
def _block_sums(tile_counts: np.ndarray, k: int) -> np.ndarray:
    """Sum of every k x k group of neighbouring tiles (valid positions only)."""
    c = np.pad(tile_counts, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]


def region_blocks(cent_dapi: pd.DataFrame, only_dapi: np.ndarray, cent_xen: pd.DataFrame, only_xen: np.ndarray,
                  shape: tuple[int, int], cfg: DapiConfig) -> pd.DataFrame:
    """Blocks (block_px wide, stride block_step_px) with the share of nuclei that have no counterpart in the other method."""
    s, k = cfg.block_step_px, cfg.block_px // cfg.block_step_px
    ny, nx = -(-shape[0] // s), -(-shape[1] // s)

    def tiles(c: pd.DataFrame, mask: np.ndarray) -> np.ndarray:
        t = np.zeros((ny, nx))
        np.add.at(t, ((c.y.values[mask] // s).astype(int).clip(0, ny - 1), (c.x.values[mask] // s).astype(int).clip(0, nx - 1)), 1)
        return t

    if ny < k or nx < k:
        return pd.DataFrame(columns=["y0", "x0", "n_dapi", "n_xenium", "dapi_only", "xenium_only", "frac_dapi_only",
                                     "frac_xenium_only", "dapi_only_region", "xenium_only_region"])
    all_d, all_x = np.ones(len(cent_dapi), bool), np.ones(len(cent_xen), bool)
    n_d, n_x = _block_sums(tiles(cent_dapi, all_d), k), _block_sums(tiles(cent_xen, all_x), k)
    o_d, o_x = _block_sums(tiles(cent_dapi, only_dapi), k), _block_sums(tiles(cent_xen, only_xen), k)
    iy, ix = np.nonzero(np.maximum(n_d, n_x) >= cfg.region_min_nuclei)
    b = pd.DataFrame({"y0": iy * s, "x0": ix * s, "n_dapi": n_d[iy, ix].astype(int), "n_xenium": n_x[iy, ix].astype(int),
                      "dapi_only": o_d[iy, ix].astype(int), "xenium_only": o_x[iy, ix].astype(int)})
    b["frac_dapi_only"] = (b.dapi_only / b.n_dapi.clip(lower=1)).round(3)
    b["frac_xenium_only"] = (b.xenium_only / b.n_xenium.clip(lower=1)).round(3)
    b["dapi_only_region"] = (b.frac_dapi_only >= cfg.region_only_fraction) & (b.dapi_only >= cfg.region_min_only)
    b["xenium_only_region"] = (b.frac_xenium_only >= cfg.region_only_fraction) & (b.xenium_only >= cfg.region_min_only)
    return b


def cells_in_regions(row: np.ndarray, col: np.ndarray, blocks: pd.DataFrame, cfg: DapiConfig) -> np.ndarray:
    """True for cells inside a magenta (DAPI-only) or cyan (Xenium-only) square of qc_dapi_overview.png.

    The square drawn for a block is its central part (block_px / 4 trimmed from every side), so neighbouring blocks tile the
    region without overlap; this uses exactly those squares. `row`, `col` are the cell positions in the aligned frame."""
    row, col = np.asarray(row, float), np.asarray(col, float)
    inside = np.zeros(len(row), bool)
    if blocks is None or len(blocks) == 0:
        return inside
    reg = blocks[blocks.dapi_only_region | blocks.xenium_only_region]
    if reg.empty:
        return inside
    q, size = cfg.block_px // 4, cfg.block_px - 2 * (cfg.block_px // 4)
    y0, x0 = reg.y0.values[None, :] + q, reg.x0.values[None, :] + q
    for i in range(0, len(row), 4000):     # chunked so cells x blocks never gets large
        r, c = row[i:i + 4000, None], col[i:i + 4000, None]
        inside[i:i + 4000] = ((r >= y0) & (r < y0 + size) & (c >= x0) & (c < x0 + size)).any(1)
    return inside


def compare(xen: np.ndarray, dapi: np.ndarray, cfg: DapiConfig) -> dict:
    """Everything derived from the two label images (no I/O): pairs, best IoUs, centroids, only-flags, blocks, summary."""
    xid, did = np.unique(xen)[1:], np.unique(dapi)[1:]
    pairs = overlap_pairs(xen, dapi)
    bx, bd = best_iou(xid, pairs, "xenium_id"), best_iou(did, pairs, "dapi_id")
    only_x, only_d = (bx.values < cfg.only_iou), (bd.values < cfg.only_iou)
    cx, cd = centroids(xen, xid), centroids(dapi, did)
    blocks = region_blocks(cd, only_d, cx, only_x, xen.shape, cfg)
    n_kept_dapi = int((~only_d).sum())

    def pct(num, den):
        return round(100 * num / den, 1) if den else None

    info = {"n_xenium_nuclei": len(xid), "n_dapi_nuclei": len(did),
            "n_dapi_only": int(only_d.sum()), "pct_dapi_only": pct(only_d.sum(), len(did)),
            "n_xenium_only": int(only_x.sum()), "pct_xenium_only": pct(only_x.sum(), len(xid))}
    for tag, thr in (("min_iou", cfg.min_iou), ("iou05", 0.5)):   # DAPI-only nuclei are left out of the DAPI-side denominator
        info[f"pct_dapi_matched_{tag}"] = pct((bd[~only_d] >= thr).sum(), n_kept_dapi)
        info[f"pct_xenium_matched_{tag}"] = pct((bx >= thr).sum(), len(xid))
    info["n_dapi_only_blocks"] = int(blocks.dapi_only_region.sum()) if len(blocks) else 0
    info["n_xenium_only_blocks"] = int(blocks.xenium_only_region.sum()) if len(blocks) else 0
    return {"pairs": pairs, "best_xenium": bx, "best_dapi": bd, "cent_xenium": cx, "cent_dapi": cd,
            "only_xenium": only_x, "only_dapi": only_d, "blocks": blocks, "info": info}


def warnings_for(info: dict, cfg: DapiConfig) -> list[str]:
    w = []
    if info["n_dapi_only_blocks"] >= cfg.warn_dapi_only_blocks:
        w.append(f"{info['n_dapi_only_blocks']} blocks of {cfg.block_px} px hold DAPI nuclei with no Xenium nucleus "
                 f"(possible folded, moved or damaged tissue; see qc_dapi_overview.png)")
    return w


# ------------------------------------------------------------------------------------------------------------------
# figures (the data behind each figure is saved next to it)
# ------------------------------------------------------------------------------------------------------------------
def _display(img: np.ndarray, p_low: float = 1.0, p_high: float = 99.8) -> np.ndarray:
    nz = img[img > 0]
    lo, hi = np.percentile(nz, [p_low, p_high]) if nz.size else (0.0, 1.0)
    return (np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def _edges(lab: np.ndarray, sc: int, width: int | None = None) -> np.ndarray:
    """Outline (inside the nucleus, all four sides) of a label image enlarged `sc` times; ~sc/4 px wide so it stays visible."""
    big = np.kron(lab, np.ones((sc, sc), lab.dtype)) if sc > 1 else lab
    w = max(1, sc // 4) if width is None else width
    k = 2 * w + 1
    return (big > 0) & (maximum_filter(big, size=k) != minimum_filter(big, size=k))


def pick_examples(pairs: pd.DataFrame, cent_xen: pd.DataFrame, shape: tuple[int, int], cfg: DapiConfig, half: int = 22) -> pd.DataFrame:
    """A few random one-to-one nucleus pairs per IoU band, away from the image border."""
    p = pairs.sort_values("iou", ascending=False).drop_duplicates("xenium_id").drop_duplicates("dapi_id")
    p = p.join(cent_xen[["y", "x"]], on="xenium_id")
    p = p[(p.y > half) & (p.y < shape[0] - half) & (p.x > half) & (p.x < shape[1] - half)]
    rng = np.random.default_rng(cfg.example_seed)
    rows = []
    for b, (lo, hi) in enumerate(EXAMPLE_BANDS):
        q = p[(p.iou >= lo) & (p.iou < hi)]
        take = q.iloc[np.sort(rng.choice(len(q), min(EXAMPLES_PER_BAND, len(q)), replace=False))] if len(q) else q
        rows.append(take.assign(band=b, band_lo=lo, band_hi=min(hi, 1.0)))
    return pd.concat(rows, ignore_index=True) if rows else p.iloc[:0]


def render_examples(dapi_img: np.ndarray, xen: np.ndarray, dapi_lab: np.ndarray, examples: pd.DataFrame, out_png: Path,
                    half: int = 22, sc: int = 8) -> None:
    """One column per IoU band; each tile is the DAPI with the matched Xenium nucleus (cyan) and DAPI nucleus (magenta)."""
    g = _display(dapi_img)
    cols = []
    for b in range(len(EXAMPLE_BANDS)):
        tiles = []
        for _, r in examples[examples.band == b].iterrows():
            y0, x0 = int(round(r.y)) - half, int(round(r.x)) - half
            sl = (slice(y0, y0 + 2 * half), slice(x0, x0 + 2 * half))
            im = np.array(Image.fromarray(g[sl]).resize((2 * half * sc,) * 2, Image.LANCZOS).convert("RGB"))
            im[_edges(np.where(dapi_lab[sl] == r.dapi_id, dapi_lab[sl], 0), sc)] = (255, 0, 255)
            im[_edges(np.where(xen[sl] == r.xenium_id, xen[sl], 0), sc)] = (0, 255, 255)
            pil = Image.fromarray(im)
            ImageDraw.Draw(pil).text((4, 2), f"IoU {r.iou:.2f}", fill=(255, 255, 0))
            tiles.append(np.array(pil))
        while len(tiles) < EXAMPLES_PER_BAND:
            tiles.append(np.zeros((2 * half * sc, 2 * half * sc, 3), np.uint8))
        cols.append(np.vstack(tiles))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.hstack(cols)).save(out_png, optimize=True)


def render_overview(dapi_img: np.ndarray, blocks: pd.DataFrame, cfg: DapiConfig, title: str, out_png: Path) -> None:
    """Half-resolution DAPI with DAPI-only blocks tinted magenta and Xenium-only blocks tinted cyan."""
    H, W = dapi_img.shape
    rgb = np.repeat(_display(dapi_img)[..., None], 3, 2).astype(np.float32)
    b, q = cfg.block_px, cfg.block_px // 4
    for key, col in (("dapi_only_region", (255, 0, 255)), ("xenium_only_region", (0, 255, 255))):
        mk = np.zeros((H, W), bool)
        for _, r in blocks[blocks[key]].iterrows():
            mk[int(r.y0) + q:int(r.y0) + b - q, int(r.x0) + q:int(r.x0) + b - q] = True
        rgb[mk] = 0.45 * rgb[mk] + 0.55 * np.array(col)
    im = Image.fromarray(rgb.astype(np.uint8)).resize((max(W // 2, 1), max(H // 2, 1)), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 14], fill=(0, 0, 0))
    d.text((4, 2), f"{title}: magenta = DAPI-only region, cyan = Xenium-only region (>= {cfg.region_only_fraction:.0%} of "
                   f"nuclei in a {cfg.block_px} px block have no counterpart)", fill=(255, 255, 255))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_png, optimize=True)


def figure_message(paths: list[Path]) -> str:
    return ("A few example figures were saved for MANUAL INSPECTION of the DAPI-vs-Xenium nucleus agreement; please look at them "
            "before trusting the dapi_* columns:\n  " + "\n  ".join(str(p) for p in paths))

