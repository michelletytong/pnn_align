"""Loading of the aligned histology image, Xenium label masks and the cell table, plus frame validation.

Frame convention (verified on our development dataset): the aligned images are indexed [row, col]; the Xenium label
pyramid level '2' is indexed [y, x] at the same scale and is TRANSPOSED relative to them.
Everything downstream works in the aligned frame ([row, col]).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import zarr
from zarr.storage import ZipStore

REQUIRED_CELL_COLUMNS = ["mask_id", "geometry", "x_loc", "y_loc"]


class InputError(RuntimeError):
    pass


class FrameError(InputError):
    pass


def read_aligned(path: Path, dapi_ch: int, wfa_ch: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (dapi, wfa) as 2-D arrays from a (C, H, W) aligned tif."""
    if not path.exists():
        raise InputError(f"aligned image not found: {path}")
    arr = tifffile.imread(path)
    if arr.ndim != 3:
        raise InputError(f"{path.name}: expected (C, H, W), got shape {arr.shape}")
    need = max(dapi_ch, wfa_ch) + 1
    if arr.shape[0] < need:
        raise InputError(f"{path.name}: has {arr.shape[0]} channels, need at least {need}")
    return arr[dapi_ch], arr[wfa_ch]


def read_cell_info(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise InputError(f"cell table not found: {path}")
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_CELL_COLUMNS if c not in df.columns]
    if missing:
        raise InputError(f"{path.name}: missing column(s) {missing}")
    if df.mask_id.duplicated().any():
        raise InputError(f"{path.name}: duplicated mask_id values")
    return df


def open_labels(source: Path, level: str) -> tuple[np.ndarray, np.ndarray]:
    """Read nucleus and cell label images (aligned frame, i.e. already transposed).

    `source` is a spatialdata .zarr.zip (read in place, nothing is extracted) or an unzipped .zarr directory.
    """
    if not source.exists():
        raise InputError(f"Xenium zarr not found: {source}")
    store = ZipStore(str(source), mode="r") if source.is_file() else str(source)
    try:
        g = zarr.open_group(store, mode="r")
        try:
            nuc = g[f"labels/nucleus_labels/{level}"][:]
            cel = g[f"labels/cell_labels/{level}"][:]
        except KeyError as e:
            raise InputError(f"{source.name}: missing labels at level {level!r}: {e}") from e
    finally:
        if isinstance(store, ZipStore):
            store.close()
    return np.ascontiguousarray(nuc.T), np.ascontiguousarray(cel.T)


def check_frame(dapi: np.ndarray, nuc: np.ndarray, min_contrast: float) -> float:
    """Raise FrameError unless the nucleus labels sit on bright DAPI (right shape AND right orientation).

    Returns mean DAPI inside nuclei / outside nuclei (about 14 when correct, about 1.6 when flipped).
    """
    if dapi.shape != nuc.shape:
        raise FrameError(f"label image {nuc.shape} (after transpose) does not match aligned image {dapi.shape}")
    inside = nuc > 0
    if not inside.any() or inside.all():
        raise FrameError("nucleus label image is empty or covers everything")
    ratio = float(dapi[inside].mean() / max(dapi[~inside].mean(), 1e-9))
    if ratio < min_contrast:
        raise FrameError(f"DAPI contrast inside/outside nuclei is {ratio:.2f} (< {min_contrast}); "
                         "labels are probably misaligned with the aligned image")
    return ratio


def to_uint8(img: np.ndarray, p_low: float, p_high: float) -> np.ndarray:
    """Percentile stretch of the non-zero pixels to 0-255 (the detector was trained on 8-bit images)."""
    pos = img[img > 0]
    if pos.size == 0:
        raise InputError("image has no positive pixels")
    lo, hi = np.percentile(pos, [p_low, p_high])
    if not hi > lo:
        raise InputError(f"degenerate intensity range (lo={lo}, hi={hi})")
    return (np.clip((img.astype(np.float64) - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
