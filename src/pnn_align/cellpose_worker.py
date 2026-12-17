"""Cellpose worker. Runs INSIDE the Cellpose environment (scripts/setup_cellpose.sh), called by pnn_align as a subprocess.

It deliberately imports nothing from pnn_align, so the Cellpose environment does not need pnn_align installed.
Interface: a tif + channel in, a uint32 label tif (0 = background) and a small json with versions/settings out.

    python cellpose_worker.py --image IN.tif --channel 0 --out LABELS.tif --info INFO.json
           [--crop Y0 X0 H W] [--model cpsam_v2] [--diameter D] [--device cpu] [--batch-size 8] [--p-low 1] [--p-high 99.8]
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path

import numpy as np
import tifffile


def normalise(img: np.ndarray, p_low: float, p_high: float) -> np.ndarray:
    """Stretch to 0-1 between percentiles of the non-zero pixels (zero = padding outside the tissue frame)."""
    nz = img[img > 0]
    if nz.size == 0:
        raise SystemExit("image has no non-zero pixels")
    lo, hi = np.percentile(nz, [p_low, p_high])
    if not hi > lo:
        raise SystemExit("image has no contrast between the chosen percentiles")
    return np.clip((img - lo) / (hi - lo), 0, 1).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--channel", type=int, default=0, help="channel index for a multi-channel tif; ignored for 2-D images")
    ap.add_argument("--out", required=True)
    ap.add_argument("--info", required=True)
    ap.add_argument("--crop", type=int, nargs=4, metavar=("Y0", "X0", "H", "W"))
    ap.add_argument("--model", default="cpsam_v2")
    ap.add_argument("--diameter", type=float, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--p-low", type=float, default=1.0)
    ap.add_argument("--p-high", type=float, default=99.8)
    a = ap.parse_args()

    import torch
    from cellpose import models

    arr = tifffile.imread(a.image)
    if arr.ndim == 3:
        arr = arr[a.channel]
    elif arr.ndim != 2:
        raise SystemExit(f"expected a 2-D or [channel, row, col] tif, got shape {arr.shape}")
    arr = arr.astype(np.float32)
    y0 = x0 = 0
    if a.crop:
        y0, x0, h, w = a.crop
        arr = arr[y0:y0 + h, x0:x0 + w]
    img = normalise(arr, a.p_low, a.p_high)

    t0 = time.time()
    use_gpu = a.device != "cpu"
    torch.manual_seed(0)    # Cellpose inference is deterministic on CPU; the seed is set and recorded anyway
    kw = {"pretrained_model": a.model}
    model = (models.CellposeModel(gpu=True, device=torch.device(a.device), **kw) if use_gpu
             else models.CellposeModel(gpu=False, **kw))
    labels, _, _ = model.eval(img, diameter=a.diameter, normalize=False, batch_size=a.batch_size)
    # every other eval() option is left at the installed Cellpose version's default (flow_threshold, cellprob_threshold, ...);
    # record the values actually in force so a different default in another version is visible
    import inspect
    defaults = {k: v.default for k, v in inspect.signature(model.eval).parameters.items()
                if v.default is not inspect.Parameter.empty and isinstance(v.default, (bool, int, float, str, type(None)))}
    tifffile.imwrite(a.out, labels.astype(np.uint32), compression="zlib")
    weights = Path(str(model.pretrained_model))
    h = hashlib.sha256()
    with open(weights, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    info = {"weights_file": weights.name, "weights_sha256": h.hexdigest(), "cellpose": importlib.metadata.version("cellpose"), "torch": torch.__version__, "model": a.model,
            "seed": 0, "eval_defaults": defaults, "diameter": a.diameter, "device": a.device, "batch_size": a.batch_size, "p_low": a.p_low, "p_high": a.p_high,
            "crop": [y0, x0, *arr.shape] if a.crop else None, "image_shape": list(arr.shape),
            "n_nuclei": int(len(np.unique(labels)) - 1), "seconds": round(time.time() - t0, 1)}
    with open(a.info, "w") as f:
        json.dump(info, f, indent=2)


if __name__ == "__main__":
    main()
