"""Stand-in for src/pnn_align/cellpose_worker.py: labels connected bright regions of the DAPI channel (no Cellpose needed)."""
import argparse, json, os, sys
import numpy as np, tifffile
from scipy import ndimage as ndi
ap = argparse.ArgumentParser()
for k in ("--image", "--out", "--info", "--model", "--device", "--p-low", "--p-high", "--batch-size", "--diameter"):
    ap.add_argument(k)
ap.add_argument("--channel", type=int, default=0); ap.add_argument("--crop", type=int, nargs=4)
a = ap.parse_args()
if os.environ.get("FAKE_CELLPOSE_FAIL"):
    sys.exit(3)
arr = tifffile.imread(a.image)
arr = arr[a.channel] if arr.ndim == 3 else arr
if a.crop:
    y0, x0, h, w = a.crop; arr = arr[y0:y0 + h, x0:x0 + w]
lab, n = ndi.label(arr > (arr.min() + arr.max()) / 2)
tifffile.imwrite(a.out, lab.astype(np.uint32))
json.dump({"cellpose": "fake", "n_nuclei": int(n), "model": a.model}, open(a.info, "w"))
