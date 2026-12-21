"""Run the pretrained PNN detector (ciampluca/counting_perineuronal_nets) as an external process.

The detector needs an old stack (python 3.8 / torch 1.11), so it lives in its own environment and is
called through its own predict.py. The only interface is: an 8-bit tif in, a CSV of boxes out.
"""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DetectorConfig
from .data_io import InputError


class DetectorError(RuntimeError):
    pass


def detector_info(cfg: DetectorConfig) -> dict:
    """Identify exactly which detector produced the numbers (recorded in every manifest)."""
    repo = Path(cfg.repo).expanduser()
    info = {"repo": str(repo), "run_dir": cfg.run_dir}

    def git(*a):
        r = subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None

    info["git_head"] = git("rev-parse", "HEAD")
    info["git_dirty_files"] = (git("status", "--porcelain", "--", "predict.py", "models", "methods", "datasets", "utils") or "")
    w = repo / cfg.run_dir / "best.pth"
    if w.exists():
        h = hashlib.sha256()
        with open(w, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        info["weights_sha256"] = h.hexdigest()
    return info


def check_detector(cfg: DetectorConfig) -> None:
    repo = Path(cfg.repo).expanduser()
    for what, p in [("detector repo", repo), ("predict.py", repo / "predict.py"),
                    ("detector run dir", repo / cfg.run_dir / "best.pth"), ("detector python", Path(cfg.python).expanduser())]:
        if not p.exists():
            raise DetectorError(f"{what} not found: {p}")


def run_detector(u8_tif: Path, out_csv: Path, log_path: Path, cfg: DetectorConfig) -> pd.DataFrame:
    check_detector(cfg)
    repo = Path(cfg.repo).expanduser()
    cmd = [str(Path(cfg.python).expanduser()), "predict.py", cfg.run_dir, "-t", str(cfg.min_score),
           "-d", cfg.device, "-b", str(cfg.batch_size), "-o", str(out_csv.resolve()), str(u8_tif.resolve())]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if out_csv.exists():
        out_csv.unlink()   # never mistake an old file for this run's output
    with open(log_path, "w") as log:
        log.write("$ " + " ".join(cmd) + "\n")
        log.flush()
        try:
            r = subprocess.run(cmd, cwd=repo, stdout=log, stderr=subprocess.STDOUT, timeout=cfg.timeout_s)
        except subprocess.TimeoutExpired as e:
            raise DetectorError(f"detector timed out after {cfg.timeout_s}s (see {log_path})") from e
    if r.returncode != 0 or not out_csv.exists():
        raise DetectorError(f"detector failed (exit {r.returncode}); see {log_path}")
    return read_detections(out_csv)


def read_detections(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    missing = {"X", "Y", "score"} - set(df.columns)
    if missing:
        raise DetectorError(f"{csv_path.name}: missing column(s) {sorted(missing)}")
    return df


def number_detections(df: pd.DataFrame) -> pd.DataFrame:
    """Give each detection a stable id: rank by score (high to low), ties broken by position."""
    df = df.sort_values(["score", "Y", "X"], ascending=[False, True, True], kind="mergesort").reset_index(drop=True)
    df.insert(0, "det_id", np.arange(1, len(df) + 1))
    return df
