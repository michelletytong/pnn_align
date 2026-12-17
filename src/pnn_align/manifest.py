"""Per-section manifest: what ran, with which parameters and software, and whether each step is up to date."""
from __future__ import annotations

import datetime as dt
import json
import platform
from pathlib import Path


def now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def file_stamp(path: Path) -> dict:
    s = path.stat()
    return {"path": str(path), "size": s.st_size, "mtime_ns": s.st_mtime_ns}


def load(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError:
            return {}
    return {}


def redact_home(text: str) -> str:
    """Replace the home directory by '~' so manifests can be shared without a user name or machine layout."""
    return text.replace(str(Path.home()), "~")


def save(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(redact_home(json.dumps(data, indent=2, sort_keys=True, default=str)))
    tmp.replace(path)   # atomic: a crash never leaves a half-written manifest


def environment() -> dict:
    import numpy, pandas, scipy, tifffile, zarr
    from . import __version__
    return {"pnn_align": __version__, "python": platform.python_version(), "os": platform.platform(), "numpy": numpy.__version__,
            "pandas": pandas.__version__, "scipy": scipy.__version__, "tifffile": tifffile.__version__,
            "zarr": zarr.__version__}
