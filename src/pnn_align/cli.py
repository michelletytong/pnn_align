from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import ConfigError, discover_sections, load_config
from .dapi import figure_message
from .pipeline import STEPS, run_sections


def parse_sections(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    ap = argparse.ArgumentParser(prog="pnn_align", description="Stage 1 steps 1-2: PNN detection and PNN-to-cell matching")
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--subject", help="subject ID; overrides paths.subject in the config (so one config serves every subject)")
    ap.add_argument("--sections", default="all", help="'all' (default: every section with an aligned image in the data folder) or e.g. '1,3,5-8'")
    ap.add_argument("--steps", default=",".join(STEPS), help=f"comma list from {STEPS}")
    ap.add_argument("--force", action="store_true", help="re-run steps even if up to date")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
    try:
        cfg = load_config(a.config, a.subject)
        steps = tuple(s.strip() for s in a.steps.split(",") if s.strip())
        bad = set(steps) - set(STEPS)
        if bad:
            raise ConfigError(f"unknown step(s) {sorted(bad)}; valid: {STEPS}")
        sections = discover_sections(cfg) if a.sections.strip().lower() == "all" else parse_sections(a.sections)
        if a.sections.strip().lower() == "all":
            print(f"running all {len(sections)} sections found: {sections}", file=sys.stderr)
    except (ConfigError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    df = run_sections(cfg, sections, steps, a.force)
    cols = [c for c in ("section", "n_detections", "n_red", "n_PNN_ring", "n_pnn_cells", "n_uncertain_cells",
                        "n_ring_override", "n_unassigned", "pct_pnn_pvalb", "n_pnn_nonneuronal", "seconds", "warnings", "error")
            if c in df.columns]
    cols += [c for c in ("n_dapi_nuclei", "n_cells_excluded_dapi", "n_cells_in_suspect_regions", "n_cells_excluded_total", "n_dapi_only_blocks") if c in df.columns]
    print(df[cols].to_string(index=False))
    if "dapi_example_figures" in df.columns and df.dapi_example_figures.notna().any():
        print()
        print(figure_message([Path(f) for v in df.dapi_example_figures.dropna() for f in v.split(";")]))
    return 1 if "error" in df.columns and df.error.notna().any() else 0
