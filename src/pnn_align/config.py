"""Typed configuration, loaded from YAML. Unknown keys are errors (typos must not pass silently)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class PathsConfig:
    subject: str = ""
    # The three input templates (each needs {section}). Left out of the config, they default to the data/ folder,
    # relative to the folder you run the command from (see DEFAULT_INPUT_PATHS and data/README.md).
    aligned_tif: str = ""   # template with {section} (and optionally {subject})
    cell_info: str = ""     # template with {section}
    xenium_zip: str = ""    # template with {section}: spatialdata .zarr.zip (or an unzipped .zarr dir)
    out_dir: str = ""


DEFAULT_INPUT_PATHS = {
    "aligned_tif": "data/{subject}/aligned_images/section_{{section}}_aligned.tif",
    "cell_info": "data/{subject}/CELL_INFO/section_{{section}}_cell_mapp_with_pnn.csv",
    "xenium_zip": "data/{subject}/xenium/section_{{section}}.zarr.zip",
}


def _with_default_input_paths(p: PathsConfig) -> PathsConfig:
    """Fill input paths the config leaves out with the data/<subject>/ layout."""
    if not p.subject:
        return p
    fill = {k: t.format(subject=p.subject) for k, t in DEFAULT_INPUT_PATHS.items() if not getattr(p, k)}
    return replace(p, **fill) if fill else p


@dataclass(frozen=True)
class ChannelsConfig:
    dapi: int = 0   # histology DAPI channel in the aligned tif
    wfa: int = 1    # WFA channel in the aligned tif


@dataclass(frozen=True)
class NormalizeConfig:
    p_low: float = 1.0      # percentiles of the non-zero pixels, stretched to 0-255 (detector expects 8-bit)
    p_high: float = 99.8


@dataclass(frozen=True)
class DetectorConfig:
    repo: str = ""                                   # clone of ciampluca/counting_perineuronal_nets
    python: str = ""                                 # python of the env that runs it (torch 1.11, py3.8)
    run_dir: str = "pretrained/pnn_v2_fasterrcnn_640"  # relative to repo
    min_score: float = 0.0                           # keep everything; thresholds are applied later
    device: str = "cpu"
    batch_size: int = 1
    timeout_s: int = 7200


@dataclass(frozen=True)
class CallConfig:
    red_threshold: float = 0.5        # detector score >= this -> 'PNN_detector'
    promote_quantile: float = 0.25    # yellow promoted if ring ratio AND coverage >= this quantile of the section's reds
    min_reds: int = 20                # fewer reds than this -> no promotion (quantiles unreliable)
    cell_link_max_dist_px: float = 12.0   # centre the ring on the nearest cell if within this, else on the box centre
    smooth_sigma: float = 1.0
    ring_in: float = 7.0
    ring_out: float = 12.0
    bg_in: float = 16.0
    bg_out: float = 26.0
    n_sectors: int = 12
    sector_factor: float = 1.15


@dataclass(frozen=True)
class MatchConfig:
    label_level: str = "2"            # pyramid level of the Xenium labels that matches the aligned frame (~1/4 res)
    min_frame_contrast: float = 5.0   # DAPI inside / outside nuclei must exceed this, or the frame is wrong
    max_nucleus_dist_px: float = 6.0  # fallback: nearest nucleus within this of the box centre
    ambiguity_radius_px: int = 8
    candidate_radius_px: float = 20.0 # ring method considers nuclei with centroid within this of the box centre
    shell_in: float = 1.0
    shell_out: float = 6.0
    bg_in: float = 10.0
    bg_out: float = 18.0
    n_sectors: int = 12
    sector_factor: float = 1.15
    min_own_nucleus_px: int = 10
    min_ring_px: int = 20
    ring_override: bool = True        # ring choice overrides the box-centre choice when they differ
    net_offset_window_px: float = 20.0  # offset test: WFA signal within this distance of the matched nucleus edge
    net_offset_bg_in: float = 28.0      # background = median WFA 28-40 px from the nucleus edge
    net_offset_bg_out: float = 40.0
    net_offset_factor: float = 1.15     # signal = WFA above factor x background
    max_net_offset: float = 0.5         # normalised offset above this -> pnn_status 'flagged' (None / <=0 disables)
    ring_pick_fraction: float = 0.8   # rings scoring >= this fraction of the best ring are tied; the tied nucleus
                                      # nearest the box centre wins (1.0 = plain best ring score)


@dataclass(frozen=True)
class DapiConfig:
    """Histology-DAPI nucleus segmentation (Cellpose) and its agreement with the Xenium nuclei. Runs on every section."""
    enabled: bool = True
    python: str = ""                  # python of the Cellpose environment (scripts/setup_cellpose.sh); not needed if mask_path is set
    worker: str = ""                  # optional replacement for the built-in worker script (used by the tests)
    model: str = "cpsam_v2"           # Cellpose-SAM v2, the default model of the pinned Cellpose 4.2.1.1 (NOT the older "cpsam" file)
    diameter: float | None = None     # None = Cellpose default; a fixed diameter was slower with no gain on the pilot sections
    device: str = "cpu"               # 'cpu' or 'mps'/'cuda'. The Apple GPU backend crashed with the pinned torch, so cpu is the default
    batch_size: int = 8
    timeout_s: int = 14400
    mask_path: str = ""               # optional template with {section}: use these precomputed label tifs instead of running Cellpose
    p_low: float = 1.0                # DAPI is stretched to 0-1 between these percentiles of its non-zero pixels before Cellpose
    p_high: float = 99.8
    min_iou: float = 0.3              # a cell is kept (keep_dapi_iou) if one of its nuclei overlaps a DAPI nucleus at IoU >= this
    only_iou: float = 0.1             # a nucleus with best IoU below this has no counterpart in the other method ("only")
    block_px: int = 100               # regions: blocks of this size on a grid with step block_step_px
    block_step_px: int = 50
    region_min_nuclei: int = 10       # blocks with fewer nuclei (either method) are not judged
    region_only_fraction: float = 0.3  # a block is a DAPI-only region if at least this share of its DAPI nuclei have no Xenium nucleus
    region_min_only: int = 5          # ... and at least this many do
    warn_dapi_only_blocks: int = 20   # section warning when at least this many DAPI-only blocks
    example_seed: int = 0             # random choice of the example nuclei in the QC figure


@dataclass(frozen=True)
class QCConfig:
    tile_half_px: int = 40
    scale: int = 3
    cols: int = 10
    alpha_cell: float = 0.6
    alpha_nucleus: float = 0.45


@dataclass(frozen=True)
class Config:
    paths: PathsConfig = field(default_factory=PathsConfig)
    channels: ChannelsConfig = field(default_factory=ChannelsConfig)
    normalize: NormalizeConfig = field(default_factory=NormalizeConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    call: CallConfig = field(default_factory=CallConfig)
    match: MatchConfig = field(default_factory=MatchConfig)
    dapi: DapiConfig = field(default_factory=DapiConfig)
    qc: QCConfig = field(default_factory=QCConfig)

    def section_paths(self, section: int) -> dict[str, Path]:
        p = self.paths
        return {
            "aligned_tif": Path(p.aligned_tif.format(section=section, subject=p.subject)).expanduser(),
            "cell_info": Path(p.cell_info.format(section=section, subject=p.subject)).expanduser(),
            "xenium_zip": Path(p.xenium_zip.format(section=section, subject=p.subject)).expanduser(),
            "out": Path(p.out_dir).expanduser() / p.subject / f"section_{section}",
        }


def discover_sections(cfg: Config) -> list[int]:
    """Section numbers found on disk: every N for which the file named by `paths.aligned_tif` exists (e.g. section_N_aligned.tif)."""
    import re
    tpl = Path(cfg.paths.aligned_tif.format(section="\0", subject=cfg.paths.subject)).expanduser()
    if "\0" in str(tpl.parent):
        raise ConfigError("--sections all needs '{section}' in the file name of paths.aligned_tif, not in a folder name")
    rx = re.compile("^" + "(\\d+)".join(re.escape(part) for part in tpl.name.split("\0")) + "$")
    found = sorted({int(m.group(1)) for f in tpl.parent.glob("*") if (m := rx.match(f.name))}) if tpl.parent.is_dir() else []
    if not found:
        raise ConfigError(f"no section files found: nothing in {tpl.parent} matches {tpl.name.replace(chr(0), '<N>')}")
    return found


def _build(cls, data: dict[str, Any] | None, where: str):
    data = data or {}
    names = {f.name for f in fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ConfigError(f"unknown key(s) in '{where}': {sorted(unknown)} (valid: {sorted(names)})")
    kwargs = {f.name: data[f.name] for f in fields(cls) if f.name in data}
    return cls(**kwargs)


def load_config(path: str | Path, subject: str | None = None) -> Config:
    """Read the YAML config. `subject`, if given, replaces `paths.subject` (this is what --subject does)."""
    raw = yaml.safe_load(Path(path).read_text()) or {}
    sections = {"paths": PathsConfig, "channels": ChannelsConfig, "normalize": NormalizeConfig,
                "detector": DetectorConfig, "call": CallConfig, "match": MatchConfig, "dapi": DapiConfig, "qc": QCConfig}
    unknown = set(raw) - set(sections)
    if unknown:
        raise ConfigError(f"unknown top-level key(s): {sorted(unknown)} (valid: {sorted(sections)})")
    cfg = Config(**{k: _build(c, raw.get(k), k) for k, c in sections.items()})
    if subject:
        cfg = replace(cfg, paths=replace(cfg.paths, subject=str(subject)))
    cfg = replace(cfg, paths=_with_default_input_paths(cfg.paths))
    validate(cfg)
    return cfg


def validate(cfg: Config) -> None:
    p = cfg.paths
    for name in ("subject", "aligned_tif", "cell_info", "xenium_zip", "out_dir"):
        if not getattr(p, name):
            raise ConfigError(f"paths.{name} is required")
    for name in ("aligned_tif", "cell_info", "xenium_zip"):
        if "{section}" not in getattr(p, name):
            raise ConfigError(f"paths.{name} must contain '{{section}}'")
    n = cfg.normalize
    if not (0 <= n.p_low < n.p_high <= 100):
        raise ConfigError("normalize: need 0 <= p_low < p_high <= 100")
    c = cfg.call
    if not (0 <= c.promote_quantile <= 1):
        raise ConfigError("call.promote_quantile must be in [0, 1]")
    if not (c.ring_in < c.ring_out < c.bg_in < c.bg_out):
        raise ConfigError("call: need ring_in < ring_out < bg_in < bg_out")
    m = cfg.match
    if not (m.shell_in < m.shell_out < m.bg_in < m.bg_out):
        raise ConfigError("match: need shell_in < shell_out < bg_in < bg_out")
    if not (0 < m.ring_pick_fraction <= 1):
        raise ConfigError("match.ring_pick_fraction must be in (0, 1]")
    if not (m.net_offset_bg_in > m.net_offset_window_px and m.net_offset_bg_out > m.net_offset_bg_in):
        raise ConfigError("match: need net_offset_window_px < net_offset_bg_in < net_offset_bg_out")
    d = cfg.dapi
    if d.enabled and not d.mask_path and not d.python:
        raise ConfigError("dapi.python (the Cellpose environment) or dapi.mask_path is required when dapi.enabled is true; "
                          "set dapi.enabled: false to skip the DAPI step")
    if d.mask_path and "{section}" not in d.mask_path:
        raise ConfigError("dapi.mask_path must contain '{section}'")
    if not (0 < d.only_iou <= d.min_iou <= 1):
        raise ConfigError("dapi: need 0 < only_iou <= min_iou <= 1")
    if not (0 <= d.p_low < d.p_high <= 100):
        raise ConfigError("dapi: need 0 <= p_low < p_high <= 100")
    if d.block_px <= 0 or d.block_step_px <= 0 or d.block_step_px > d.block_px or d.block_px % d.block_step_px:
        raise ConfigError("dapi: need 0 < block_step_px <= block_px, with block_px a multiple of block_step_px")
    if not (0 < d.region_only_fraction <= 1):
        raise ConfigError("dapi.region_only_fraction must be in (0, 1]")
    if cfg.channels.dapi == cfg.channels.wfa:
        raise ConfigError("channels.dapi and channels.wfa must differ")


def stable_hash(*objs: Any) -> str:
    """Short, order-stable hash of config objects / plain data (used to decide if a step is up to date)."""
    def conv(o):
        if is_dataclass(o):
            return asdict(o)
        return o
    blob = json.dumps([conv(o) for o in objs], sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]
