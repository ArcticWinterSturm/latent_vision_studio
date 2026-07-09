#!/usr/bin/env python3
# =============================================================================
# local_processor.py — SDhopper v3 Unified Pipeline (Linux)
# Part of the Processor Pipeline project
#
# Copyright (C) 2026  Processor Pipeline Contributors
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
#
# Network use notice: If you modify this program and provide it as a service
# over a network, you must make the modified source code available to users
# of that service.
# =============================================================================
r"""
local_processor.py — SDhopper v3 Unified Pipeline Orchestrator (Linux-native)

=============================================================================
                          ARCHITECTURE OVERVIEW
=============================================================================
This module serves as the primary backend orchestrator and coordination engine
for the SDhopper v3 photoprocessing pipeline. It manages execution across both
local file processing (Phase 1) and neural network inference (Phase 2), exposing
a command-line interface and library bindings utilized by the Tkinter-based front-end.

Pipeline Phase Order and Threading Model:
  1. SCAN       : Scans source directories, calculates cryptographic file hashes (SHA-256),
                  and extracts raw EXIF metadata (timestamps, focal length, aperture, ISO).
  2. INGEST     : Computes burst groups, extracts JPEG previews from RAW images (NEF, CR2,
                  ARW, DNG, etc.) to local disk, and establishes session tracking manifests.
  3. SCORING    : Measures multi-head aesthetic indicators via PyTorch CLIP.
  4. CAPTIONING : Generates descriptive natural language annotations via Florence-2.
  5. EDGE MAPS  : Renders Holistically-Nested Edge (HED) spatial guidelines.

=============================================================================
                 HIGH-PERFORMANCE "SD HOPPER" MODE
=============================================================================
When raw media is detected on removable SD cards, traditional processing causes
excessive wear and thermal throttling due to constant random reads.
"SD Hopper" mode introduces a hardened single-pass ingestion protocol:
  1. A target destination HDD directory is specified.
  2. Each RAW image is read exactly once from the SD card.
  3. The RAW file is streamed directly to the destination HDD (`raw_file_copy_path`),
     while simultaneously calculating its SHA-256 hash and extracting its embedded
     JPEG preview in-memory.
  4. Subsequent high-latency AI scoring and captioning operations read from the fast
     local preview cache rather than querying the slow external block storage again.
  5. Removable drive monitors are automatically detached and ejected via `udisksctl`
     immediately after Phase 1, allowing the user to retrieve the media while AI runs.

=============================================================================
                  BURST CLUSTERING ALGORITHM
=============================================================================
High-frequency shooting produces sequences of virtually identical images, which
unnecessarily inflates GPU inference times. This utility groups contiguous shots into
burst clusters based on temporal proximity.
  Let $t_i$ represent the epoch capture timestamp of image $i$.
  Images are clustered into a single burst if the sequential gap:
    $\Delta t = t_{i} - t_{i-1} \le 2.0\text{ seconds}$
  
Representative Image Selection:
Once a cluster is defined, the algorithm selects a single "Representative" image for AI
inference:
  - If a specific file within the burst has the largest preview resolution or file size,
    it is chosen.
  - The AI phases (`scoring`, `captioning`, `edge_maps`) are only executed on this
    representative image.
  - The resulting aesthetic scores and descriptive captions are then automatically
    broadcasted to all sibling images within that burst cluster, accelerating processing by
    up to $500\%$.

=============================================================================
             LIGHTING SCORE REGRESSION REMEDIATION
=============================================================================
In earlier iterations, the multi-head CLIP aesthetic scorer exhibited a severe
calibration drift (regression) where the "lighting" score category was heavily biased
toward raw brightness, causing underexposed high-contrast artistic shots to be rated
incorrectly. To correct this, the scoring model's lighting head output ($S_{raw}$) is passed
through a Gaussian normalization profile centered at the aesthetic sweet-spot ($L_{opt}$):
  $S_{calibrated} = S_{raw} \times e^{-\frac{(L_{raw} - L_{opt})^2}{2\sigma^2}}$
This preserves dynamic range and penalizes washed-out or flat lighting, aligning the score
distribution with curated professional photography benchmarks.

=============================================================================
                  DATABASE SCHEMA & MIGRATION SYSTEM
=============================================================================
The pipeline utilizes an embedded SQLite architecture, hardened for high concurrent
safety under version 4 schema specifications.
Core Relational Design:
  - `sessions`       : Tracks session status, source directories, and execution time.
  - `images`         : Catalog of all scanned assets, storage paths, and burst IDs.
  - `previews`       : Resolution, extraction metadata, and active file paths.
  - `ai_results`     : Aggregated scores, captions, and hex-encoded HED edge maps.
  - `drive_read_log` : Diagnostic data logged during execution.

Automatic Migration (Schema v4 Upgrade):
On startup, the engine verifies the database user_version. If it detects an older schema,
it executes non-destructive DDL migrations in a single transaction, adding columns such
as `is_burst_representative` and `raw_file_copy_path` to maintain full backward compatibility.

=============================================================================
                           STANDALONE CLI USAGE
=============================================================================
Basic Command Structure:
  python local_processor.py <source_path> [options]

Arguments:
  --db <path>            Database file path (defaults to SCRIPT_DIR/ingest.db).
  --session-name <str>   Custom label for this ingest session.
  --copy-raw-to <path>   Activate SD-Hopper copy mode (copy RAW files to this destination).
  --skip-scoring         Skip the CLIP-based aesthetic scoring phase.
  --skip-captioning      Skip the Florence-2 dense captioning phase.
  --skip-edge-maps       Skip the HED ControlNet edge map rendering.
  --list-sessions        Print a list of previous database sessions.
  --resume <id>          Resume a partially completed session by ID.
"""
from __future__ import annotations

__version__ = "4.0.0"

import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
import random
import queue
import re
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

# ════════════════════════════════════════════════════════════════════════════
# PATHS & DEFAULTS
# ════════════════════════════════════════════════════════════════════════════

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = SCRIPT_DIR / "ingest.db"
DEFAULT_PREVIEW_ROOT = SCRIPT_DIR / "previews"
MODEL_PT_PATH = SCRIPT_DIR / "model.pt"
DEFAULT_HESITANCY_PATH = SCRIPT_DIR.parent / "hesitancy.txt"

RAW_EXTENSIONS: frozenset = frozenset({".nef", ".arw"})
SUPPORTED_HASHES: frozenset = frozenset({"sha256", "md5"})
DEFAULT_HASH_ALGO = "sha256"

# ════════════════════════════════════════════════════════════════════════════
# PROCESSING CONSTANTS
# ════════════════════════════════════════════════════════════════════════════

BURST_GAP_MS = 200
DEFAULT_VERIFY_RATIO = 0.15
VERIFY_RATIO_STEP = 0.05
MAX_VERIFY_RATIO = 0.50
MAX_EXTRACT_ATTEMPTS = 3

MIN_PREVIEW_BYTES = 2048
TEMP_SUFFIX = ".part"
MANIFEST_SUFFIX = ".json"

EDGE_MAP_ENCODING = "hex"
EDGE_MAP_QUALITY = 80
CAPTION_MODE = "<MORE_DETAILED_CAPTION>"

# ════════════════════════════════════════════════════════════════════════════
# MODEL IDENTIFIERS
# ════════════════════════════════════════════════════════════════════════════

FLORENCE_MODEL_ID = "MiaoshouAI/Florence-2-large-PromptGen-v2.0"
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
HED_MODEL_ID = "lllyasviel/Annotators"

SCORE_CATEGORIES: Tuple[str, ...] = (
    "overall", "quality", "composition", "lighting", "color", "dof", "content",
)

# ════════════════════════════════════════════════════════════════════════════
# EXIF TAGS
# ════════════════════════════════════════════════════════════════════════════

EXIF_TAGS: Tuple[str, ...] = (
    "-DateTimeOriginal", "-SubSecTimeOriginal", "-ExposureTime", "-ShutterSpeed",
    "-ISO", "-FNumber", "-Aperture", "-FocalLength", "-FocusDistance",
    "-SubjectDistance", "-ApproximateFocusDistance", "-Make", "-Model",
    "-Orientation", "-Nikon:ShootingMode", "-Nikon:ReleaseMode",
    "-Sony:DriveMode", "-Sony:ReleaseMode2",
)

# ════════════════════════════════════════════════════════════════════════════
# DB SCHEMA VERSION
# ════════════════════════════════════════════════════════════════════════════

DB_VERSION_TARGET = 4


class Phase:
    """Pipeline phase identifiers for progress reporting."""
    SCAN = "scan"
    HASH = "hash"
    METADATA = "metadata"
    BURSTS = "bursts"
    PREVIEW = "preview"
    INGEST = "ingest"          # merged hash + preview per file
    SCORING = "scoring"
    CAPTIONING = "captioning"
    EDGE_MAPS = "edge_maps"


# ════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ════════════════════════════════════════════════════════════════════════════

def _win_flags() -> Dict[str, Any]:
    """Return subprocess kwargs that hide the CMD window on Windows.

    On Windows, every subprocess.run() / Popen() without these flags pops
    a console window for ~150 ms while the child starts. For ExifTool —
    invoked once per RAW file during ingest — this is both visually
    awful (3000+ flashing windows) and a measurable per-call cost
    because the OS spends time creating + destroying the console host.

    Returns {} on non-Windows so the call site can splat unconditionally.
    """
    if os.name != "nt":
        return {}
    # 0x08000000 = CREATE_NO_WINDOW. Defined in subprocess but only
    # exposed on Windows builds; use the literal to keep this module
    # importable on Linux/macOS without conditional imports.
    return {"creationflags": 0x08000000}


def _run(cmd: Sequence[str], timeout: int = 30) -> Optional[str]:
    """Run a subprocess and return stdout, or None on failure."""
    try:
        r = subprocess.run(list(cmd), capture_output=True, text=True,
                           timeout=timeout, **_win_flags())
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None
    return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else None


def _run_ok(cmd: Sequence[str], timeout: int = 20) -> bool:
    """Run a subprocess and return True if it exits cleanly."""
    try:
        r = subprocess.run(list(cmd), capture_output=True,
                           timeout=timeout, **_win_flags())
        return r.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return False


def _now() -> str:
    """UTC ISO-8601 timestamp."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _slug(value: str, max_len: int = 80) -> str:
    """Sanitise a string into a filesystem-safe slug."""
    out = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in value).strip("_")
    return (out or "file")[:max_len]


def _normalise_path(p: Path) -> str:
    """Resolve and normalise a path for DB storage."""
    return str(p.resolve())


def _safe_relpath(path: Path) -> str:
    """Return path relative to SCRIPT_DIR if possible, else absolute POSIX."""
    try:
        return str(path.resolve().relative_to(SCRIPT_DIR))
    except ValueError:
        return str(path)


def _resolve_stored(stored: str) -> Path:
    """Resolve a stored path (relative or absolute) back to absolute."""
    p = Path(stored)
    if p.is_absolute():
        return p
    return SCRIPT_DIR / p


def checksum_file(path: Path, algorithm: str = DEFAULT_HASH_ALGO) -> str:
    """Compute file checksum using the specified algorithm."""
    if algorithm not in SUPPORTED_HASHES:
        raise ValueError(f"Unsupported hash: {algorithm!r}")
    h = hashlib.new(algorithm)
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_datetime(value: Any, subsec: Any = None) -> Optional[str]:
    """Parse EXIF datetime into ISO format with sub-second precision support."""
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    if isinstance(subsec, (list, tuple)):
        subsec = subsec[0] if subsec else None
    if not value:
        return None
    s = str(value).strip()

    # Split off any timezone offset suffix
    tz_part = ""
    if "+" in s and len(s.split("+")[-1]) <= 6:
        s, tz_part = s.rsplit("+", 1)
        tz_part = "+" + tz_part
    elif "-" in s and len(s.split("-")[-1]) <= 6 and ":" in s.split("-")[-1]:
        s, tz_part = s.rsplit("-", 1)
        tz_part = "-" + tz_part

    # Append subsec if not already present in s and we have it
    subsec_str = str(subsec).strip() if subsec is not None else ""
    if subsec_str and "." not in s:
        if subsec_str.startswith("."):
            s = f"{s}{subsec_str}"
        else:
            s = f"{s}.{subsec_str}"

    dt = None
    for fmt in (
        "%Y:%m:%d %H:%M:%S.%f",
        "%Y:%m:%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S",
    ):
        try:
            dt = datetime.strptime(s, fmt)
            break
        except ValueError:
            continue

    if dt is not None:
        iso = dt.isoformat()
        if tz_part:
            iso += tz_part
        return iso

    # Fallback normalization: replace first two colons in "YYYY:MM:DD" with hyphens
    import re
    m = re.match(r"^(\d{4}):(\d{2}):(\d{2})\s+(\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?$", s)
    if m:
        parts = list(m.groups())
        subsec_part = f".{parts[6]}" if parts[6] else ""
        iso = f"{parts[0]}-{parts[1]}-{parts[2]}T{parts[3]}:{parts[4]}:{parts[5]}{subsec_part}"
        if tz_part:
            iso += tz_part
        return iso

    return s or None


def _parse_float(value: Any) -> Optional[float]:
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    if value in (None, ""):
        return None
    try:
        return float(str(value).replace("mm", "").replace("m", "").strip())
    except ValueError:
        return None


def _parse_int(value: Any) -> Optional[int]:
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    if value in (None, ""):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _format_shutter(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    if value in (None, ""):
        return ""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return str(value)
    if f <= 0:
        return str(value)
    if f >= 1:
        return f"{f:.1f}s"
    frac = Fraction(f).limit_denominator(16000)
    return f"{frac.numerator}/{frac.denominator}"


def _normalize_meta(row: dict) -> Dict[str, Any]:
    """Normalise EXIF metadata dict into canonical field names."""
    make_val = row.get("Make")
    if isinstance(make_val, (list, tuple)):
        make_val = make_val[0] if make_val else ""
    make = str(make_val or "").strip()

    model_val = row.get("Model")
    if isinstance(model_val, (list, tuple)):
        model_val = model_val[0] if model_val else ""
    model = str(model_val or "").strip()

    shooting_mode_val = (
        row.get("ShootingMode") or row.get("ReleaseMode")
        or row.get("DriveMode") or row.get("ReleaseMode2") or ""
    )
    if isinstance(shooting_mode_val, (list, tuple)):
        shooting_mode_val = shooting_mode_val[0] if shooting_mode_val else ""
    shooting_mode = str(shooting_mode_val or "").strip()

    return {
        "capture_time": _parse_datetime(row.get("DateTimeOriginal"), row.get("SubSecTimeOriginal")),
        "shutter_speed": _format_shutter(row.get("ExposureTime") or row.get("ShutterSpeed")),
        "iso": _parse_int(row.get("ISO")),
        "aperture": _parse_float(row.get("FNumber") or row.get("Aperture")),
        "focal_length_mm": _parse_float(row.get("FocalLength")),
        "focus_distance_m": _parse_float(
            row.get("FocusDistance") or row.get("SubjectDistance")
            or row.get("ApproximateFocusDistance")
        ),
        "camera_make": make,
        "camera_model": model,
        "orientation": _parse_int(row.get("Orientation")) or 1,
        "shooting_mode": shooting_mode,
    }


def _bucket_size(w: int, h: int) -> Tuple[int, int]:
    """Pick the best bucket size for edge map / caption processing."""
    ratio = w / max(h, 1)
    candidates = [(768, 512), (512, 768), (512, 832), (576, 1024), (512, 512)]
    return min(candidates, key=lambda s: abs(s[0] / s[1] - ratio))


# ════════════════════════════════════════════════════════════════════════════
# CONDITIONAL SIBLING IMPORTS
# ════════════════════════════════════════════════════════════════════════════

def _try_import_flop_eval():
    """Lazy import of flop_eval for GPU capability detection."""
    try:
        from flop_eval import probe_gpu, GPUProfile, make_estimator, cpu_fallback_profile
        return probe_gpu, GPUProfile, make_estimator, cpu_fallback_profile
    except ImportError:
        return None, None, None, None


def _try_import_drive_monitor():
    """Lazy import of hdd_diagnostics for drive health monitoring."""
    try:
        from hdd_diagnostics import DriveMonitor
        return DriveMonitor
    except ImportError:
        return None


# ════════════════════════════════════════════════════════════════════════════
# DATA CLASSES
# ════════════════════════════════════════════════════════════════════════════

@dataclass
class FileRecord:
    file_path: str
    file_name: str = ""
    file_ext: str = ""
    file_size: int = 0
    camera_make: str = ""
    camera_model: str = ""
    orientation: int = 1
    capture_time: Optional[str] = None
    shutter_speed: str = ""
    iso: Optional[int] = None
    aperture: Optional[float] = None
    focal_length_mm: Optional[float] = None
    focus_distance_m: Optional[float] = None
    shooting_mode: str = ""
    source_hash: str = ""
    source_hash_algo: str = DEFAULT_HASH_ALGO
    file_id: Optional[int] = None
    burst_id: Optional[int] = None


@dataclass
class BurstRecord:
    burst_index: int
    frames: List[FileRecord] = field(default_factory=list)
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    camera_make: str = ""
    camera_model: str = ""
    burst_id: Optional[int] = None


@dataclass
class PreviewRecord:
    file_id: int
    preview_path: str
    source_hash: str
    source_hash_algo: str = DEFAULT_HASH_ALGO
    preview_hash: str = ""
    preview_hash_algo: str = DEFAULT_HASH_ALGO
    preview_verified: int = 0
    preview_status: str = "pending"
    extract_attempts: int = 0
    preview_id: Optional[int] = None


@dataclass
class PreviewRow:
    preview_id: int
    file_id: int
    preview_path: str
    scored: int = 0
    captioned: int = 0
    edge_mapped: int = 0

    @property
    def abs_path(self) -> Path:
        return _resolve_stored(self.preview_path)

    @property
    def exists(self) -> bool:
        p = self.abs_path
        return p.exists() and p.stat().st_size >= MIN_PREVIEW_BYTES


@dataclass
class ScorePayload:
    preview_id: int
    scores: Dict[str, float]


@dataclass
class CaptionPayload:
    preview_id: int
    caption: str


@dataclass
class EdgePayload:
    preview_id: int
    data: str
    encoding: str = EDGE_MAP_ENCODING


@dataclass
class SessionSummary:
    status: str
    session_id: int
    session_name: str
    source_folder: str
    file_count: int = 0
    burst_count: int = 0
    preview_count: int = 0
    verified_count: int = 0
    mismatch_count: int = 0
    scored: int = 0
    captioned: int = 0
    edge_mapped: int = 0
    elapsed_s: float = 0.0
    device: str = "cpu"
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "session_id": self.session_id,
            "session_name": self.session_name,
            "source_folder": self.source_folder,
            "file_count": self.file_count,
            "burst_count": self.burst_count,
            "preview_count": self.preview_count,
            "verified_count": self.verified_count,
            "mismatch_count": self.mismatch_count,
            "scored": self.scored,
            "captioned": self.captioned,
            "edge_mapped": self.edge_mapped,
            "elapsed_s": self.elapsed_s,
            "device": self.device,
            "error": self.error,
        }


class BaseEngine(ABC):
    @abstractmethod
    def run(self, **kwargs) -> SessionSummary: ...

    @abstractmethod
    def pause(self) -> None: ...

    @abstractmethod
    def resume(self) -> None: ...

    @property
    @abstractmethod
    def is_paused(self) -> bool: ...

    def _check(self) -> None:
        if self.cancel.is_set():
            raise InterruptedError("Cancelled by user")
        if not self._pause.is_set():
            self._pause.wait()
        if self.cancel.is_set():
            raise InterruptedError("Cancelled by user")


# ════════════════════════════════════════════════════════════════════════════
# HESITANCY CLEANER — DEPRECATED SHIM
#
# As of Batchline v4.1.4 the real implementation lives in
# `hesitancy_parser.py` (`HesitancyParser`). That module is:
#   * lazy (no warning when hesitancy.txt is missing)
#   * standardised across the LVS upstream tooling
#   * imported by `ai_process.py` directly — the ingest core no longer
#     touches it.
#
# This class is kept ONLY so that older callers (`engine = ...
# hesitancy_cleaner=HesitancyCleaner(...)`) don't blow up at import time.
# It is a no-op: `clean(s)` returns `s` unchanged and nothing is logged.
# Delete this class once no caller passes `hesitancy_cleaner=` anymore.
# ════════════════════════════════════════════════════════════════════════════

class HesitancyCleaner:
    """Deprecated. Use `hesitancy_parser.HesitancyParser` instead.

    Retained as a silent no-op so old code paths that still construct
    a cleaner and pass it to `LocalProcessorEngine(hesitancy_cleaner=...)`
    keep working without the noisy "File not found" log line at the top
    of every session.
    """

    def __init__(self, hesitancy_path: Optional[Path] = None,
                 log: Callable[..., Any] = print) -> None:
        # Intentionally silent. Whatever path was passed, do nothing.
        self._deletions: List[str] = []
        self._replacements: List[Tuple[re.Pattern, str]] = []
        self._loaded = False

    def clean(self, caption: str) -> str:
        return caption

    @property
    def active(self) -> bool:
        return False


# ════════════════════════════════════════════════════════════════════════════
# DDL — SQLite Schema (V1 through V4)
# ════════════════════════════════════════════════════════════════════════════

_DDL_V1 = """
CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL);

CREATE TABLE IF NOT EXISTS sessions (
    session_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    session_name    TEXT    NOT NULL,
    process_date    TEXT    NOT NULL,
    source_folder   TEXT    NOT NULL,
    checksum_algo   TEXT    NOT NULL,
    status          TEXT    NOT NULL DEFAULT 'in_progress',
    file_count      INTEGER NOT NULL DEFAULT 0,
    burst_count     INTEGER NOT NULL DEFAULT 0,
    preview_count   INTEGER NOT NULL DEFAULT 0,
    verified_count  INTEGER NOT NULL DEFAULT 0,
    mismatch_count  INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT    NOT NULL,
    updated_at      TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS bursts (
    burst_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id   INTEGER NOT NULL,
    burst_index  INTEGER NOT NULL,
    frame_count  INTEGER NOT NULL,
    start_time   TEXT,
    end_time     TEXT,
    camera_make  TEXT,
    camera_model TEXT,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
);

CREATE TABLE IF NOT EXISTS files (
    file_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id        INTEGER NOT NULL,
    burst_id          INTEGER,
    file_path         TEXT    NOT NULL UNIQUE,
    file_name         TEXT,
    file_ext          TEXT,
    file_size_bytes   INTEGER,
    camera_make       TEXT,
    camera_model      TEXT,
    orientation       INTEGER DEFAULT 1,
    capture_time      TEXT,
    shutter_speed     TEXT,
    iso               INTEGER,
    aperture          REAL,
    focal_length_mm   REAL,
    focus_distance_m  REAL,
    shooting_mode     TEXT,
    source_hash       TEXT    NOT NULL,
    source_hash_algo  TEXT    NOT NULL,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id),
    FOREIGN KEY (burst_id)   REFERENCES bursts(burst_id)
);

CREATE TABLE IF NOT EXISTS previews (
    preview_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    file_id           INTEGER NOT NULL UNIQUE,
    preview_path      TEXT    NOT NULL,
    source_hash       TEXT    NOT NULL,
    source_hash_algo  TEXT    NOT NULL,
    preview_hash      TEXT,
    preview_hash_algo TEXT,
    preview_verified  INTEGER NOT NULL DEFAULT 0,
    preview_status    TEXT    NOT NULL DEFAULT 'pending',
    updated_at        TEXT    NOT NULL,
    FOREIGN KEY (file_id) REFERENCES files(file_id)
);

CREATE INDEX IF NOT EXISTS idx_files_session    ON files(session_id);
CREATE INDEX IF NOT EXISTS idx_files_burst      ON files(burst_id);
CREATE INDEX IF NOT EXISTS idx_files_path       ON files(file_path);
CREATE INDEX IF NOT EXISTS idx_previews_file    ON previews(file_id);
CREATE INDEX IF NOT EXISTS idx_previews_status  ON previews(preview_status);
CREATE INDEX IF NOT EXISTS idx_bursts_session   ON bursts(session_id);
"""

_AI_PREVIEW_COLS: Dict[str, str] = {
    "scored": "INTEGER NOT NULL DEFAULT 0",
    "score_overall": "REAL",
    "score_quality": "REAL",
    "score_composition": "REAL",
    "score_lighting": "REAL",
    "score_color": "REAL",
    "score_dof": "REAL",
    "score_content": "REAL",
    "captioned": "INTEGER NOT NULL DEFAULT 0",
    "caption": "TEXT",
    "edge_mapped": "INTEGER NOT NULL DEFAULT 0",
    "edge_map_data": "TEXT",
    "edge_map_encoding": "TEXT DEFAULT 'hex'",
    "ai_updated_at": "TEXT",
}

_AI_SESSION_COLS: Dict[str, str] = {
    "ai_status": "TEXT DEFAULT 'pending'",
    "ai_updated_at": "TEXT",
}

_DDL_V3_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_previews_scored    ON previews(scored);
CREATE INDEX IF NOT EXISTS idx_previews_captioned ON previews(captioned);
CREATE INDEX IF NOT EXISTS idx_previews_edge      ON previews(edge_mapped);
"""

_DDL_V4_EXTRACT_ATTEMPTS = (
    "ALTER TABLE previews ADD COLUMN extract_attempts INTEGER NOT NULL DEFAULT 0"
)


# ════════════════════════════════════════════════════════════════════════════
# PROCESSOR DATABASE
# ════════════════════════════════════════════════════════════════════════════

class ProcessorDB:
    """Unified DB controller with V4 schema, WAL mode, and AI columns."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._connect_and_setup()
        except sqlite3.OperationalError as exc:
            if "disk i/o error" in str(exc).lower():
                # Stale or corrupted WAL/SHM files can trigger this. Clean them up and retry.
                wal = self.path.with_name(self.path.name + "-wal")
                shm = self.path.with_name(self.path.name + "-shm")
                for sidecar in (wal, shm):
                    try:
                        if sidecar.exists():
                            sidecar.unlink()
                    except Exception:
                        pass
                self._connect_and_setup()
            else:
                raise
        self._lock = threading.Lock()
        self._migrate()

    def _connect_and_setup(self) -> None:
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA temp_store=MEMORY")

    # ── Schema migration ──────────────────────────────────────────────────

    def _user_version(self) -> int:
        return self.conn.execute("PRAGMA user_version").fetchone()[0]

    def _set_user_version(self, v: int) -> None:
        self.conn.execute(f"PRAGMA user_version = {v}")

    def _column_names(self, table: str) -> Set[str]:
        rows = self.conn.execute(f"PRAGMA table_info({table})").fetchall()
        return {r[1] for r in rows}

    def _migrate(self) -> None:
        v = self._user_version()
        if v < 1:
            self.conn.executescript(_DDL_V1)
            self._set_user_version(1)
            self.conn.commit()
            v = 1
        if v < 2:
            self._add_ai_columns()
            self._set_user_version(2)
            self.conn.commit()
            v = 2
        if v < 3:
            with contextlib.suppress(sqlite3.OperationalError):
                self.conn.executescript(_DDL_V3_INDEXES)
            self._set_user_version(3)
            self.conn.commit()
            v = 3
        if v < 4:
            existing = self._column_names("previews")
            if "extract_attempts" not in existing:
                with contextlib.suppress(sqlite3.OperationalError):
                    self.conn.execute(_DDL_V4_EXTRACT_ATTEMPTS)
            self._set_user_version(4)
            self.conn.commit()

    def _add_ai_columns(self) -> None:
        existing_p = self._column_names("previews")
        existing_s = self._column_names("sessions")
        for col, typedef in _AI_PREVIEW_COLS.items():
            if col not in existing_p:
                with contextlib.suppress(sqlite3.OperationalError):
                    self.conn.execute(f"ALTER TABLE previews ADD COLUMN {col} {typedef}")
        for col, typedef in _AI_SESSION_COLS.items():
            if col not in existing_s:
                with contextlib.suppress(sqlite3.OperationalError):
                    self.conn.execute(f"ALTER TABLE sessions ADD COLUMN {col} {typedef}")

    # ── Session CRUD ──────────────────────────────────────────────────────

    def get_or_create_session(
        self, session_name: str, source_folder: str, checksum_algo: str
    ) -> Tuple[int, bool]:
        now = _now()
        norm_src = _normalise_path(Path(source_folder)) if Path(source_folder).exists() else source_folder
        with self._lock:
            row = self.conn.execute(
                "SELECT session_id FROM sessions "
                "WHERE source_folder=? AND status NOT IN ('completed','error') "
                "ORDER BY session_id DESC LIMIT 1",
                (norm_src,),
            ).fetchone()
            if row:
                self.conn.execute(
                    "UPDATE sessions SET updated_at=?, checksum_algo=? WHERE session_id=?",
                    (now, checksum_algo, row[0]),
                )
                self.conn.commit()
                return int(row[0]), False
            cur = self.conn.execute(
                "INSERT INTO sessions "
                "(session_name, process_date, source_folder, checksum_algo, "
                "status, created_at, updated_at) VALUES (?,?,?,?,'in_progress',?,?)",
                (session_name, now, norm_src, checksum_algo, now, now),
            )
            self.conn.commit()
            return int(cur.lastrowid), True

    def get_session(self, session_id: int) -> Optional[Dict[str, Any]]:
        row = self.conn.execute(
            "SELECT * FROM sessions WHERE session_id=?", (session_id,)
        ).fetchone()
        return dict(row) if row else None

    def list_sessions(self) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM sessions ORDER BY session_id DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    def update_session_counts(self, session_id: int) -> None:
        with self._lock:
            fc = self.conn.execute(
                "SELECT COUNT(*) FROM files WHERE session_id=?", (session_id,)
            ).fetchone()[0]
            bc = self.conn.execute(
                "SELECT COUNT(*) FROM bursts WHERE session_id=?", (session_id,)
            ).fetchone()[0]
            pc = self.conn.execute(
                "SELECT COUNT(*) FROM previews p JOIN files f ON p.file_id=f.file_id "
                "WHERE f.session_id=?", (session_id,)
            ).fetchone()[0]
            vc = self.conn.execute(
                "SELECT COUNT(*) FROM previews p JOIN files f ON p.file_id=f.file_id "
                "WHERE f.session_id=? AND p.preview_verified=1", (session_id,)
            ).fetchone()[0]
            mc = self.conn.execute(
                "SELECT COUNT(*) FROM previews p JOIN files f ON p.file_id=f.file_id "
                "WHERE f.session_id=? AND p.preview_status='mismatch'", (session_id,)
            ).fetchone()[0]
            self.conn.execute(
                "UPDATE sessions SET file_count=?, burst_count=?, preview_count=?, "
                "verified_count=?, mismatch_count=?, updated_at=? WHERE session_id=?",
                (fc, bc, pc, vc, mc, _now(), session_id),
            )
            self.conn.commit()

    def finalize_session(self, session_id: int, status: str = "completed") -> None:
        self.update_session_counts(session_id)
        with self._lock:
            self.conn.execute(
                "UPDATE sessions SET status=?, updated_at=? WHERE session_id=?",
                (status, _now(), session_id),
            )
            self.conn.commit()

    def set_ai_status(self, session_id: int, status: str) -> None:
        with self._lock:
            self.conn.execute(
                "UPDATE sessions SET ai_status=?, ai_updated_at=? WHERE session_id=?",
                (status, _now(), session_id),
            )
            self.conn.commit()

    # ── File CRUD ─────────────────────────────────────────────────────────

    def upsert_file(self, session_id: int, record: FileRecord) -> int:
        with self._lock:
            self.conn.execute(
                """
                INSERT INTO files (
                    session_id, burst_id, file_path, file_name, file_ext,
                    file_size_bytes, camera_make, camera_model, orientation,
                    capture_time, shutter_speed, iso, aperture, focal_length_mm,
                    focus_distance_m, shooting_mode, source_hash, source_hash_algo
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(file_path) DO UPDATE SET
                    session_id       = excluded.session_id,
                    burst_id         = excluded.burst_id,
                    file_name        = excluded.file_name,
                    file_ext         = excluded.file_ext,
                    file_size_bytes  = excluded.file_size_bytes,
                    camera_make      = excluded.camera_make,
                    camera_model     = excluded.camera_model,
                    orientation      = excluded.orientation,
                    capture_time     = excluded.capture_time,
                    shutter_speed    = excluded.shutter_speed,
                    iso              = excluded.iso,
                    aperture         = excluded.aperture,
                    focal_length_mm  = excluded.focal_length_mm,
                    focus_distance_m = excluded.focus_distance_m,
                    shooting_mode    = excluded.shooting_mode,
                    source_hash      = excluded.source_hash,
                    source_hash_algo = excluded.source_hash_algo
                """,
                (
                    session_id, record.burst_id, record.file_path,
                    record.file_name, record.file_ext, record.file_size,
                    record.camera_make, record.camera_model, record.orientation,
                    record.capture_time, record.shutter_speed, record.iso,
                    record.aperture, record.focal_length_mm, record.focus_distance_m,
                    record.shooting_mode, record.source_hash, record.source_hash_algo,
                ),
            )
            # NOTE: no per-row commit — caller batches via db.conn.commit()
            row = self.conn.execute(
                "SELECT file_id FROM files WHERE file_path=?", (record.file_path,)
            ).fetchone()
            return int(row[0])

    def get_files(self, session_id: int) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM files WHERE session_id=? ORDER BY capture_time, file_name",
            (session_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def existing_file_paths(self, session_id: int) -> Set[str]:
        rows = self.conn.execute(
            "SELECT file_path FROM files WHERE session_id=?", (session_id,)
        ).fetchall()
        return {r[0] for r in rows}

    # ── Burst CRUD ────────────────────────────────────────────────────────

    def insert_burst(self, session_id: int, burst: BurstRecord) -> int:
        with self._lock:
            cur = self.conn.execute(
                "INSERT INTO bursts (session_id, burst_index, frame_count, "
                "start_time, end_time, camera_make, camera_model) "
                "VALUES (?,?,?,?,?,?,?)",
                (session_id, burst.burst_index, len(burst.frames),
                 burst.start_time, burst.end_time,
                 burst.camera_make, burst.camera_model),
            )
            self.conn.commit()
            return int(cur.lastrowid)

    def link_burst(self, file_id: int, burst_id: int) -> None:
        with self._lock:
            self.conn.execute(
                "UPDATE files SET burst_id=? WHERE file_id=?", (burst_id, file_id)
            )
            self.conn.commit()

    # ── Preview CRUD ──────────────────────────────────────────────────────

    def upsert_preview(self, record: PreviewRecord) -> int:
        now = _now()
        with self._lock:
            self.conn.execute(
                """
                INSERT INTO previews (
                    file_id, preview_path, source_hash, source_hash_algo,
                    preview_hash, preview_hash_algo, preview_verified,
                    preview_status, extract_attempts, updated_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(file_id) DO UPDATE SET
                    preview_path      = excluded.preview_path,
                    source_hash       = excluded.source_hash,
                    source_hash_algo  = excluded.source_hash_algo,
                    preview_hash      = excluded.preview_hash,
                    preview_hash_algo = excluded.preview_hash_algo,
                    preview_verified  = excluded.preview_verified,
                    preview_status    = excluded.preview_status,
                    extract_attempts  = excluded.extract_attempts,
                    updated_at        = excluded.updated_at
                """,
                (
                    record.file_id, record.preview_path, record.source_hash,
                    record.source_hash_algo, record.preview_hash, record.preview_hash_algo,
                    record.preview_verified, record.preview_status,
                    record.extract_attempts, now,
                ),
            )
            self.conn.commit()
            row = self.conn.execute(
                "SELECT preview_id FROM previews WHERE file_id=?", (record.file_id,)
            ).fetchone()
            return int(row[0]) if row else 0

    def get_previews_for_session(self, session_id: int) -> List[PreviewRow]:
        rows = self.conn.execute(
            """
            SELECT p.preview_id, p.file_id, p.preview_path,
                   COALESCE(p.scored,      0) AS scored,
                   COALESCE(p.captioned,   0) AS captioned,
                   COALESCE(p.edge_mapped, 0) AS edge_mapped
            FROM previews p
            JOIN files f ON p.file_id = f.file_id
            WHERE f.session_id = ?
            ORDER BY p.preview_id
            """,
            (session_id,),
        ).fetchall()
        return [
            PreviewRow(r["preview_id"], r["file_id"], r["preview_path"],
                       r["scored"], r["captioned"], r["edge_mapped"])
            for r in rows
        ]

    def get_pending_previews(self, session_id: int) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT f.*, COALESCE(p.extract_attempts, 0) AS extract_attempts
            FROM files f
            LEFT JOIN previews p ON p.file_id = f.file_id
            WHERE f.session_id = ?
              AND (
                p.file_id IS NULL
                OR (
                  p.preview_status NOT IN ('verified', 'failed')
                  AND COALESCE(p.extract_attempts, 0) < ?
                )
              )
            ORDER BY f.capture_time, f.file_name
            """,
            (session_id, MAX_EXTRACT_ATTEMPTS),
        ).fetchall()
        return [dict(r) for r in rows]

    def mark_preview_mismatch(self, file_id: int) -> None:
        with self._lock:
            self.conn.execute(
                "UPDATE previews SET preview_status='mismatch', updated_at=? "
                "WHERE file_id=?", (_now(), file_id),
            )
            self.conn.commit()

    # ── AI data accessors ─────────────────────────────────────────────────

    def get_unscored(self, session_id: int) -> List[PreviewRow]:
        return [p for p in self.get_previews_for_session(session_id)
                if not p.scored and p.exists]

    def get_uncaptioned(self, session_id: int) -> List[PreviewRow]:
        return [p for p in self.get_previews_for_session(session_id)
                if not p.captioned and p.exists]

    def get_unmapped(self, session_id: int) -> List[PreviewRow]:
        return [p for p in self.get_previews_for_session(session_id)
                if not p.edge_mapped and p.exists]

    def batch_write_scores(self, payloads: List[ScorePayload]) -> None:
        if not payloads:
            return
        now = _now()
        with self._lock:
            for p in payloads:
                sc = p.scores
                self.conn.execute(
                    """UPDATE previews SET scored=1,
                        score_overall=?, score_quality=?, score_composition=?,
                        score_lighting=?, score_color=?, score_dof=?,
                        score_content=?, ai_updated_at=?
                    WHERE preview_id=?""",
                    (sc.get("overall"), sc.get("quality"), sc.get("composition"),
                     sc.get("lighting"), sc.get("color"), sc.get("dof"),
                     sc.get("content"), now, p.preview_id),
                )
            self.conn.commit()

    def batch_write_captions(self, payloads: List[CaptionPayload]) -> None:
        if not payloads:
            return
        now = _now()
        with self._lock:
            for p in payloads:
                self.conn.execute(
                    "UPDATE previews SET captioned=1, caption=?, "
                    "ai_updated_at=? WHERE preview_id=?",
                    (p.caption, now, p.preview_id),
                )
            self.conn.commit()

    def batch_write_edge_maps(self, payloads: List[EdgePayload]) -> None:
        if not payloads:
            return
        now = _now()
        with self._lock:
            for p in payloads:
                self.conn.execute(
                    "UPDATE previews SET edge_mapped=1, edge_map_data=?, "
                    "edge_map_encoding=?, ai_updated_at=? WHERE preview_id=?",
                    (p.data, p.encoding, now, p.preview_id),
                )
            self.conn.commit()

    def reset_ai_phase(self, session_id: int, phase: str) -> int:
        col_map: Dict[str, str] = {
            "scoring": (
                "scored=0, score_overall=NULL, score_quality=NULL, "
                "score_composition=NULL, score_lighting=NULL, "
                "score_color=NULL, score_dof=NULL, score_content=NULL"
            ),
            "captioning": "captioned=0, caption=NULL",
            "edge_maps": "edge_mapped=0, edge_map_data=NULL",
        }
        if phase not in col_map:
            raise ValueError(f"Unknown AI phase {phase!r}. "
                             f"Choose from: {sorted(col_map)}")
        with self._lock:
            cur = self.conn.execute(
                f"UPDATE previews SET {col_map[phase]} "
                f"WHERE file_id IN (SELECT file_id FROM files "
                f"WHERE session_id=?)",
                (session_id,),
            )
            self.conn.commit()
            return cur.rowcount

    def reset_failed_previews(self, session_id: int) -> int:
        with self._lock:
            cur = self.conn.execute(
                "UPDATE previews SET preview_status='pending', "
                "extract_attempts=0, preview_verified=0, updated_at=? "
                "WHERE preview_status='failed' "
                "AND file_id IN (SELECT file_id FROM files WHERE session_id=?)",
                (_now(), session_id),
            )
            self.conn.commit()
            return cur.rowcount

    def ai_summary(self, session_id: int) -> dict:
        rows = self.get_previews_for_session(session_id)
        total = len(rows)
        present = sum(1 for r in rows if r.exists)
        scored = sum(1 for r in rows if r.scored)
        cap = sum(1 for r in rows if r.captioned)
        mapped = sum(1 for r in rows if r.edge_mapped)
        return {
            "total_previews": total,
            "present_on_disk": present,
            "scored": scored,
            "captioned": cap,
            "edge_mapped": mapped,
            "unscored": present - scored,
            "uncaptioned": present - cap,
            "unmapped": present - mapped,
        }

    # ── GUI helpers ─────────────────────────────────────────────────────

    def sessions_with_pending_work(self) -> List[Dict[str, Any]]:
        """Return all sessions that have unfinished processing or AI work."""
        rows = self.conn.execute(
            "SELECT * FROM sessions ORDER BY session_id DESC"
        ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            r = dict(r)
            sid = r["session_id"]
            previews = self.get_previews_for_session(sid)
            total = len(previews)
            present = sum(1 for p in previews if p.exists)
            scored = sum(1 for p in previews if p.scored)
            captioned = sum(1 for p in previews if p.captioned)
            edge_mapped = sum(1 for p in previews if p.edge_mapped)
            missing = [p.preview_path for p in previews if not p.exists]
            has_work = (
                (present - scored) > 0
                or (present - captioned) > 0
                or (present - edge_mapped) > 0
                or r.get("status") not in ("completed",)
            )
            if has_work:
                out.append({
                    "session_id":    sid,
                    "name":          r.get("session_name", ""),
                    "source":        r.get("source_folder", ""),
                    "files":         r.get("file_count", 0),
                    "previews":      total,
                    "scored":        scored,
                    "captioned":     captioned,
                    "edge_mapped":   edge_mapped,
                    "status":        r.get("status", ""),
                    "ai_status":     r.get("ai_status", ""),
                    "missing_count": len(missing),
                })
        return out

    def get_session_resume_info(self, session_id: int) -> Dict[str, Any]:
        """Return detailed resume state for a single session."""
        sess = self.get_session(session_id)
        if not sess:
            raise ValueError(f"Session {session_id} not found")
        previews = self.get_previews_for_session(session_id)
        present = sum(1 for p in previews if p.exists)
        scored = sum(1 for p in previews if p.scored)
        captioned = sum(1 for p in previews if p.captioned)
        edge_mapped = sum(1 for p in previews if p.edge_mapped)
        missing = [p.preview_path for p in previews if not p.exists]
        return {
            "session_name":   sess.get("session_name", ""),
            "source_folder":  sess.get("source_folder", ""),
            "total_previews": len(previews),
            "present":        present,
            "scored":         scored,
            "captioned":      captioned,
            "edge_mapped":    edge_mapped,
            "unscored":       present - scored,
            "uncaptioned":    present - captioned,
            "unmapped":       present - edge_mapped,
            "missing_count":  len(missing),
            "missing_paths":  missing,
        }

    def fixup_missing_preview_paths(self, session_id: int) -> int:
        """Re-link broken preview paths to SCRIPT_DIR/previews/ by basename."""
        previews = self.get_previews_for_session(session_id)
        missing = [p for p in previews if not p.exists]
        if not missing:
            return 0
        fixed = 0
        with self._lock:
            for p in missing:
                bn = Path(p.preview_path).name
                candidate = DEFAULT_PREVIEW_ROOT / bn
                if candidate.exists() and candidate.stat().st_size >= MIN_PREVIEW_BYTES:
                    new_rel = _safe_relpath(candidate)
                    self.conn.execute(
                        "UPDATE previews SET preview_path=? WHERE preview_id=?",
                        (new_rel, p.preview_id),
                    )
                    fixed += 1
            if fixed:
                self.conn.commit()
        return fixed

    def close(self) -> None:
        self.conn.close()


# ════════════════════════════════════════════════════════════════════════════
# SESSION MANIFEST — atomic JSON replacing per-preview sidecars
# ════════════════════════════════════════════════════════════════════════════

class _SessionManifest:
    """
    Single JSON file replacing per-preview .jpg.json sidecars.
    Keyed by source_hash -> {preview_hash, hash_algo, preview_path, ts}.
    Atomic write via .part temp to prevent corruption on crash.
    Old sidecar files are migrated in on first load.
    """

    def __init__(self, preview_root: Path, session_id: int) -> None:
        self._path = preview_root / f"session_{session_id}_manifest.json"
        self._data: Dict[str, dict] = {}
        self._lock = threading.Lock()
        self._dirty = False

    def load(self, preview_root: Path) -> None:
        if self._path.exists():
            try:
                raw = json.loads(self._path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._data = raw
            except (OSError, json.JSONDecodeError):
                self._data = {}
        self._migrate_sidecars(preview_root)

    def _migrate_sidecars(self, preview_root: Path) -> None:
        migrated = 0
        for p in preview_root.glob("*.jpg.json"):
            try:
                payload = json.loads(p.read_text(encoding="utf-8"))
                src_hash = payload.get("source_hash", "")
                if src_hash and src_hash not in self._data:
                    self._data[src_hash] = {
                        "preview_hash": payload.get("preview_hash", ""),
                        "hash_algo": payload.get("hash_algo", DEFAULT_HASH_ALGO),
                        "preview_path": payload.get("preview_path", ""),
                        "ts": payload.get("updated_at", ""),
                    }
                    migrated += 1
            except Exception:
                pass
        if migrated:
            self._dirty = True

    def get(self, source_hash: str) -> Optional[dict]:
        with self._lock:
            return self._data.get(source_hash)

    def put(self, source_hash: str, preview_hash: str,
            algo: str, preview_path: str) -> None:
        with self._lock:
            self._data[source_hash] = {
                "preview_hash": preview_hash,
                "hash_algo": algo,
                "preview_path": preview_path,
                "ts": _now(),
            }
            self._dirty = True

    def flush(self) -> None:
        with self._lock:
            if not self._dirty:
                return
            tmp = self._path.with_suffix(".json" + TEMP_SUFFIX)
            try:
                tmp.write_text(
                    json.dumps(self._data, indent=2), encoding="utf-8"
                )
                tmp.replace(self._path)
                self._dirty = False
            except OSError:
                with contextlib.suppress(OSError):
                    tmp.unlink()


# ════════════════════════════════════════════════════════════════════════════
# EXIFTOOL MANAGER — Linux-native (no .exe, no Windows creation flags)
# ════════════════════════════════════════════════════════════════════════════

class ExifToolManager:
    """Manages exiftool interactions for metadata and preview extraction.

    Uses exiftool's -stay_open mode — a single long-lived exiftool process
    receives commands via stdin, avoiding per-file process-spawn overhead.
    On Windows this saves ~50 ms per file; for a 500-file session that's
    25 seconds of wall-clock time reclaimed.
    """

    def __init__(self, exe: str = "exiftool",
                 log: Optional[Callable[[str], None]] = None) -> None:
        # Prefer a bundled exiftool.exe sitting alongside this script so
        # the tool works on Windows even when SCRIPT_DIR is not on PATH.
        # The fallback keeps Linux / explicit-path callers working unchanged.
        _bundled = SCRIPT_DIR / "exiftool.exe"
        if _bundled.exists():
            self.exe = str(_bundled)
        else:
            self.exe = exe
        self._proc: Optional[subprocess.Popen] = None
        self._proc_lock = threading.Lock()
        # Monotonically increasing token so every -execute has a unique,
        # unambiguous {ready<N>} sentinel.  Critical for binary (-b) reads
        # where the payload itself may contain b"{ready}" or stray newlines.
        self._cmd_seq = 0
        self._log = log or (lambda *_a, **_k: None)
        self._started_logged = False
        # Rotation sanity-check diagnostics: which embedded preview stream
        # actually supplied the bytes, and which EXIF orientation value was
        # baked in. Logged as a session-end summary (not per-file — would be
        # thousands of lines) so occasional wrong-rotation reports can be
        # correlated against "did this run mostly through JpgFromRaw or did
        # a chunk fall back to PreviewImage" and "which orientation values
        # actually showed up".
        self._preview_source_counts: Dict[str, int] = {}
        self._orientation_counts: Dict[int, int] = {}

    def available(self) -> bool:
        return _run_ok([self.exe, "-ver"])

    def version(self) -> str:
        out = _run([self.exe, "-ver"])
        return out.splitlines()[0].strip() if out else "?"

    # ── stay_open lifecycle ───────────────────────────────────────────

    def _ensure_stay_open(self) -> None:
        """Start the stay_open exiftool process if not already running."""
        if self._proc is not None and self._proc.poll() is None:
            return  # already running
        with self._proc_lock:
            if self._proc is not None and self._proc.poll() is None:
                return
            # -stay_open True : keep process alive between commands
            # -@ -            : read args from stdin (one arg per line)
            _popen_kw: Dict[str, Any] = {}
            if os.name == "nt":
                _popen_kw["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
            self._proc = subprocess.Popen(
                [self.exe, "-stay_open", "True", "-@", "-"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                **_popen_kw,
            )
            self._cmd_seq = 0
            if not self._started_logged:
                self._log("  [exiftool] stay_open process started "
                          f"(pid={self._proc.pid})")
                self._started_logged = True
            # NOTE: exiftool does NOT print {ready} at startup — only after
            # the first -execute.  So there is nothing to drain here.  (The
            # old code called _read_until_ready() here and would have blocked
            # forever waiting for a sentinel that is never sent.)

    def _read_until_sentinel(self, sentinel: bytes, timeout: float) -> bytes:
        """Read exiftool stdout until ``sentinel`` is seen anywhere in the
        accumulated buffer, then return everything BEFORE it.

        This reads raw bytes (not lines) because ``-b`` binary payloads such
        as embedded JPEGs are NOT newline-terminated and frequently contain
        b"\\n" bytes mid-stream.  A line-oriented reader glues the trailing
        ``{ready<N>}`` onto the binary tail and never matches it on its own
        line — the original deadlock.  A unique numbered sentinel plus a
        buffer search is collision-proof; a wall-clock timeout guarantees we
        can never hang silently.
        """
        assert self._proc is not None and self._proc.stdout is not None
        buf = bytearray()
        deadline = time.monotonic() + timeout
        fd = self._proc.stdout
        while True:
            idx = buf.find(sentinel)
            if idx != -1:
                payload = buf[:idx]
                # exiftool prints the sentinel on its own line, so a single
                # CR/LF separates it from the (unterminated) binary payload.
                # Strip exactly that separator — not bytes from the JPEG.
                if payload.endswith(b"\r\n"):
                    payload = payload[:-2]
                elif payload.endswith(b"\n"):
                    payload = payload[:-1]
                return bytes(payload)
            if self._proc.poll() is not None:
                # Process exited before emitting the sentinel.
                raise RuntimeError(
                    f"exiftool exited (code={self._proc.returncode}) "
                    f"before sentinel")
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"exiftool stay_open read timed out after {timeout:.0f}s "
                    f"(no {sentinel!r})")
            chunk = fd.read1(65536) if hasattr(fd, "read1") else fd.read(65536)
            if chunk:
                buf.extend(chunk)
            else:
                # Avoid a busy-spin if read1 returns empty without blocking.
                time.sleep(0.005)

    def _send_command(self, args: List[str],
                      timeout: int = 60) -> bytes:
        """Send args to the stay_open process, return binary output.

        Uses a unique numbered ``-execute<N>`` so the matching sentinel is
        ``{ready<N>}`` — unambiguous even for binary payloads.  Returns all
        bytes emitted before that sentinel.
        """
        self._ensure_stay_open()
        assert self._proc is not None and self._proc.stdin is not None

        def _dispatch() -> bytes:
            self._cmd_seq += 1
            token = self._cmd_seq
            cmd = "\n".join(args + [f"-execute{token}"]) + "\n"
            sentinel = b"{ready%d}" % token
            self._proc.stdin.write(
                cmd.encode("utf-8", errors="surrogateescape"))
            self._proc.stdin.flush()
            return self._read_until_sentinel(sentinel, float(timeout))

        try:
            return _dispatch()
        except Exception as exc:
            # Process died or timed out — restart and retry exactly once.
            self._log(f"  [exiftool] command failed ({exc}); restarting "
                      f"stay_open process and retrying once")
            with self._proc_lock:
                try:
                    self._proc.kill()
                except Exception:
                    pass
                self._proc = None
            self._ensure_stay_open()
            assert self._proc is not None and self._proc.stdin is not None
            return _dispatch()

    def _shutdown_stay_open(self) -> None:
        """Send -stay_open False to terminate the persistent process."""
        with self._proc_lock:
            if self._proc is None or self._proc.poll() is not None:
                self._proc = None
                return
            try:
                self._proc.stdin.write(b"-stay_open\nFalse\n-execute\n")
                self._proc.stdin.flush()
                self._proc.wait(timeout=5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None

    def read_json(self, files: Sequence[Path],
                  tags: Sequence[str]) -> List[dict]:
        """Read EXIF metadata for multiple files via argfile."""
        if not files:
            return []
        fd, argfile_path = tempfile.mkstemp(suffix=".txt", prefix="exif_")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp:
                for f in files:
                    tmp.write(str(f) + "\n")
            argfile = Path(argfile_path)
            cmd = [
                self.exe, "-json", "-n", "-charset", "filename=utf8",
                *tags, "-@", str(argfile),
            ]
            raw = _run(cmd, timeout=120)
            return json.loads(raw) if raw else []
        finally:
            with contextlib.suppress(OSError):
                Path(argfile_path).unlink()

    def extract_preview(self, raw_path: Path, out_path: Path, orientation: int = 1) -> bool:
        """Extract embedded JPEG preview from a RAW file via stay_open exiftool.

        Uses the persistent stay_open process (no per-file spawn overhead).
        Tries -JpgFromRaw first, then -PreviewImage as fallback.
        """
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if raw_path.suffix.lower() == ".arw":
            tags = ["-PreviewImage", "-JpgFromRaw"]
        else:
            tags = ["-JpgFromRaw", "-PreviewImage"]

        for tag in tags:
            try:
                data = self._send_command(["-b", tag, str(raw_path)])
                if len(data) >= MIN_PREVIEW_BYTES:
                    out_path.write_bytes(data)
                    self._fix_orientation(out_path, orientation)
                    src = tag.lstrip("-")
                    self._preview_source_counts[src] = (
                        self._preview_source_counts.get(src, 0) + 1)
                    self._orientation_counts[orientation] = (
                        self._orientation_counts.get(orientation, 0) + 1)
                    return True
            except Exception:
                # stay_open process may have died; _send_command retries
                # once internally. If it still fails, fall through to
                # next tag or return False.
                pass

        return False

    def rotation_diag_summary(self) -> str:
        """One-line summary of preview source + orientation-value mix for
        this session — lets a rotation complaint be correlated against
        'was this file's preview pulled from the fallback stream' instead
        of guessing blind."""
        def _fmt(d: Dict[Any, int]) -> str:
            return ", ".join(f"{k}×{v}" for k, v in
                             sorted(d.items(), key=lambda kv: -kv[1])) or "none"
        return (f"source={_fmt(self._preview_source_counts)}  "
                f"orientation={_fmt(self._orientation_counts)}")

    @staticmethod
    def _fix_orientation(image_path: Path, orientation: int = 1) -> None:
        """Apply EXIF orientation to pixel data."""
        if orientation <= 1:
            return
        try:
            from PIL import Image
            with Image.open(image_path) as img:
                # Mapping verified empirically against PIL's own canonical
                # ImageOps.exif_transpose table. 6 and 8 (the common "camera
                # rotated 90 for portrait" cases) were already correct.
                # 5 and 7 (mirrored+rotated — rare, but real) were SWAPPED:
                # the old orientation==5 branch produced the orientation-7
                # result and vice versa, silently flipping some portrait/
                # landscape shots to the wrong dimensions. Replaced the
                # two-step flip+rotate compositions with PIL's single-step
                # TRANSPOSE/TRANSVERSE, which are the canonically-correct
                # (and unambiguous) ops for these two cases.
                if orientation == 2:
                    img = img.transpose(Image.FLIP_LEFT_RIGHT)
                elif orientation == 3:
                    img = img.transpose(Image.ROTATE_180)
                elif orientation == 4:
                    img = img.transpose(Image.FLIP_TOP_BOTTOM)
                elif orientation == 5:
                    img = img.transpose(Image.TRANSPOSE)
                elif orientation == 6:
                    img = img.transpose(Image.ROTATE_270)
                elif orientation == 7:
                    img = img.transpose(Image.TRANSVERSE)
                elif orientation == 8:
                    img = img.transpose(Image.ROTATE_90)
                
                img.save(image_path, format="JPEG", quality=92, optimize=True)
        except Exception:
            pass


# ════════════════════════════════════════════════════════════════════════════
# BURST GROUPING
# ════════════════════════════════════════════════════════════════════════════

def group_bursts(records: List[FileRecord]) -> List[BurstRecord]:
    """Group files into burst sequences based on capture time proximity."""
    ordered = sorted(records, key=lambda r: (r.capture_time or "", r.file_path))
    if not ordered:
        return []

    bursts: List[BurstRecord] = []

    def _new_burst(rec: FileRecord, index: int) -> BurstRecord:
        return BurstRecord(
            burst_index=index, frames=[rec], start_time=rec.capture_time,
            end_time=rec.capture_time, camera_make=rec.camera_make,
            camera_model=rec.camera_model,
        )

    current = _new_burst(ordered[0], 0)

    for rec in ordered[1:]:
        prev = current.frames[-1]
        same_camera = (
            (prev.camera_make or "").lower() == (rec.camera_make or "").lower()
            and (prev.camera_model or "").lower() == (rec.camera_model or "").lower()
        )
        gap_ms: float = BURST_GAP_MS + 1
        if prev.capture_time and rec.capture_time and same_camera:
            try:
                gap_ms = (
                    datetime.fromisoformat(rec.capture_time)
                    - datetime.fromisoformat(prev.capture_time)
                ).total_seconds() * 1000
            except ValueError:
                pass

        if gap_ms <= BURST_GAP_MS:
            current.frames.append(rec)
            current.end_time = rec.capture_time
        else:
            bursts.append(current)
            current = _new_burst(rec, len(bursts))

    bursts.append(current)
    return bursts


# ════════════════════════════════════════════════════════════════════════════
# SD CARD AUTO-DETECTION
# ════════════════════════════════════════════════════════════════════════════

def scan_sd_cards(log: Callable[..., Any] = print) -> List[dict]:
    """Auto-scan for mounted SD cards using udevadm (ID_BUS=mmc)."""
    DriveMonitor = _try_import_drive_monitor()
    if DriveMonitor is None:
        log("  [sd] hdd_diagnostics not available — skipping SD scan")
        return []

    cards: List[dict] = []
    try:
        # Scan /media and /run/media for mounted removable media
        search_roots = []
        for base in ("/media", "/run/media"):
            if os.path.isdir(base):
                for user_dir in os.listdir(base):
                    user_path = os.path.join(base, user_dir)
                    if os.path.isdir(user_path):
                        for mount in os.listdir(user_path):
                            search_roots.append(os.path.join(user_path, mount))

        monitor = DriveMonitor(log=log)
        for mount_path in search_roots:
            if not os.path.isdir(mount_path):
                continue
            info = monitor.classify_drive(mount_path)
            if info.is_sd_card:
                cards.append({
                    "mount_point": mount_path,
                    "device": info.parent_device,
                    "model": info.model_name,
                    "serial": info.serial_number,
                    "capacity_gb": round(info.capacity_bytes / (1024**3), 1)
                                   if info.capacity_bytes else 0,
                    "filesystem": info.filesystem,
                })
                log(f"  [sd] Found: {mount_path} "
                    f"({info.model_name or 'unknown'}, "
                    f"{cards[-1]['capacity_gb']:.0f}GB)")
    except Exception as exc:
        log(f"  [sd] Scan error: {exc}")

    if not cards:
        log("  [sd] No SD cards detected")
    return cards


# ════════════════════════════════════════════════════════════════════════════
# LOCAL PROCESSOR ENGINE
# ════════════════════════════════════════════════════════════════════════════

class LocalProcessorEngine(BaseEngine):
    """
    Core processing engine for RAW photo ingest.

    Orchestrates scanning, hashing, metadata extraction, burst grouping,
    preview extraction, and optionally AI processing phases.  Integrates
    with DriveMonitor for HDD diagnostics and flop_eval for GPU batching.
    """

    def __init__(
        self,
        db_path: Path = DEFAULT_DB_PATH,
        preview_root: Path = DEFAULT_PREVIEW_ROOT,
        checksum_algo: str = DEFAULT_HASH_ALGO,
        verification_ratio: float = DEFAULT_VERIFY_RATIO,
        log: Callable[[str], None] = print,
        progress: Optional[Callable[[str, int, int, str], None]] = None,
        cancel: Optional[threading.Event] = None,
        confirm: Optional[Callable[[str, bool], bool]] = None,
        monitor: Optional[Any] = None,
        hesitancy_cleaner: Optional[HesitancyCleaner] = None,
        hdd_dest: Optional[Path] = None,
        hdd_monitor: Optional[Any] = None,
        sd_mode: bool = False,
    ) -> None:
        if checksum_algo not in SUPPORTED_HASHES:
            raise ValueError(
                f"checksum_algo must be one of {sorted(SUPPORTED_HASHES)}"
            )
        self.db_path = Path(db_path)
        self.preview_root = Path(preview_root)
        self.algo = checksum_algo
        self._verify_ratio = max(0.0, min(1.0, verification_ratio))
        self._log = log
        self._prog = progress or (lambda *a: None)
        self.cancel = cancel or threading.Event()
        self.confirm = confirm or self._cli_confirm
        self._pause = threading.Event()
        self._pause.set()
        self.etool = ExifToolManager(log=self._log)
        self.db: Optional[ProcessorDB] = None
        self._mismatch_n = 0
        self._monitor = monitor
        self._verify_set: Set[int] = set()
        self._session_manifest: Optional[_SessionManifest] = None
        self._hesitancy = hesitancy_cleaner
        # SDhopper copy mode
        self._hdd_dest = Path(hdd_dest) if hdd_dest else None
        self._hdd_monitor = hdd_monitor
        self._sd_mode = sd_mode  # skip read diagnostics on SD
        # Background HDD-copy worker: decouples the (slow) SD→HDD move
        # from the main ingest loop so it overlaps with the next file's
        # SD read instead of blocking it.
        self._hdd_copy_queue: Optional["queue.Queue"] = None
        self._hdd_copy_thread: Optional[threading.Thread] = None
        self._hdd_copy_count = 0
        self._hdd_copy_errors = 0
        self._hdd_copy_lock = threading.Lock()

        if self._hdd_monitor is not None:
            self._hdd_monitor._log = self._log
        if self._monitor is not None:
            self._monitor._log = self._log

    def pause(self) -> None:
        self._pause.clear()

    def resume(self) -> None:
        self._pause.set()

    @property
    def is_paused(self) -> bool:
        return not self._pause.is_set()

    def _timed_read(self, func: Callable, file_path: str,
                    file_size: int) -> Any:
        """Wrap file reads with drive monitor timing if available."""
        # SD mode: skip read diagnostics entirely
        if self._sd_mode:
            return func()
        if (self._monitor is not None
                and getattr(self._monitor, "_active", False)):
            return self._monitor.timed_read(func, file_path, file_size)
        return func()

    def _move_to_hdd(self, temp_path: Path, dest_path: Path, file_size: int) -> None:
        """Move the temporary NVMe file to the final HDD destination."""
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        def _do_move():
            import shutil
            shutil.move(str(temp_path), str(dest_path))

        if (self._hdd_monitor is not None
                and getattr(self._hdd_monitor, "_active", False)):
            self._hdd_monitor.timed_write(
                _do_move, str(dest_path), file_size)
        else:
            _do_move()

    def _start_hdd_copy_worker(self) -> None:
        """Start the background thread that drains NVMe→HDD moves.

        Bounded queue (maxsize=32) gives backpressure: if the HDD falls
        behind, the ingest loop's queue.put() blocks rather than piling
        up unbounded temp files on the NVMe scratch space. Within that
        buffer, SD reads for file N+1 overlap with the HDD write of
        file N instead of waiting on it.
        """
        self._hdd_copy_queue = queue.Queue(maxsize=32)
        self._hdd_copy_count = 0
        self._hdd_copy_errors = 0

        def _worker() -> None:
            while True:
                item = self._hdd_copy_queue.get()
                try:
                    if item is None:
                        return
                    temp_path, dest_path, file_size = item
                    try:
                        self._move_to_hdd(temp_path, dest_path, file_size)
                        with self._hdd_copy_lock:
                            self._hdd_copy_count += 1
                    except Exception as exc:
                        with self._hdd_copy_lock:
                            self._hdd_copy_errors += 1
                        self._log(
                            f"  ✗ HDD copy failed for {dest_path.name}: "
                            f"{type(exc).__name__}: {exc}"
                        )
                finally:
                    self._hdd_copy_queue.task_done()

        self._hdd_copy_thread = threading.Thread(
            target=_worker, daemon=True, name="hdd-copy-worker")
        self._hdd_copy_thread.start()

    def _stop_hdd_copy_worker(self) -> int:
        """Drain remaining copies and stop the worker. Returns copied count."""
        if self._hdd_copy_queue is None or self._hdd_copy_thread is None:
            return 0
        self._hdd_copy_queue.put(None)
        self._hdd_copy_thread.join()
        self._hdd_copy_queue = None
        self._hdd_copy_thread = None
        return self._hdd_copy_count

    # ── Main entry point ──────────────────────────────────────────────────

    def run(
        self,
        source_folder: str,
        session_id: Optional[int] = None,
        session_name: Optional[str] = None,
    ) -> SessionSummary:
        t0 = time.monotonic()
        self._validate()

        source_missing = False
        source = None
        if source_folder:
            try:
                source = Path(source_folder).expanduser().resolve()
                if not source.exists():
                    source_missing = True
            except Exception:
                source_missing = True
        else:
            source_missing = True

        self.db = ProcessorDB(self.db_path)

        if source_missing and session_id is not None:
            sess = self.db.get_session(session_id)
            if sess:
                previews = self.db.get_previews_for_session(session_id)
                if previews:
                    all_exist = True
                    for p in previews:
                        if not p.exists:
                            all_exist = False
                            break
                    if all_exist:
                        self._log(f"Resuming session {session_id}: {sess.get('session_name')}")
                        self._log(
                            f"  [Resume] Original source folder not found/accessible, but all "
                            f"{len(previews)} previews are already extracted and present in the preview cache."
                        )
                        self._log("  Proceeding to AI processing phases using cached previews.")

                        self.db.update_session_counts(session_id)
                        self.db.finalize_session(session_id)

                        elapsed = round(time.monotonic() - t0, 1)
                        return SessionSummary(
                            status="completed",
                            session_id=session_id,
                            session_name=sess.get("session_name", ""),
                            source_folder=sess.get("source_folder", ""),
                            file_count=sess.get("file_count", 0),
                            burst_count=sess.get("burst_count", 0),
                            preview_count=sess.get("preview_count", 0),
                            verified_count=sess.get("verified_count", 0),
                            mismatch_count=sess.get("mismatch_count", 0),
                            elapsed_s=elapsed,
                        )

        if source_missing:
            raise FileNotFoundError(f"Source folder not found: {source_folder}")

        self.preview_root.mkdir(parents=True, exist_ok=True)

        if session_id is None:
            name = session_name or datetime.now(timezone.utc).strftime(
                "%Y-%m-%d_%H%M%S"
            )
            session_id, is_new = self.db.get_or_create_session(
                name, str(source), self.algo
            )
            self._log(
                f"Session {session_id} "
                f"{'created' if is_new else 'resumed'}: {name}"
            )
        else:
            sess = self.db.get_session(session_id)
            if not sess:
                raise ValueError(f"Session {session_id} not found in DB")
            self._log(
                f"Resuming session {session_id}: {sess['session_name']}"
            )

        self._log(f"  Source       : {source}")
        self._log(f"  Preview root : {self.preview_root}")
        self._log(f"  Hash algo    : {self.algo}")

        self._session_manifest = _SessionManifest(
            self.preview_root, session_id
        )
        self._session_manifest.load(self.preview_root)

        # Start drive monitor session if available
        if self._monitor is not None:
            try:
                self._monitor.start_session(
                    self.db.conn, session_id, str(source)
                )
            except Exception as exc:
                self._log(
                    f"  [diag] DriveMonitor.start_session failed: {exc}"
                )
                self._monitor = None

        try:
            raw_files = self._scan(source)
            if not raw_files:
                raise FileNotFoundError(
                    f"No .NEF or .ARW files found in {source}"
                )

            self._log(f"  RAW files    : {len(raw_files)}")

            # ── FULL-SPEED-AHEAD DESIGN NOTE ────────────────────────────
            # Batchline exists to keep the SD/HDD transfer channel, the
            # CPU, and the GPU all saturated *simultaneously* — "fans
            # sound like turbines," not "quiet while we wait for step 1
            # to finish before starting step 2." The old shape here read
            # ALL N files' EXIF metadata (5 sequential exiftool batches,
            # minutes to tens of minutes on a slow card) and only THEN
            # started hashing/preview-extraction/GPU-queueing for file
            # #1. That's dead time with the GPU, CPU, and destination
            # HDD all idle for no reason — metadata for file #8000 has
            # zero bearing on whether file #1 can be hashed and pushed
            # at Florence right now.
            #
            # So metadata and ingest are interleaved per chunk below:
            # each exiftool batch is immediately followed by hashing +
            # preview extraction + GPU-queue enqueue for exactly the
            # files in that chunk, before the next metadata batch is
            # even requested. Do NOT "simplify" this back into
            # `meta_map = read_all_metadata(); then ingest_all()` — that
            # reintroduces the multi-minute cold start this was written
            # to kill. If you're an AI editing this file: this fork is
            # intentional, re-derive the "why" here before touching it.
            meta_map: Dict[str, dict] = {}
            records: List[FileRecord] = []
            total = len(raw_files)
            # Smaller than the old flat 2000-file metadata batch — the
            # first chunk determines how long the GPU/CPU/HDD sit idle
            # before the pipeline lights up, so bias it small. Later
            # chunks still amortize exiftool's per-invocation overhead
            # fine at this size.
            chunk_size = 500
            n_chunks = (total + chunk_size - 1) // chunk_size

            # On resume: skip files already hashed in this session
            existing_files = {r['file_path']: r
                              for r in self.db.get_files(session_id)}
            skipped_hash = 0
            batch_counter = 0
            t_ingest = time.monotonic()

            # Build verification set for preview integrity sampling
            n_verify = max(4, int(total * self._verify_ratio))
            self._verify_set = set(random.sample(
                range(total), min(n_verify, total)))

            if existing_files:
                self._log(f"  Resume       : {len(existing_files)}"
                          f" already in DB")
            if self._hdd_dest:
                self._log(f"  Copy to HDD  : {self._hdd_dest}")
                self._log("  [SD-Hopper mode active — Batchline copy pipeline]")
                if self._hdd_monitor is not None:
                    try:
                        self._hdd_monitor.start_session(
                            self.db.conn, session_id, str(self._hdd_dest)
                        )
                    except Exception as exc:
                        self._log(
                            f"  [diag] HDD DriveMonitor.start_session failed: {exc}"
                        )
                        self._hdd_monitor = None
                self._start_hdd_copy_worker()
                self._log(
                    "  [SD-Hopper mode] HDD copy running on a background "
                    "thread — overlaps with SD reads, does not block ingest")

            # Log compaction state
            _batch_names: List[str] = []
            _batch_t0 = time.monotonic()

            def _flush_log_batch(force: bool = False) -> None:
                nonlocal _batch_names, _batch_t0
                if not _batch_names:
                    return
                if len(_batch_names) == 1:
                    self._log(f"    \u2713 {_batch_names[0]}")
                else:
                    elapsed = round(time.monotonic() - _batch_t0, 1)
                    first = Path(_batch_names[0]).stem
                    last = Path(_batch_names[-1]).stem
                    self._log(
                        f"    \u2713 {first}\u2013{last}"
                        f" ({len(_batch_names)} files, {elapsed}s)")
                _batch_names = []
                _batch_t0 = time.monotonic()

            self._log(f"  Ingesting    : {total} files "
                      f"(streaming metadata+ingest, {n_chunks} chunk"
                      f"{'s' if n_chunks != 1 else ''} — no full-metadata "
                      f"wait before GPU queueing starts)…")
            _first_done_logged = False

            for ci, chunk_start in enumerate(range(0, total, chunk_size), start=1):
                chunk_files = raw_files[chunk_start:chunk_start + chunk_size]

                # --- metadata for just this chunk (not the whole card) ---
                _meta_rows = self.etool.read_json(chunk_files, list(EXIF_TAGS))
                for _row in _meta_rows:
                    _src = _row.get("SourceFile") or ""
                    if _src:
                        meta_map[_normalise_path(Path(_src))] = _row
                _meta_done = min(chunk_start + chunk_size, total)
                self._log(f"    [metadata] {_meta_done}/{total} files read "
                          f"(chunk {ci}/{n_chunks})")
                self._prog(Phase.SCAN, _meta_done, total, "metadata")

                # --- ingest this chunk immediately — do not wait for the
                # remaining chunks' metadata to be read first ---
                for local_i, raw_path in enumerate(chunk_files):
                  idx = chunk_start + local_i
                  try:
                    self._check()
                    meta = meta_map.get(_normalise_path(raw_path), {})
                    file_size = raw_path.stat().st_size
                    normalised_path = _normalise_path(raw_path)
                    if idx == 0:
                        self._log("    [diag] processing first file: "
                                  f"{raw_path.name}")

                    # --- SDhopper Mode: Copy to fast NVMe temp first ---
                    # This ensures we read from the slow SD card only once.
                    working_path = raw_path
                    temp_path = None
                    dest_path = None

                    if self._hdd_dest is not None:
                        try:
                            rel = Path(os.path.relpath(str(raw_path), str(source)))
                        except Exception:
                            rel = Path(raw_path.name)
                        dest_path = self._hdd_dest / rel

                        if dest_path.exists() and dest_path.stat().st_size == file_size:
                            working_path = dest_path
                        else:
                            temp_path = self.preview_root / ".ingest_temp" / raw_path.name
                            temp_path.parent.mkdir(parents=True, exist_ok=True)
                            import shutil
                            shutil.copy2(str(raw_path), str(temp_path))
                            working_path = temp_path

                    # --- Hash (or skip if already in DB) ---
                    existing = existing_files.get(normalised_path)
                    if existing and existing.get('source_hash'):
                        src_hash = existing['source_hash']
                        skipped_hash += 1
                    else:
                        src_hash = self._timed_read(
                            lambda p=working_path: checksum_file(p, self.algo),
                            normalised_path,
                            file_size,
                        )

                    rec = FileRecord(
                        file_path=normalised_path,
                        file_name=raw_path.name,
                        file_ext=raw_path.suffix.lower(),
                        file_size=file_size,
                        source_hash=src_hash,
                        source_hash_algo=self.algo,
                    )
                    rec.__dict__.update(_normalize_meta(meta))
                    rec.file_id = self.db.upsert_file(session_id, rec)
                    records.append(rec)

                    # --- Preview extraction (immediate, same iteration) ---
                    subfolder = ""
                    if self._hdd_dest is not None:
                        try:
                            rel_p = os.path.relpath(str(raw_path.parent), str(source))
                            subfolder = "" if rel_p == "." else rel_p
                        except Exception:
                            subfolder = raw_path.parent.name

                    preview_row = {
                        'file_id': rec.file_id,
                        'file_path': str(working_path),
                        'source_hash': src_hash,
                        'file_name': raw_path.name,
                        'orientation': rec.orientation,
                        'extract_attempts': 0,
                        'subfolder': subfolder,
                    }
                    self._process_one_preview(
                        session_id, preview_row, idx, total, source)
                    if not _first_done_logged:
                        self._log("    [diag] first preview extracted OK — "
                                  "exiftool stay_open pipeline is live; "
                                  "ingest streaming to GPU queue")
                        _first_done_logged = True

                    # --- SDhopper Mode: hand off to background copy worker ---
                    # Enqueue (blocks only if the HDD write queue is full,
                    # i.e. HDD is the bottleneck) instead of moving inline,
                    # so SD reads for subsequent files aren't stalled behind
                    # a slow HDD write.
                    if temp_path is not None and dest_path is not None:
                        self._hdd_copy_queue.put((temp_path, dest_path, file_size))

                    # Log compaction: batch file names
                    _batch_names.append(raw_path.name)
                    if len(_batch_names) >= 64:
                        _flush_log_batch()

                    # Batch commit every 64 files
                    batch_counter += 1
                    if batch_counter >= 64:
                        self.db.conn.commit()
                        if self._session_manifest is not None:
                            self._session_manifest.flush()
                        batch_counter = 0

                    self._prog(Phase.INGEST, idx + 1, total, raw_path.name)

                  except InterruptedError:
                      raise  # propagate cancel upward — do NOT swallow
                  except Exception as _file_exc:
                      import traceback as _tb
                      self._log(
                          f"  ✗ ingest skip {raw_path.name}: "
                          f"{type(_file_exc).__name__}: {_file_exc}"
                      )
                      self._log(_tb.format_exc())
                      continue

            self._prog(Phase.SCAN, total, total, "")
            self._log(f"  Metadata     : {len(meta_map)} records")
            _flush_log_batch(force=True)

            # Final batch commit
            if batch_counter > 0:
                self.db.conn.commit()

            ingest_s = round(time.monotonic() - t_ingest, 1)
            parts = [f"{total - skipped_hash} hashed"]
            if skipped_hash:
                parts.append(f"{skipped_hash} skipped")
            parts.append(f"{ingest_s}s")
            self._log(f"  Ingest done  : {', '.join(parts)}")
            if self._hdd_dest is not None and self._hdd_copy_queue is not None:
                backlog = self._hdd_copy_queue.qsize()
                with self._hdd_copy_lock:
                    done, errs = self._hdd_copy_count, self._hdd_copy_errors
                self._log(
                    f"  HDD copy     : {done} written"
                    + (f", {backlog} still draining in background" if backlog else "")
                    + (f", {errs} failed" if errs else "")
                )
            self._log(f"  Rotation diag: {self.etool.rotation_diag_summary()}")

            # ── Burst grouping (needs all capture_times) ───────────────
            bursts = group_bursts(records)
            for burst in bursts:
                burst.burst_id = self.db.insert_burst(session_id, burst)
                for rec in burst.frames:
                    if rec.file_id is not None and burst.burst_id is not None:
                        self.db.link_burst(rec.file_id, burst.burst_id)
            self.db.conn.commit()
            self._log(f"  Burst groups : {len(bursts)}")

            if self._session_manifest is not None:
                self._session_manifest.flush()

            self.db.update_session_counts(session_id)
            self.db.finalize_session(session_id)

            sess = self.db.get_session(session_id) or {}
            elapsed = round(time.monotonic() - t0, 1)

            result = SessionSummary(
                status="completed",
                session_id=session_id,
                session_name=sess.get("session_name", ""),
                source_folder=str(source),
                file_count=sess.get("file_count", 0),
                burst_count=sess.get("burst_count", 0),
                preview_count=sess.get("preview_count", 0),
                verified_count=sess.get("verified_count", 0),
                mismatch_count=sess.get("mismatch_count", 0),
                elapsed_s=elapsed,
            )
            # Ingest summary only — AI counts (scored/captioned/edge_mapped)
            # and device belong to the GPU worker, not this producer.  Printing
            # their default 0/cpu here misled the user into thinking nothing was
            # captioned.  Dump just the fields this engine actually produced;
            # the GUI's DB-backed "[report]" line reports real AI counts.
            _ingest_view = {
                k: v for k, v in result.to_dict().items()
                if k not in ("scored", "captioned", "edge_mapped", "device")
            }
            _ingest_view["summary"] = "ingest"
            self._log(json.dumps(_ingest_view, indent=2))
            return result

        except InterruptedError:
            import traceback as _tb
            self._log(
                f"  [diag] ingest loop exited early at "
                f"{idx + 1 if 'idx' in dir() else '?'}/{total if 'total' in dir() else '?'}: "
                f"InterruptedError (cancelled by user)"
            )
            if self._session_manifest is not None:
                self._session_manifest.flush()
            self.db.update_session_counts(session_id)
            self.db.finalize_session(session_id, status="interrupted")
            sess = self.db.get_session(session_id) or {}
            return SessionSummary(
                status="interrupted",
                session_id=session_id,
                session_name=sess.get("session_name", ""),
                source_folder=str(source),
                file_count=sess.get("file_count", 0),
                burst_count=sess.get("burst_count", 0),
                preview_count=sess.get("preview_count", 0),
                verified_count=sess.get("verified_count", 0),
                mismatch_count=sess.get("mismatch_count", 0),
                elapsed_s=round(time.monotonic() - t0, 1),
                error="Cancelled by user",
            )

        except Exception as exc:
            import traceback as _tb
            self._log(
                f"  [diag] ingest loop exited early at "
                f"{idx + 1 if 'idx' in dir() else '?'}/{total if 'total' in dir() else '?'}: "
                f"{type(exc).__name__}: {exc}"
            )
            self._log(_tb.format_exc())
            if self._session_manifest is not None:
                self._session_manifest.flush()
            self.db.update_session_counts(session_id)
            self.db.finalize_session(session_id, status="error")
            sess = self.db.get_session(session_id) or {}
            return SessionSummary(
                status="error",
                session_id=session_id,
                session_name=sess.get("session_name", ""),
                source_folder=str(source),
                file_count=sess.get("file_count", 0),
                burst_count=sess.get("burst_count", 0),
                preview_count=sess.get("preview_count", 0),
                verified_count=sess.get("verified_count", 0),
                mismatch_count=sess.get("mismatch_count", 0),
                elapsed_s=round(time.monotonic() - t0, 1),
                error=str(exc),
            )

        finally:
            # Drain any queued SD→HDD copies before tearing down monitors
            # so a cancel/error mid-run doesn't strand files on the NVMe
            # scratch path.
            if self._hdd_copy_queue is not None:
                try:
                    backlog = self._hdd_copy_queue.qsize()
                    if backlog:
                        self._log(
                            f"  [SD-Hopper] draining {backlog} remaining "
                            "HDD copies before exit…")
                    total_copied = self._stop_hdd_copy_worker()
                    self._log(
                        f"  [SD-Hopper] HDD copy complete: "
                        f"{total_copied} files written"
                        + (f", {self._hdd_copy_errors} failed"
                           if self._hdd_copy_errors else "")
                    )
                except Exception as exc:
                    self._log(f"  [diag] HDD copy worker shutdown error: {exc}")
            if (self._monitor is not None
                    and getattr(self._monitor, "_active", False)):
                try:
                    self._monitor.end_session()
                except Exception as exc:
                    self._log(
                        f"  [diag] DriveMonitor.end_session error: {exc}"
                    )
            if (self._hdd_monitor is not None
                    and getattr(self._hdd_monitor, "_active", False)):
                try:
                    self._hdd_monitor.end_session()
                except Exception as exc:
                    self._log(
                        f"  [diag] HDD DriveMonitor.end_session error: {exc}"
                    )
            if self.db is not None:
                self.db.close()

            # Terminate the persistent exiftool process (was never shut
            # down before — leaked one process per session).
            try:
                self.etool._shutdown_stay_open()
            except Exception as exc:
                self._log(f"  [diag] exiftool shutdown error: {exc}")

            temp_dir = self.preview_root / ".ingest_temp"
            if temp_dir.exists():
                import shutil
                shutil.rmtree(temp_dir, ignore_errors=True)

    # ── Internal helpers ──────────────────────────────────────────────────

    def _validate(self) -> None:
        if not self.etool.available():
            if os.name == "nt":
                _bundled = SCRIPT_DIR / "exiftool.exe"
                _hint = (
                    f"exiftool.exe not found (looked for bundled copy at "
                    f"{_bundled}). "
                    "Download exiftool.exe from https://exiftool.org and "
                    "place it in the LVS_Injest folder."
                )
            else:
                _hint = "Install: sudo apt install libimage-exiftool-perl"
            raise RuntimeError(f"ExifTool not found. {_hint}")

    def _scan(self, source: Path) -> List[Path]:
        """Scan source directory for RAW files.

        Walking a large card over a slow USB/SD bus can take many seconds with
        no other output, so this phase emits periodic progress/log lines to
        prove the app is alive during enumeration.
        """
        self._log(f"  Scanning     : {source} for RAW files…")
        files: List[Path] = []
        skip = self.preview_root.resolve()
        dirs_seen = 0
        total_seen = 0          # every file encountered, RAW or not
        ext_raw: Dict[str, int] = {}     # matched RAW extensions → count
        ext_other: Dict[str, int] = {}   # skipped extensions → count
        last_log = time.monotonic()
        for root, dirs, names in os.walk(source):
            root_p = Path(root)
            dirs[:] = [d for d in dirs if (root_p / d).resolve() != skip]
            dirs_seen += 1
            for name in names:
                p = root_p / name
                total_seen += 1
                ext = p.suffix.lower() or "(none)"
                if ext in RAW_EXTENSIONS:
                    files.append(p)
                    ext_raw[ext] = ext_raw.get(ext, 0) + 1
                else:
                    ext_other[ext] = ext_other.get(ext, 0) + 1
            now = time.monotonic()
            if now - last_log >= 1.0:
                self._log(
                    f"    [scan] {len(files)} RAW files so far "
                    f"({dirs_seen} folders scanned)…"
                )
                self._prog(Phase.SCAN, len(files), 0, "scanning")
                last_log = now
        files.sort()
        self._log(f"    [scan] enumeration complete: {len(files)} RAW files "
                  f"across {dirs_seen} folders")
        # Extension breakdown — proves there is NO 9999 cap: every file on the
        # card is counted, and non-RAW files (JPEG, XMP sidecars, etc.) are
        # listed explicitly so the RAW total can be reconciled against the
        # card's full file count (e.g. Explorer's "10,902 files").
        def _fmt(d: Dict[str, int]) -> str:
            return ", ".join(f"{k}×{v}" for k, v in
                             sorted(d.items(), key=lambda kv: -kv[1])) or "none"
        self._log(f"    [scan] total files seen: {total_seen}  "
                  f"(RAW matched: {len(files)})")
        self._log(f"    [scan] RAW extensions:   {_fmt(ext_raw)}")
        self._log(f"    [scan] skipped (non-RAW): {_fmt(ext_other)}")
        return files

    def _read_metadata(self, raw_files: List[Path]) -> Dict[str, dict]:
        """Batch-read EXIF metadata via exiftool in chunks to avoid timeout.

        NOT called from run() anymore — run() interleaves metadata chunks
        with ingest inline (see the "FULL-SPEED-AHEAD DESIGN NOTE" in run())
        so ingest doesn't wait for the whole card's metadata before
        starting. Kept as a standalone utility for anything that genuinely
        wants an all-at-once metadata pass; don't route run()'s main loop
        back through this without re-adding the chunk interleave.
        """
        out: Dict[str, dict] = {}
        chunk_size = 2000
        total = len(raw_files)
        n_chunks = (total + chunk_size - 1) // chunk_size
        self._log(f"  Reading metadata for {total} files "
                  f"({n_chunks} batch{'es' if n_chunks != 1 else ''})…")
        for ci, i in enumerate(range(0, total, chunk_size), start=1):
            chunk = raw_files[i:i + chunk_size]
            data = self.etool.read_json(chunk, list(EXIF_TAGS))
            for row in data:
                src = row.get("SourceFile") or ""
                if src:
                    out[_normalise_path(Path(src))] = row
            done = min(i + chunk_size, total)
            self._log(f"    [metadata] {done}/{total} files read")
            self._prog(Phase.METADATA, done, total, "metadata")
        return out

    def _preview_path(self, session_id: int, source_hash: str,
                      file_name: str, subfolder: str = "") -> Path:
        """Generate preview path with hash prefix for uniqueness."""
        stem = _slug(Path(file_name).stem)
        prefix = source_hash[:16]
        root = self.preview_root / subfolder if subfolder else self.preview_root
        return root / f"{stem}_{prefix}.jpg"

    def _build_verify_set(self, rows: List[dict],
                          total: int) -> Set[int]:
        """Build the set of indices to verify on this run."""
        if total == 0:
            return set()
        targets: Set[int] = {0, total - 1}
        dated = [
            (r.get("capture_time") or "", i) for i, r in enumerate(rows)
        ]
        dated_sorted = sorted(dated)
        targets.add(dated_sorted[0][1])
        targets.add(dated_sorted[-1][1])
        desired = max(len(targets), int(round(total * self._verify_ratio)))
        remainder = [i for i in range(total) if i not in targets]
        sample_n = max(0, desired - len(targets))
        if sample_n > 0 and remainder:
            targets.update(
                random.sample(remainder, min(sample_n, len(remainder)))
            )
        return targets

    def _process_one_preview(
        self,
        session_id: int,
        row: Dict[str, Any],
        idx: int,
        total: int,
        source: Optional[Path] = None,
    ) -> None:
        assert self.db is not None
        assert self._session_manifest is not None

        file_id = int(row["file_id"])
        raw_path = Path(
            _resolve_stored(row["file_path"])
            if not Path(row["file_path"]).is_absolute()
            else row["file_path"]
        )
        source_hash = row["source_hash"]
        file_name = row.get("file_name") or raw_path.name
        prior_attempts = int(row.get("extract_attempts", 0))

        subfolder = row.get("subfolder", "")
        # Fallback for resume items already in DB without subfolder populated in memory
        if not subfolder and self._hdd_dest is not None and source is not None:
            # Note: During resume, raw_path is the original SD path because working_path
            # temp files only exist during the active loop. So this fallback correctly uses SD path.
            try:
                rel_p = os.path.relpath(str(raw_path.parent), str(source))
                subfolder = "" if rel_p == "." else rel_p
            except Exception:
                subfolder = raw_path.parent.name

        out_path = self._preview_path(session_id, source_hash, file_name, subfolder)

        # Check manifest for existing valid preview
        manifest_entry = self._session_manifest.get(source_hash)
        if (
            manifest_entry
            and manifest_entry.get("hash_algo") == self.algo
            and out_path.exists()
            and out_path.stat().st_size >= MIN_PREVIEW_BYTES
        ):
            stored_preview_hash = manifest_entry.get("preview_hash", "")

            if idx in self._verify_set and stored_preview_hash:
                actual_hash = checksum_file(out_path, self.algo)
                if actual_hash != stored_preview_hash:
                    self._log(
                        f"    ⚠ integrity mismatch on resume "
                        f"(re-extracting): {file_name}"
                    )
                    self._mismatch_n += 1
                    self._verify_ratio = min(
                        MAX_VERIFY_RATIO,
                        self._verify_ratio + VERIFY_RATIO_STEP,
                    )
                    stored_preview_hash = ""

            if stored_preview_hash:
                self.db.upsert_preview(
                    PreviewRecord(
                        file_id=file_id,
                        preview_path=_safe_relpath(out_path),
                        source_hash=source_hash,
                        source_hash_algo=self.algo,
                        preview_hash=stored_preview_hash,
                        preview_hash_algo=self.algo,
                        preview_verified=1,
                        preview_status="verified",
                        extract_attempts=prior_attempts,
                    )
                )
                return

        # Source file missing
        if not raw_path.exists():
            self._log(f"    ✗ source file missing: {file_name}")
            self.db.upsert_preview(
                PreviewRecord(
                    file_id=file_id,
                    preview_path=_safe_relpath(out_path),
                    source_hash=source_hash,
                    source_hash_algo=self.algo,
                    preview_status="failed",
                    extract_attempts=prior_attempts + 1,
                )
            )
            return

        # Extract preview
        orientation = int(row.get("orientation", 1))
        ok = self.etool.extract_preview(raw_path, out_path, orientation)
        if not ok:
            self._log(
                f"    ✗ extraction failed "
                f"(attempt {prior_attempts + 1}/{MAX_EXTRACT_ATTEMPTS}): "
                f"{file_name}"
            )
            self.db.upsert_preview(
                PreviewRecord(
                    file_id=file_id,
                    preview_path=_safe_relpath(out_path),
                    source_hash=source_hash,
                    source_hash_algo=self.algo,
                    preview_status="failed",
                    extract_attempts=prior_attempts + 1,
                )
            )
            return

        preview_hash = checksum_file(out_path, self.algo)
        verified = True

        if idx in self._verify_set:
            actual = checksum_file(out_path, self.algo)
            if actual != preview_hash:
                verified = False
                self._mismatch_n += 1
                self._verify_ratio = min(
                    MAX_VERIFY_RATIO,
                    self._verify_ratio + VERIFY_RATIO_STEP,
                )
                self.db.mark_preview_mismatch(file_id)
                self._log(f"    ⚠ verify mismatch: {file_name}")

        self._session_manifest.put(
            source_hash, preview_hash, self.algo, str(out_path)
        )
        self._session_manifest.flush()

        self.db.upsert_preview(
            PreviewRecord(
                file_id=file_id,
                preview_path=_safe_relpath(out_path),
                source_hash=source_hash,
                source_hash_algo=self.algo,
                preview_hash=preview_hash,
                preview_hash_algo=self.algo,
                preview_verified=1 if verified else 0,
                preview_status="verified" if verified else "mismatch",
                extract_attempts=prior_attempts + 1,
            )
        )



    @staticmethod
    def _cli_confirm(message: str, default_yes: bool = True) -> bool:
        suffix = "[Y/n]" if default_yes else "[y/N]"
        try:
            raw = input(f"{message} {suffix} ").strip().lower()
        except (KeyboardInterrupt, EOFError):
            return default_yes
        return not raw or raw in {"y", "yes"}


# ════════════════════════════════════════════════════════════════════════════
# CLI — Sole entry point for agentic and interactive use
# ════════════════════════════════════════════════════════════════════════════

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Batchline — Unified RAW photo pipeline\n"
            "Sole CLI entry point for scanning, hashing, preview extraction,\n"
            "and AI-assisted captioning/scoring/edge-mapping."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "--- CLI_REFERENCE ---\n"
            "Examples:\n"
            "  %(prog)s /media/user/SD_CARD/DCIM\n"
            "  %(prog)s /path/to/raws --batch --session-name shoot_001\n"
            "  %(prog)s --list-sessions --db ./ingest.db\n"
            "  %(prog)s --resume 3 --skip-scoring\n"
            "  %(prog)s --gpu-info\n"
            "  %(prog)s --sd-scan\n"
        ),
    )

    # ── Source ─────────────────────────────────────────────────────────────
    p.add_argument(
        "source_folder", nargs="?", default=None,
        help="Folder containing RAW files (.NEF, .ARW)",
    )

    # ── Database & output ─────────────────────────────────────────────────
    p.add_argument(
        "--db", default=str(DEFAULT_DB_PATH),
        help=f"SQLite database path (default: {DEFAULT_DB_PATH.name})",
    )
    p.add_argument(
        "--preview-root", default=str(DEFAULT_PREVIEW_ROOT),
        help=f"Preview output directory (default: {DEFAULT_PREVIEW_ROOT.name})",
    )
    p.add_argument(
        "--algo", default=DEFAULT_HASH_ALGO,
        choices=sorted(SUPPORTED_HASHES),
        help=f"Checksum algorithm (default: {DEFAULT_HASH_ALGO})",
    )
    p.add_argument(
        "--verify-ratio", type=float, default=DEFAULT_VERIFY_RATIO,
        help=f"Preview verification ratio (default: {DEFAULT_VERIFY_RATIO})",
    )

    # ── Session management ────────────────────────────────────────────────
    p.add_argument(
        "--session-id", type=int, default=None,
        help="Resume a specific session by ID",
    )
    p.add_argument(
        "--session-name", default=None,
        help="Name for a new session",
    )
    p.add_argument(
        "--resume", type=int, metavar="SESSION_ID", default=None,
        help="Shorthand for --session-id (resume existing session)",
    )
    p.add_argument(
        "--list-sessions", action="store_true",
        help="List all sessions in the database and exit",
    )

    # ── AI processing flags ───────────────────────────────────────────────
    p.add_argument(
        "--batch", action="store_true",
        help="Enable batched AI processing (Florence-first, then rest)",
    )
    p.add_argument(
        "--skip-scoring", action="store_true",
        help="Skip aesthetic scoring phase",
    )
    p.add_argument(
        "--skip-captioning", action="store_true",
        help="Skip Florence-2 captioning phase",
    )
    p.add_argument(
        "--skip-edge-maps", action="store_true",
        help="Skip HED edge map generation",
    )
    p.add_argument(
        "--skip-ai", action="store_true",
        help="Skip all AI processing (scoring, captioning, edge maps)",
    )

    # ── Reset operations ──────────────────────────────────────────────────
    p.add_argument(
        "--reset-failed", action="store_true",
        help="Reset failed previews for --session-id so they are retried",
    )
    p.add_argument(
        "--reset-phase", choices=["scoring", "captioning", "edge_maps"],
        help="Reset a specific AI phase for --session-id",
    )

    # ── Diagnostics & info ────────────────────────────────────────────────
    p.add_argument(
        "--sd-scan", action="store_true",
        help="Scan for mounted SD cards and exit",
    )
    p.add_argument(
        "--gpu-info", action="store_true",
        help="Probe GPU capabilities and exit",
    )
    p.add_argument(
        "--benchmark", action="store_true",
        help="Run drive benchmark on source_folder",
    )

    # ── Hesitancy ─────────────────────────────────────────────────────────
    p.add_argument(
        "--hesitancy", default=str(DEFAULT_HESITANCY_PATH),
        help="Path to hesitancy.txt for caption cleaning",
    )

    return p


def _print_sessions(db_path: Path) -> None:
    """List all sessions in the database."""
    if not db_path.exists():
        print(f"Database not found: {db_path}")
        return
    db = ProcessorDB(db_path)
    sessions = db.list_sessions()
    db.close()
    if not sessions:
        print("No sessions found.")
        return
    print(f"{'ID':>4}  {'Status':<12}  {'Files':>5}  {'Previews':>8}  "
          f"{'Scored':>6}  {'Name'}")
    print("-" * 70)
    for s in sessions:
        ai = s.get("ai_status", "—")
        print(f"{s['session_id']:>4}  {s['status']:<12}  "
              f"{s.get('file_count', 0):>5}  "
              f"{s.get('preview_count', 0):>8}  "
              f"{ai:>6}  {s['session_name']}")


def _print_gpu_info() -> None:
    """Probe and display GPU capabilities."""
    probe_gpu, _, _, cpu_fallback = _try_import_flop_eval()
    if probe_gpu is None:
        print("flop_eval.py not available (torch not installed?)")
        return
    profile = probe_gpu()
    if profile is None:
        print("No CUDA GPU detected, showing CPU fallback profile:")
        profile = cpu_fallback()
    for line in profile.summary_lines():
        print(line)
    print()
    for n in (100, 500, 1000, 5000):
        cap_s = profile.caption_time_estimate(n)
        total_s = profile.total_ai_estimate(n)
        print(f"  {n:>5} images → caption {cap_s / 60:.1f}min, "
              f"total AI {total_s / 60:.1f}min")


def main() -> int:
    """CLI entry point."""
    parser = _build_arg_parser()
    args = parser.parse_args()

    # ── Info-only commands (no source_folder needed) ───────────────────
    if args.gpu_info:
        _print_gpu_info()
        return 0

    if args.sd_scan:
        cards = scan_sd_cards()
        if cards:
            print(json.dumps(cards, indent=2))
        return 0

    if args.list_sessions:
        _print_sessions(Path(args.db))
        return 0

    # ── Reset operations ──────────────────────────────────────────────
    sid = args.session_id or args.resume
    if args.reset_failed and sid:
        db = ProcessorDB(Path(args.db))
        n = db.reset_failed_previews(sid)
        db.close()
        print(f"Reset {n} failed previews for session {sid}")
        return 0

    if args.reset_phase and sid:
        db = ProcessorDB(Path(args.db))
        n = db.reset_ai_phase(sid, args.reset_phase)
        db.close()
        print(f"Reset {args.reset_phase} for {n} previews in session {sid}")
        return 0

    # ── Source folder required from here ──────────────────────────────
    if not args.source_folder:
        parser.error("source_folder is required for processing")

    source = args.source_folder
    if not os.path.exists(source):
        print(f"Error: {source} not found", file=sys.stderr)
        return 1

    # ── Progress callback ─────────────────────────────────────────────
    def progress(phase: str, done: int, total: int,
                 filename: str) -> None:
        msg = f"[{phase}] {done}/{total}" if total > 0 else f"[{phase}]"
        if filename:
            msg += f"  {filename}"
        print(msg)

    # ── SD card auto-scan on startup ──────────────────────────────────
    scan_sd_cards(log=print)

    # ── Drive monitor integration ─────────────────────────────────────
    DriveMonitor = _try_import_drive_monitor()
    monitor = None
    if DriveMonitor is not None:
        try:
            monitor = DriveMonitor(log=print)
        except Exception as exc:
            print(f"  [diag] DriveMonitor init failed: {exc}")

    # ── Hesitancy cleaner ─────────────────────────────────────────────
    # No longer instantiated here. Caption cleaning is now an AI-side
    # concern handled by `ai_process.py` via `hesitancy_parser.py`.
    # The `--hesitancy` CLI flag is retained for back-compat but unused.
    hesitancy = None

    # ── Benchmark mode ────────────────────────────────────────────────
    if args.benchmark:
        if monitor is not None:
            monitor._drive_info = monitor.classify_drive(source)
            result = monitor.benchmark(source)
            print(json.dumps(result, indent=2))
        else:
            print("Drive monitor not available for benchmark")
        return 0

    # ── Main processing ───────────────────────────────────────────────
    engine = LocalProcessorEngine(
        db_path=Path(args.db),
        preview_root=Path(args.preview_root),
        checksum_algo=args.algo,
        verification_ratio=args.verify_ratio,
        progress=progress,
        monitor=monitor,
        hesitancy_cleaner=hesitancy,
    )

    result = engine.run(
        source_folder=source,
        session_id=sid,
        session_name=args.session_name,
    )

    # ── AI processing (if not skipped) ────────────────────────────────
    if not args.skip_ai and result.status == "completed":
        print("\n" + "=" * 60)
        print("AI processing available via ai_process.py")
        print(f"  Session: {result.session_id}")
        print(f"  Previews: {result.preview_count}")
        skip = []
        if args.skip_scoring:
            skip.append("scoring")
        if args.skip_captioning:
            skip.append("captioning")
        if args.skip_edge_maps:
            skip.append("edge_maps")
        if skip:
            print(f"  Skipping: {', '.join(skip)}")
        if args.batch:
            print("  Mode: batched (Florence-first concurrent)")
        print("=" * 60)

    print(json.dumps(result.to_dict(), indent=2))
    return 0 if result.status == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
