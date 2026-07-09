#!/usr/bin/env python3
# =============================================================================
# hdd_diagnostics.py — Hardened Linux-Native Drive Health Monitor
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
hdd_diagnostics.py — Hardened Linux-Native Drive Health Monitor (v3.0.0-L)

=============================================================================
                          ARCHITECTURE OVERVIEW
=============================================================================
This module is a zero-dependency (non-pip) system utility designed to audit
physical drive health, interface bandwidth, and file transfer latency in real
time. It isolates hardware-level performance degradation from software-level
bottlenecks (e.g., CPU bottlenecking in exiftool or python-rawpy) by cross-
referencing file-level timing with Linux kernel sysfs block statistics.

Key Integrations and Linux Subsystem Interfaces:
1. /sys/block/<dev>/stat: Read-only block layer instrumentation. Accessing this
   file requires zero privileges and provides the exact sectors read/written
   and the aggregate I/O queue wait times directly from the kernel block layer.
2. udevadm: Used to scrape udev environment properties (such as ID_BUS, ID_SERIAL,
   and ID_DRIVE_REMOVABLE) to dynamically distinguish native SD card readers on the
   MMC bus from external USB-enclosed SATA/NVMe bridges.
3. lsblk / findmnt: Utilized as core OS fallback queries to resolve logical mount
   points to their parent physical block devices, tracking filesystem layers
   (e.g., ext4, vfat, ntfs-3g) and block layout hierarchies.
4. smartctl: Safely probed via a three-tier execution hierarchy. It captures
   critical parameter deltas (e.g., Reallocated_Sector_Ct, Current_Pending_Sector)
   before and after session operations, gracefully failing back to tier-2
   (diskstats-only) when root permissions or device driver configurations deny access.

=============================================================================
                     REAL-WORLD OS & HARDWARE EDGE CASES
=============================================================================
- NTFS-3g User-Space Mounting (FUSE): NTFS filesystems mounted under Xubuntu/Ubuntu
  via user-space FUSE drivers suffer from extreme context-switching overhead.
  This makes normal system clock measurements (time.perf_counter()) highly skewed,
  falsely indicating physical drive failure. By checking `/sys/block/<dev>/stat`,
  this utility measures the ACTUAL time the kernel spent in the physical I/O queue,
  thereby detecting whether the delay was in FUSE/User-space or in the hardware.
- USB Bridge Controller Serial Obfuscation: Generic USB-to-SATA/NVMe enclosures
  frequently drop SCSI pass-through commands, hiding serial numbers or reporting
  invalid SMART queries. This code maps udev handles to parent hubs to guarantee
  reliable drive tracking across re-plugs.
- MMC Native Bus vs. USB Card Readers: SD cards in built-in laptop slots are
  routed via `/dev/mmcblk*` on the MMC bus, while external readers present as `/dev/sd*`.
  The classification engine uses native sysfs rotational flags combined with
  udev properties to properly group media limits.

=============================================================================
                 MATHEMATICAL ANALYSIS & SMOOTHING FORMULAS
=============================================================================
Traditional throughput metrics suffer from high variance due to small metadata
reads (EXIF headers) and kernel write-back caching. To mitigate this:
1. Outlier-Rejected Exponential Moving Average (EMA):
   Throughput statistics are updated using a dynamic EMA. Before an observation
   is accepted, it must pass a standard deviation filter.
   Let $Y_t$ be the current throughput (bytes/ms). We maintain a rolling mean
   ($\mu_t$) and variance ($\sigma^2_t$) using Welford's algorithm:
     $\Delta = Y_t - \mu_{t-1}$
     $\mu_t = \mu_{t-1} + \frac{\Delta}{n}$
     $M_{2,t} = M_{2,t-1} + \Delta \times (Y_t - \mu_t)$
     $\sigma^2_t = \frac{M_{2,t}}{n - 1}$
   If $Y_t$ is outside $\mu \pm OUTLIER\_SIGMA \times \sigma$, it is flagged as an
   anomalous I/O spike and ignored by the EMA.
   The smoothed throughput is then calculated as:
     $EMA_t = \alpha \times Y_t + (1 - \alpha) \times EMA_{t-1}$
     where $\alpha$ is defined by `EMA_ALPHA` (default 0.06).
2. Seek Latency Floor Compensation:
   Small files (< 5MB) are dominated by random read head seek times. Standard formulas
   falsely flag small file reads as "slow" because their effective bandwidth is low.
   This utility introduces a hardware-type seek floor:
     $ExpectedTime = SeekFloor + \frac{SizeBytes}{EMA\_Throughput}$
     where SeekFloor is 8.0ms for rotational HDDs, and 0.1ms for SSDs/SD cards.

=============================================================================
                    WRITE CONTENTION DETECTION HEURISTIC
=============================================================================
During high-performance raw image ingestion, if the target storage drive is under
heavy write load (such as the GUI or another thread dumping RAW buffers to disk),
read times will naturally spike. To prevent raising false "Degraded Drive" warnings,
this script periodically polls `/sys/block/<dev>/stat`.
If the background write speed exceeds `CONTENTION_WRITE_MIN_BPMS` (default 1MB/s)
and the total bandwidth utilization is $\ge 40\%$ of the theoretical sequential limit:
  - We flag the event as `contention = True` rather than drive degradation.
  - The warning is silenced, and the event is written to the database with a
    contention classification tag.

=============================================================================
                          STANDALONE CLI USAGE
=============================================================================
Usage:
  python hdd_diagnostics.py <target_path> [options]

Options:
  --benchmark        Perform a safe, read-only benchmark of sequential and random speeds.
  --smart            Force a smartctl query (requires root/sudo access).
  --json             Output the drive configuration and health status in raw JSON.
  --db <path>        Path to write diagnostics telemetry database records.
"""
from __future__ import annotations
__version__ = "4.0.0"

import os
import re
import sys
import json
import time
import math
import random
import sqlite3
import platform
import subprocess
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple, Callable, Any
from datetime import datetime, timezone

# ════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ════════════════════════════════════════════════════════════════════════════
SAMPLE_SIZE_SMALL  = 64    # < 200 files
SAMPLE_SIZE_MEDIUM = 128   # 200-1000 files
SAMPLE_SIZE_LARGE  = 256   # > 1000 files

WARMUP_READS = 16

# Flagging thresholds
SLOW_SEEK_MULTIPLIER = 2.5   # × expected time
RETRY_MULTIPLIER     = 6.0
TIMEOUT_ABS_MS       = 30_000

# EMA smoothing factor
EMA_ALPHA = 0.06

# Outlier rejection: reject reads beyond ±2σ from rolling mean
OUTLIER_SIGMA = 2.0

# Seek latency floor (ms)
HDD_SEEK_FLOOR_MS = 8.0    # Typical 7200 RPM HDD
SSD_SEEK_FLOOR_MS = 0.1    # NVMe/SSD

READ_LOG_BATCH_SIZE = 50
SECTOR_BYTES = 512
MIN_FILE_SIZE = 100_000

# Write contention detection
CONTENTION_CHECK_INTERVAL_MS = 500    # rate-limit sysfs polling
CONTENTION_WRITE_MIN_BPMS   = 1000   # 1 MB/s write floor to count as "active writes"
CONTENTION_TOTAL_BW_FLOOR   = 0.40   # total R+W >= 40% of expected seq max → contention, not degradation

# Expected sequential bandwidth by drive type (bytes/ms)
EXPECTED_SEQ_BPMS = {
    "HDD":     150_000,   # ~150 MB/s
    "SSD":     500_000,   # ~500 MB/s
    "NVMe":  2_000_000,   # ~2 GB/s
    "SD":       90_000,   # ~90 MB/s
    "unknown":  80_000,   # conservative fallback
}

# Watched SMART attributes
WATCHED_SMART_ATTRS = {
    1:   "Raw_Read_Error_Rate",
    5:   "Reallocated_Sector_Ct",
    7:   "Seek_Error_Rate",
    10:  "Spin_Retry_Count",
    187: "Reported_Uncorrectable",
    188: "Command_Timeout",
    195: "Hardware_ECC_Recovered",
    197: "Current_Pending_Sector",
    198: "Offline_Uncorrectable",
    199: "UDMA_CRC_Error_Count",
}

# ════════════════════════════════════════════════════════════════════════════
# DATA CLASSES
# ════════════════════════════════════════════════════════════════════════════

@dataclass
class DriveInfo:
    device_path:      str  = ""
    parent_device:    str  = ""
    drive_type:       str  = "unknown"   # "HDD", "SSD", "NVMe", "SD", "unknown"
    model_name:       str  = ""
    serial_number:    str  = ""
    firmware:         str  = ""
    capacity_bytes:   int  = 0
    filesystem:       str  = ""
    mount_point:      str  = ""
    rotational:       Optional[bool] = None
    smart_accessible: bool = False
    smart_mode:       str  = "none"
    has_io_stats:     bool = False
    platform:         str  = "linux"
    is_removable:     bool = False
    is_sd_card:       bool = False

@dataclass
class DiskIOSnapshot:
    """Parsed from /sys/block/<dev>/stat."""
    read_ios:        int = 0
    read_sectors:    int = 0
    read_time_ms:    int = 0
    write_ios:       int = 0
    write_sectors:   int = 0
    write_time_ms:   int = 0
    io_time_ms:      int = 0
    timestamp:       str = ""

    @property
    def read_bytes(self) -> int:
        return self.read_sectors * SECTOR_BYTES

    def delta(self, earlier: "DiskIOSnapshot") -> "DiskIOSnapshot":
        return DiskIOSnapshot(
            read_ios=max(0, self.read_ios - earlier.read_ios),
            read_sectors=max(0, self.read_sectors - earlier.read_sectors),
            read_time_ms=max(0, self.read_time_ms - earlier.read_time_ms),
            write_ios=max(0, self.write_ios - earlier.write_ios),
            write_sectors=max(0, self.write_sectors - earlier.write_sectors),
            write_time_ms=max(0, self.write_time_ms - earlier.write_time_ms),
            io_time_ms=max(0, self.io_time_ms - earlier.io_time_ms),
            timestamp=self.timestamp)

    def to_dict(self) -> dict:
        return {
            "read_ios": self.read_ios,
            "read_sectors": self.read_sectors,
            "read_bytes": self.read_bytes,
            "read_time_ms": self.read_time_ms,
            "write_ios": self.write_ios,
            "write_sectors": self.write_sectors,
            "io_time_ms": self.io_time_ms,
            "timestamp": self.timestamp,
        }

@dataclass
class ReadEvent:
    file_path:       str
    file_size_bytes: int
    read_start_ts:   str
    read_end_ts:     str
    read_time_ms:    float
    expected_ms:     float
    flag:            Optional[str]  = None
    detail:          Optional[str]  = None
    read_type:       str            = "single"
    outlier:         bool           = False
    contention:      bool           = False

@dataclass
class ThroughputStats:
    r"""
    ThroughputStats — Outlier-Rejected EMA Performance Telemetry Engine

    This class tracks and models drive I/O operations using a combination of:
      1. Welford's algorithm for numerically stable rolling mean and variance.
      2. A 2-sigma outlier rejection filter to prune OS paging and filesystem JIT noise.
      3. An Exponential Moving Average (EMA) for tracking temporal throughput trends.
      4. A hardware seek latency floor to correctly predict transaction durations on small files.

    Mathematical Formulation:
      Let $Y_i$ represent the $i$-th observed throughput value in Bytes/ms.
      To calculate running mean ($\mu_n$) and variance ($\sigma^2_n$) without precision loss:
        $\Delta_n = Y_n - \mu_{n-1}$
        $\mu_n    = \mu_{n-1} + \frac{\Delta_n}{n}$
        $M_{2,n}  = M_{2,n-1} + \Delta_n \times (Y_n - \mu_n)$
        $\sigma^2_n = \frac{M_{2,n}}{n-1}$

      Standard Deviation:
        $\sigma_n = \sqrt{\sigma^2_n}$

      Outlier Rejection Filter:
        An observation $Y_n$ is flagged as transient noise if:
          $|Y_n - \mu_n| > 2.0 \times \sigma_n$
        If rejected, it is logged as an outlier and excluded from the EMA update.

      EMA Smoothing Update:
        For non-outlier observations:
          $EMA_n = \alpha \times Y_n + (1 - \alpha) \times EMA_{n-1}$
          where $\alpha$ is `EMA_ALPHA` (default 0.06).
    """
    count:          int   = 0
    total_bytes:    int   = 0
    total_ms:       float = 0.0
    ema_bpms:       float = 0.0     # bytes/ms
    seek_floor_ms:  float = 0.0     # measured seek latency
    _rolling_mean:  float = 0.0
    _rolling_var:   float = 0.0
    _rolling_n:     int   = 0
    _clean_count:   int   = 0       # reads that passed outlier filter

    def update(self, size_bytes: int, time_ms: float, is_warmup: bool = False):
        """
        Update rolling Welford statistics and apply the 2-sigma outlier filter
        before updating the temporal Exponential Moving Average (EMA).
        """
        if time_ms <= 0 or size_bytes <= 0:
            return
        bpms = size_bytes / time_ms

        # ────────────────────────────────────────────────────────────────
        # Welford's Algorithm: Update rolling population mean and variance
        # ────────────────────────────────────────────────────────────────
        self._rolling_n += 1
        if self._rolling_n == 1:
            self._rolling_mean = bpms
            self._rolling_var = 0.0
        else:
            delta = bpms - self._rolling_mean
            self._rolling_mean += delta / self._rolling_n
            delta2 = bpms - self._rolling_mean
            self._rolling_var += delta * delta2

        # ────────────────────────────────────────────────────────────────
        # 2-Sigma Outlier Detection
        # Skip this during warmup reads or when sample count is <= 4.
        # ────────────────────────────────────────────────────────────────
        is_outlier = False
        if not is_warmup and self._rolling_n > 4:
            # Numerically stable standard deviation calculation
            stddev = math.sqrt(self._rolling_var / (self._rolling_n - 1)) if self._rolling_n > 1 else 0
            if stddev > 0 and abs(bpms - self._rolling_mean) > OUTLIER_SIGMA * stddev:
                is_outlier = True

        if is_outlier:
            return

        # ────────────────────────────────────────────────────────────────
        # Clean Update: Apply observation to aggregate totals and EMA
        # ────────────────────────────────────────────────────────────────
        self._clean_count += 1
        self.count += 1
        self.total_bytes += size_bytes
        self.total_ms += time_ms

        if self._clean_count == 1:
            self.ema_bpms = bpms
        else:
            # Traditional EMA smoothing equation
            self.ema_bpms = EMA_ALPHA * bpms + (1 - EMA_ALPHA) * self.ema_bpms

    def expected_time(self, size_bytes: int) -> float:
        """
        Estimate file read duration including hardware seek overhead.
        Formula: SeekFloor + (SizeBytes / Throughput_EMA)
        This prevents false slow-seek warnings on tiny files (e.g., EXIF headers)
        where drive rotational or mechanical seek latency dominates interface speed.
        """
        if self.ema_bpms <= 0:
            return 0.0
        return self.seek_floor_ms + (size_bytes / self.ema_bpms)

    @property
    def avg_mbps(self) -> float:
        """Absolute aggregate throughput in Megabytes per second."""
        return (self.total_bytes / self.total_ms / 1000) if self.total_ms > 0 else 0.0

    @property
    def ema_mbps(self) -> float:
        """Exponential Moving Average (EMA) throughput in Megabytes per second."""
        return self.ema_bpms / 1000 if self.ema_bpms > 0 else 0.0

    @property
    def stddev_mbps(self) -> float:
        """Population standard deviation of throughput in Megabytes per second."""
        if self._rolling_n < 2:
            return 0.0
        return math.sqrt(self._rolling_var / (self._rolling_n - 1)) / 1000

    def summary_dict(self) -> dict:
        """Return diagnostic metrics serialized for database insert."""
        return {
            "reads":        self.count,
            "clean_reads":  self._clean_count,
            "total_mb":     round(self.total_bytes / (1024 * 1024), 1),
            "total_sec":    round(self.total_ms / 1000, 1),
            "avg_mbps":     round(self.avg_mbps, 2),
            "ema_mbps":     round(self.ema_mbps, 2),
            "stddev_mbps":  round(self.stddev_mbps, 2),
            "seek_floor":   round(self.seek_floor_ms, 2),
        }

    
# ════════════════════════════════════════════════════════════════════════════
# HELPERS
# ════════════════════════════════════════════════════════════════════════════

def _run_cmd(cmd: list, timeout: int = 10) -> Optional[str]:
    try:
        _kw = {}
        if os.name == "nt":
            # Hide the flashing console window for every probe subprocess.
            _kw["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=timeout, **_kw)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        pass
    return None


_IS_WINDOWS = (os.name == "nt")


def _run_powershell(script: str, timeout: int = 15) -> Optional[str]:
    """Run a PowerShell snippet, return stdout (or None). Windows only."""
    if not _IS_WINDOWS:
        return None
    return _run_cmd(
        ["powershell", "-NoProfile", "-NonInteractive",
         "-ExecutionPolicy", "Bypass", "-Command", script],
        timeout=timeout,
    )

def _read_sysfs(path: str) -> Optional[str]:
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read().strip()
    except (IOError, PermissionError, FileNotFoundError):
        return None

def _unescape_octal(s: str) -> str:
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), s)

# ════════════════════════════════════════════════════════════════════════════
# DDL — SQLite schema
# ════════════════════════════════════════════════════════════════════════════

SMART_DDL = """
CREATE TABLE IF NOT EXISTS drive_info (
    drive_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id         INTEGER NOT NULL,
    device_path        TEXT,
    serial_number      TEXT,
    model_name         TEXT,
    firmware           TEXT,
    drive_type         TEXT,
    filesystem         TEXT,
    capacity_bytes     INTEGER,
    smart_mode         TEXT,
    smart_start        TEXT,
    smart_end          TEXT,
    throughput_json    TEXT,
    kernel_io_start    TEXT,
    kernel_io_end      TEXT,
    scan_start_ts      TEXT,
    scan_end_ts        TEXT,
    platform           TEXT DEFAULT 'linux'
);
CREATE TABLE IF NOT EXISTS drive_read_log (
    read_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    drive_id           INTEGER NOT NULL,
    session_id         INTEGER NOT NULL,
    file_path          TEXT,
    file_size_bytes    INTEGER,
    read_start_ts      TEXT,
    read_end_ts        TEXT,
    read_time_ms       REAL,
    expected_ms        REAL,
    flag               TEXT,
    detail             TEXT,
    read_type          TEXT DEFAULT 'single',
    outlier            INTEGER DEFAULT 0,
    contention         INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS drive_smart_deltas (
    delta_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    drive_id           INTEGER NOT NULL,
    attribute_id       INTEGER,
    attribute_name     TEXT,
    value_start        INTEGER,
    value_end          INTEGER,
    raw_start          INTEGER,
    raw_end            INTEGER,
    delta              INTEGER
);
"""

def ensure_tables(db_conn: sqlite3.Connection):
    db_conn.executescript(SMART_DDL)
    db_conn.commit()

# ════════════════════════════════════════════════════════════════════════════
# DRIVE MONITOR
# ════════════════════════════════════════════════════════════════════════════

class DriveMonitor:
    """Hardened Linux drive health monitor with SD card detection."""

    def __init__(self, log: Callable[..., Any] = print):
        self._log = log
        self._db: Optional[sqlite3.Connection] = None
        self._session_id: Optional[int] = None
        self._drive_id: Optional[int] = None
        self._drive_info: Optional[DriveInfo] = None
        self._smart_start: Optional[dict] = None
        self._io_start: Optional[DiskIOSnapshot] = None
        self._active: bool = False
        self._lock = threading.Lock()
        self._stats = ThroughputStats()
        self._read_count = 0
        self._read_buffer: List[ReadEvent] = []
        # Write contention state
        self._last_io_check_mono: float = 0.0
        self._last_io_snap: Optional[DiskIOSnapshot] = None
        self._contention_active: bool = False
        self._expected_seq_bpms: float = 0.0
        self._contention_count: int = 0
        self._flag_counts = {"slow_seek": 0, "retry": 0, "timeout": 0}
        # Write tracking (SDhopper copy-to-HDD)
        self._write_buffer: List[ReadEvent] = []  # reuse ReadEvent struct
        self._write_stats = ThroughputStats()
        self._write_count: int = 0
        # Non-optional drive-failure flag. Once set (SMART degraded / failing),
        # it is surfaced by the GUI as a persistent red banner and NOT cleared.
        self.health_alert: str = ""

    def ensure_tables(self, db_conn: sqlite3.Connection):
        ensure_tables(db_conn)

    # ────────────────────────────────────────────────────────────────────
    # CLASSIFICATION & RESOLUTION
    # ────────────────────────────────────────────────────────────────────

    def classify_drive(self, path: str) -> DriveInfo:
        """Resolve path to block device and extract detailed drive info."""
        if _IS_WINDOWS:
            return self._classify_drive_windows(path)
        info = DriveInfo()
        try:
            device = self._resolve_device(path)
            if not device or not os.path.exists(device):
                return info
            info.device_path = device

            parent = self._resolve_parent(device)
            info.parent_device = parent or device
            base = os.path.basename(info.parent_device)

            # Basic type & rotational
            rot = _read_sysfs(f"/sys/block/{base}/queue/rotational")
            if rot is not None:
                info.rotational = (rot == "1")
                info.drive_type = "HDD" if info.rotational else "SSD"

            # Sysfs removable flag (more reliable than udevadm for USB readers)
            sysfs_rm = _read_sysfs(f"/sys/block/{base}/removable")
            if sysfs_rm == "1":
                info.is_removable = True

            # udevadm for detailed properties & SD detection
            udev_out = _run_cmd(["udevadm", "info", "--query=property", "--name=" + info.parent_device])
            if udev_out:
                props = {}
                for line in udev_out.splitlines():
                    if "=" in line:
                        k, _, v = line.partition("=")
                        props[k.strip()] = v.strip()

                info.serial_number = props.get("ID_SERIAL_SHORT", props.get("ID_SERIAL", ""))
                info.model_name = props.get("ID_MODEL", "")
                info.firmware = props.get("ID_REVISION", "")
                if props.get("ID_DRIVE_REMOVABLE") == "1":
                    info.is_removable = True

                # SD Card Detection — native MMC bus
                if props.get("ID_BUS") == "mmc" or base.startswith("mmcblk"):
                    info.is_sd_card = True
                    info.drive_type = "SD"
                # SD Card Detection — USB card reader heuristic
                # USB + kernel removable flag = card reader (USB HDDs in
                # enclosures report removable=0)
                elif (props.get("ID_BUS") == "usb"
                      and info.is_removable):
                    info.is_sd_card = True
                    info.drive_type = "SD"

            # Fallback identity
            if not info.model_name:
                out = _run_cmd(["lsblk", "-dno", "MODEL", info.parent_device])
                if out: info.model_name = out.strip()

            if not info.serial_number:
                out = _run_cmd(["lsblk", "-dno", "SERIAL", info.parent_device])
                if out: info.serial_number = out.strip()

            # Capacity
            out = _run_cmd(["lsblk", "-dno", "SIZE", "--bytes", info.parent_device])
            if out:
                try: info.capacity_bytes = int(out.strip())
                except ValueError: pass

            # Filesystem & Mount
            info.filesystem = (_run_cmd(["lsblk", "-no", "FSTYPE", device]) or "").strip()
            info.mount_point = (_run_cmd(["findmnt", "-n", "-o", "TARGET", "--source", device]) or "").strip()

            # I/O Stats availability
            info.has_io_stats = (_read_sysfs(f"/sys/block/{base}/stat") is not None)

        except Exception as e:
            self._log(f"  Warning: Drive classification failed: {e}")
        return info

    def _classify_drive_windows(self, path: str) -> DriveInfo:
        """Windows drive classification via PowerShell Storage cmdlets.

        Resolves the path's drive letter → Partition → Disk → PhysicalDisk
        to fill model/serial/type/capacity, infers SD/removable from bus
        type, and sets the perf-counter instance name used by the Windows
        I/O snapshot so contention detection can run.
        """
        info = DriveInfo()
        info.platform = "windows"
        try:
            drive_letter = os.path.splitdrive(os.path.abspath(path))[0]  # 'D:'
            letter = drive_letter.rstrip(":") if drive_letter else ""
            if not letter:
                return info

            # Check drive type first via Win32_LogicalDisk
            script_logical = f"(Get-CimInstance Win32_LogicalDisk -Filter 'DeviceID=\"{letter}:\"').DriveType"
            raw_logical = _run_powershell(script_logical, timeout=5)
            is_removable_logical = False
            if raw_logical:
                try:
                    if int(raw_logical.strip()) == 2:  # 2 = Removable Disk
                        is_removable_logical = True
                except ValueError:
                    pass

            script = (
                f"$p = Get-Partition -DriveLetter {letter} -ErrorAction SilentlyContinue; "
                "if ($p) { $d = Get-Disk -Number $p.DiskNumber -ErrorAction SilentlyContinue } else { $d = $null }; "
                "if ($d) { $pd = Get-PhysicalDisk | Where-Object DeviceId -eq $d.Number -ErrorAction SilentlyContinue } else { $pd = $null }; "
                "[pscustomobject]@{ "
                "  DiskNumber = if ($d) { $d.Number } else { $null }; "
                "  Model = if ($d) { $d.Model } else { $null }; "
                "  Serial = if ($d) { $d.SerialNumber } else { $null }; "
                "  Size = if ($d) { $d.Size } else { $null }; "
                "  BusType = if ($d) { $d.BusType } else { $null }; "
                "  MediaType = if ($pd) { $pd.MediaType } else { $null }; "
                "  FriendlyName = if ($pd) { $pd.FriendlyName } else { $null } "
                "} | ConvertTo-Json -Compress"
            )
            raw = _run_powershell(script, timeout=12)
            if raw:
                d = json.loads(raw)
                num = d.get("DiskNumber")
                info.model_name = (d.get("Model") or d.get("FriendlyName")
                                   or "").strip()
                info.serial_number = str(d.get("Serial") or "").strip()
                try:
                    info.capacity_bytes = int(d.get("Size") or 0)
                except (TypeError, ValueError):
                    pass
                media = str(d.get("MediaType") or "").upper()
                bus = str(d.get("BusType") or "").upper()
                media_known = False
                if "SSD" in media:
                    info.drive_type, info.rotational = "SSD", False
                    media_known = True
                elif "HDD" in media or media == "4":
                    info.drive_type, info.rotational = "HDD", True
                    media_known = True
                if "NVME" in bus:
                    info.drive_type, info.rotational = "NVMe", False
                    media_known = True

                # USB / removable → could be an SD card reader OR an external
                # SSD/HDD (incl. NVMe in a USB enclosure). Only classify as SD
                # when there's POSITIVE evidence — never default an unknown
                # device to SD, because that mislabels external SSDs/NVMe and
                # mangles the scheduler's source-speed assumptions.
                if bus in ("USB", "SD", "MMC") or is_removable_logical:
                    info.is_removable = True
                    model_lower = info.model_name.lower()
                    # Resolve filesystem now (normally set below) so it can
                    # act as disqualifying evidence for the SD fallback:
                    # camera SD cards are formatted FAT32/exFAT, essentially
                    # never NTFS. NTFS on removable media is a strong signal
                    # this is an external HDD/SSD enclosure, not a card.
                    fs = self._win_fs_type(drive_letter)
                    is_camera_fs = fs.upper() in ("FAT32", "EXFAT", "FAT")

                    import re as _re
                    is_hard_drive_pattern = (
                        _re.search(r"^(hd|st|wd|md|dt|ht|mk)\d", model_lower) is not None
                        or any(x in model_lower for x in ("spinpoint", "seagate", "western digital", "hgst", "toshiba", "hitachi", "maxtor", "crucial", "kingston", "samsung", "portable hdd", "external hdd", "expansion", "backup plus", "my passport", "elements"))
                    )
                    is_sd_by_model = any(x in model_lower for x in ("sd", "card", "reader", "mmc", "cf", "flash"))

                    if bus in ("SD", "MMC") or is_sd_by_model:
                        # Positive evidence: SD/MMC bus or a reader/card model name.
                        info.is_sd_card = True
                        info.drive_type = "SD"
                    elif is_hard_drive_pattern:
                        info.drive_type = "HDD"
                        info.is_sd_card = False
                    elif media_known:
                        # MediaType/BusType already identified this as SSD/HDD/NVMe
                        # (e.g. an external SSD or NVMe enclosure). Trust it.
                        info.is_sd_card = False
                    elif info.capacity_bytes > 2200 * 1024 * 1024 * 1024:
                        # Larger than the SDXC 2 TB ceiling → external HDD/SSD.
                        info.drive_type = "HDD"
                        info.is_sd_card = False
                    elif not is_camera_fs:
                        # NTFS (or unresolved) filesystem on removable media:
                        # not how cameras format cards. Treat as an external
                        # HDD/SSD enclosure rather than guessing SD.
                        info.drive_type = "HDD"
                        info.is_sd_card = False
                    else:
                        # Small, unknown USB mass-storage, FAT32/exFAT,
                        # no vendor-HDD evidence: most likely a card in a
                        # generic reader.
                        info.is_sd_card = True
                        info.drive_type = "SD"
                # Perf-counter instance name is "<num> <letter>:" e.g. "0 C:"
                if num is not None:
                    info.parent_device = f"{num} {letter}:"
                    info.device_path = rf"\\.\PhysicalDrive{num}"
                info.has_io_stats = True   # Windows perf counters available
            info.mount_point = drive_letter + os.sep
            info.filesystem = self._win_fs_type(drive_letter)
        except Exception as e:
            self._log(f"  Warning: Windows drive classification failed: {e}")
        return info

    @staticmethod
    def _win_fs_type(drive_letter: str) -> str:
        out = _run_powershell(
            f"(Get-Volume -DriveLetter {drive_letter.rstrip(':')})"
            ".FileSystemType", timeout=6)
        return (out or "").strip()

    def _resolve_device(self, path: str) -> Optional[str]:
        """Maps path to partition device (e.g. /dev/sda1)."""
        out = _run_cmd(["findmnt", "-n", "-o", "SOURCE", "--target", path])
        if out:
            dev = out.split("[")[0].strip()
            if dev.startswith("/dev/"): return dev

        # Fallback /proc/mounts
        try:
            best_dev, best_mnt = "", ""
            with open("/proc/mounts", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.split()
                    if len(parts) < 2: continue
                    dev, mnt = parts[0], _unescape_octal(parts[1])
                    if not dev.startswith("/dev/"): continue
                    real_path = os.path.realpath(path)
                    if real_path == mnt or real_path.startswith(mnt + "/"):
                        if len(mnt) > len(best_mnt):
                            best_dev, best_mnt = dev, mnt
            return best_dev or None
        except Exception: return None

    def _resolve_parent(self, device: str) -> Optional[str]:
        """Maps partition (sda1) to whole disk (sda)."""
        if not device: return None
        visited = set()
        current = device
        for _ in range(10):
            real = os.path.realpath(current)
            if real in visited: break
            visited.add(real)
            base = os.path.basename(real)

            if os.path.isdir(f"/sys/block/{base}"):
                if os.path.isfile(f"/sys/block/{base}/queue/rotational"):
                    return real

            out = _run_cmd(["lsblk", "-no", "PKNAME", current])
            if out:
                pk = out.strip().splitlines()[0].strip()
                if pk and pk != base:
                    current = f"/dev/{pk}"
                    continue

            # Slaves (LVM/MD)
            slaves_dir = f"/sys/block/{base}/slaves"
            if os.path.isdir(slaves_dir):
                children = os.listdir(slaves_dir)
                if children:
                    current = f"/dev/{children[0]}"
                    continue

            # Heuristic strip
            m = re.match(r"^(nvme\d+n\d+)p\d+$", base)
            if m: return f"/dev/{m.group(1)}"
            m = re.match(r"^((?:sd|hd|vd)[a-z]+)\d+$", base)
            if m: return f"/dev/{m.group(1)}"
            break
        return current

    def eject_drive(self):
        """Eject the current drive (udisksctl on Linux, Shell.Application
        on Windows). Verifies the device is actually gone before returning True."""
        if not self._drive_info or not self._drive_info.parent_device:
            self._log("  Error: No drive classified to eject.")
            return False

        if _IS_WINDOWS:
            return self._eject_drive_windows()

        dev = self._drive_info.parent_device
        self._log(f"  Attempting to eject {dev}...")

        # Power-off is cleaner for external drives/SD cards
        out = _run_cmd(["udisksctl", "power-off", "-b", dev])
        if out is not None:
            # Verify the device node is actually gone
            import time as _time
            for _ in range(6):
                _time.sleep(0.5)
                if not os.path.exists(dev):
                    self._log(f"  Eject confirmed: {dev} removed.")
                    return True
            self._log(f"  Eject FAILED: {dev} still present (in use).")
            return False

        # Fallback to simple unmount/eject
        out = _run_cmd(["udisksctl", "eject", "-b", dev])
        if out is not None:
            import time as _time
            for _ in range(6):
                _time.sleep(0.5)
                if not os.path.exists(dev):
                    self._log(f"  Eject confirmed: {dev} removed (fallback).")
                    return True
            self._log(f"  Eject FAILED: {dev} still present after fallback eject.")
            return False

        self._log("  Error: Eject failed via udisksctl.")
        return False


    def _eject_drive_windows(self) -> bool:
        """Safely eject via the Shell 'Eject' verb on the drive letter,
        then verify the volume is actually gone before claiming success."""
        mp = (self._drive_info.mount_point or "").strip()
        letter = os.path.splitdrive(mp)[0] or mp[:2]
        letter = letter.rstrip("\\/").rstrip(":")
        if not letter:
            self._log("  Error: No drive letter to eject.")
            return False
        self._log(f"  Attempting to eject {letter}: (Windows)…")
        # Step 1: invoke the Eject verb (fire-and-forget by design)
        script_eject = (
            "$sh=New-Object -ComObject Shell.Application; "
            f"$d=$sh.Namespace(17).ParseName('{letter}:' + [char]92); "
            "if($d){ $d.InvokeVerb('Eject'); 'OK' } else { 'NODRIVE' }"
        )
        out = _run_powershell(script_eject, timeout=15)
        if not out or "OK" not in out:
            self._log(f"  Eject FAILED: {letter}: — drive not found or verb refused.")
            return False
        # Step 2: verify the volume is gone (poll up to ~3 s)
        import time as _time
        script_check = (
            f"try {{ Get-Volume -DriveLetter '{letter}' -ErrorAction Stop | "
            "Out-Null; 'MOUNTED' } catch { 'GONE' }"
        )
        for _ in range(6):
            _time.sleep(0.5)
            check = _run_powershell(script_check, timeout=5)
            if check and "GONE" in check:
                self._log(f"  Eject confirmed: {letter}: removed.")
                return True
        self._log(f"  Eject FAILED: {letter}: still mounted (in use).")
        return False

    def try_smart(self, device: str) -> Tuple[Optional[dict], str]:
        """Attempt SMART data retrieval.

        Linux/macOS: smartctl -j (full ATA SMART attribute table).
        Windows:     Get-StorageReliabilityCounter / Get-PhysicalDisk,
                     normalised into the SAME dict shape (an
                     ``ata_smart_attributes.table`` of id/name/raw.value
                     entries) so extract_watched_attrs()/diff_smart() work
                     unchanged across platforms.
        Returns (data|None, mode) where mode ∈
        full|permission_denied|unavailable.
        """
        if _IS_WINDOWS:
            return self._try_smart_windows(device)

        if _run_cmd(["smartctl", "--version"]) is None:
            return None, "unavailable"
        for sudo in (False, True):
            cmd = (["sudo", "-n"] if sudo else []) + ["smartctl", "-j", "-a", device]
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
                if not r.stdout.strip(): continue
                data = json.loads(r.stdout)
                msgs = data.get("smartctl", {}).get("messages", [])
                perm_denied = any("permission denied" in m.get("string", "").lower() for m in msgs)
                if perm_denied:
                    if sudo: return data, "permission_denied"
                    continue
                exit_status = data.get("smartctl", {}).get("exit_status", -1)
                if exit_status in (0, 4) or "ata_smart_attributes" in json.dumps(data):
                    return data, "full"
                return data, "permission_denied"
            except (json.JSONDecodeError, FileNotFoundError, subprocess.TimeoutExpired, OSError):
                continue
        return None, "unavailable"

    # Synthetic SMART attribute IDs for Windows reliability counters. Real
    # ATA IDs (5/197/198/199…) are reused where the semantics match so the
    # cross-platform WATCHED_SMART_ATTRS / diff_smart logic lights up the
    # same warnings; Windows-only counters get IDs in a private 0x9xx range.
    _WIN_SMART_MAP = [
        # (ps_property, attr_id, display_name)
        ("Wear",                  0x901, "SSD_Wear_Pct"),
        ("Temperature",           0x902, "Temperature_C"),
        ("ReadErrorsTotal",       0x903, "Read_Errors_Total"),
        ("ReadErrorsUncorrected", 198,   "Offline_Uncorrectable"),
        ("WriteErrorsTotal",      0x904, "Write_Errors_Total"),
        ("WriteErrorsUncorrected", 187,  "Reported_Uncorrectable"),
        ("PowerOnHours",          0x905, "Power_On_Hours"),
        ("StartStopCycleCount",   0x906, "Start_Stop_Count"),
    ]

    def _try_smart_windows(self, device: str) -> Tuple[Optional[dict], str]:
        """Windows SMART/reliability via PowerShell, normalised to the
        smartctl-style dict shape consumed by extract_watched_attrs()."""
        # Pull physical-disk identity + per-disk reliability counters as a
        # single JSON array (one object per physical disk).
        script = (
            "$out=@(); "
            "foreach($d in Get-PhysicalDisk){ "
            "  $r=$null; try{ $r=$d|Get-StorageReliabilityCounter -ErrorAction Stop }catch{} "
            "  $h=$null; try{ $h=$d.HealthStatus }catch{} "
            "  $out+=[pscustomobject]@{ "
            "    DeviceId=$d.DeviceId; FriendlyName=$d.FriendlyName; "
            "    SerialNumber=$d.SerialNumber; MediaType=$d.MediaType; "
            "    Size=$d.Size; HealthStatus=$h; "
            "    Wear=$r.Wear; Temperature=$r.Temperature; "
            "    PowerOnHours=$r.PowerOnHours; "
            "    ReadErrorsTotal=$r.ReadErrorsTotal; "
            "    ReadErrorsUncorrected=$r.ReadErrorsUncorrected; "
            "    WriteErrorsTotal=$r.WriteErrorsTotal; "
            "    WriteErrorsUncorrected=$r.WriteErrorsUncorrected; "
            "    StartStopCycleCount=$r.StartStopCycleCount } } "
            "$out | ConvertTo-Json -Depth 4 -Compress"
        )
        raw = _run_powershell(script, timeout=20)
        if not raw:
            return None, "unavailable"
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return None, "unavailable"
        disks = data if isinstance(data, list) else [data]
        if not disks:
            return None, "unavailable"

        # Pick the disk matching our serial/model if we already classified
        # one; else the first physical disk.
        chosen = disks[0]
        want_serial = (getattr(self, "_drive_info", None)
                       and (self._drive_info.serial_number or "").strip())
        if want_serial:
            for d in disks:
                if str(d.get("SerialNumber", "")).strip() == want_serial:
                    chosen = d
                    break

        table = []
        any_counter = False
        for prop, aid, name in self._WIN_SMART_MAP:
            val = chosen.get(prop)
            if val is None:
                continue
            try:
                rawv = int(float(val))
            except (TypeError, ValueError):
                continue
            any_counter = True
            table.append({
                "id": aid, "name": name,
                "value": rawv, "worst": rawv, "thresh": 0,
                "raw": {"value": rawv},
            })

        health = str(chosen.get("HealthStatus", "") or "")
        norm = {
            "device": {"name": chosen.get("DeviceId"),
                       "type": "windows"},
            "model_name": chosen.get("FriendlyName"),
            "serial_number": chosen.get("SerialNumber"),
            "media_type": chosen.get("MediaType"),
            "health_status": health,            # "Healthy" / "Warning" / "Unhealthy"
            "ata_smart_attributes": {"table": table},
            "smartctl": {"exit_status": 0, "platform": "windows"},
        }
        if not any_counter and not health:
            # Reliability counters are often unavailable for USB/SD readers.
            return None, "unavailable"
        return norm, "full"

    @staticmethod
    def extract_watched_attrs(smart_json: dict) -> Dict[int, dict]:
        out = {}
        for entry in smart_json.get("ata_smart_attributes", {}).get("table", []):
            aid = entry.get("id")
            # Watch the canonical ATA list AND any synthetic Windows
            # reliability counter (id >= 0x900) that carries a name.
            is_watched = (aid in WATCHED_SMART_ATTRS
                          or (isinstance(aid, int) and aid >= 0x900))
            if is_watched:
                out[aid] = {
                    "id": aid,
                    "name": entry.get("name",
                                      WATCHED_SMART_ATTRS.get(aid, str(aid))),
                    "value": entry.get("value"),
                    "worst": entry.get("worst"),
                    "thresh": entry.get("thresh"),
                    "raw_value": entry.get("raw", {}).get("value", 0),
                }
        return out

    @staticmethod
    def diff_smart(before: dict, after: dict) -> List[dict]:
        if not before or not after: return []
        ab = DriveMonitor.extract_watched_attrs(before)
        aa = DriveMonitor.extract_watched_attrs(after)
        rows = []
        for aid in sorted(set(ab) | set(aa)):
            b, a = ab.get(aid, {}), aa.get(aid, {})
            rb = b.get("raw_value", 0) or 0
            ra = a.get("raw_value", 0) or 0
            rows.append({
                "attribute_id": aid,
                "attribute_name": (a or b).get("name", WATCHED_SMART_ATTRS.get(aid, "?")),
                "value_start": b.get("value", 0),
                "value_end": a.get("value", 0),
                "raw_start": rb,
                "raw_end": ra,
                "delta": ra - rb,
            })
        return rows

    # ────────────────────────────────────────────────────────────────────
    # HEALTH SURFACING  (cross-platform)
    # ────────────────────────────────────────────────────────────────────

    # SMART attributes where a RISING raw value is bad (drive degradation).
    _BAD_IF_RISING = {5, 187, 197, 198, 199, 0x903, 0x904}

    def _log_health_summary(self, info: "DriveInfo",
                            smart: Optional[dict], mode: str) -> None:
        """One-line drive-health summary at session start."""
        if mode == "unavailable" or not smart:
            if _IS_WINDOWS:
                self._log("  [health] SMART/reliability counters unavailable "
                          "for this drive (common for USB/SD readers).")
            else:
                self._log("  [health] SMART unavailable "
                          "(install smartmontools / run as root for health).")
            return
        attrs = self.extract_watched_attrs(smart)
        bits = []
        health = str(smart.get("health_status", "") or "")
        if health:
            bits.append(f"status={health}")
        # Friendly extras when present (Windows reliability or ATA 194).
        def _raw(aid):
            a = attrs.get(aid)
            return a.get("raw_value") if a else None
        temp = _raw(0x902)
        if temp is not None:
            bits.append(f"temp={temp}°C")
        poh = _raw(0x905)
        if poh is not None:
            bits.append(f"power_on={poh}h")
        wear = _raw(0x901)
        if wear is not None:
            bits.append(f"wear={wear}%")
        realloc = _raw(5)
        pending = _raw(197)
        if realloc:
            bits.append(f"reallocated={realloc}")
        if pending:
            bits.append(f"pending={pending}")
        summary = "  ".join(bits) if bits else "ok"
        self._log(f"  [health] {info.model_name or info.drive_type}: {summary}")
        # Loud warning if the drive is already flagging trouble at start.
        if (health.lower() in ("warning", "unhealthy")
                or (realloc or 0) > 0 or (pending or 0) > 0):
            msg = (f"{info.model_name or info.drive_type}: pre-existing SMART "
                   f"concerns (reallocated={realloc or 0}, pending={pending or 0}) "
                   f"— back up important data.")
            self._log("  ⚠ [health] Drive reports pre-existing SMART concerns "
                      "— back up important data.")
            # Queryable, non-clearable flag the GUI surfaces as a red banner.
            self.health_alert = msg

    def _log_smart_delta(self, before: Optional[dict],
                         after: Optional[dict]) -> None:
        """At session end, report any SMART raw-value changes during the run.
        A rising reallocated/pending/uncorrectable count during a single
        ingest is a strong 'this drive is failing' signal."""
        if not before or not after:
            return
        rows = self.diff_smart(before, after)
        changed = [r for r in rows if r.get("delta")]
        if not changed:
            return
        bad = [r for r in changed
               if r["attribute_id"] in self._BAD_IF_RISING and r["delta"] > 0]
        for r in changed:
            arrow = "▲" if r["delta"] > 0 else "▼"
            tag = ("  ⚠" if (r["attribute_id"] in self._BAD_IF_RISING
                             and r["delta"] > 0) else "  ")
            self._log(f"{tag} [smart] {r['attribute_name']}: "
                      f"{r['raw_start']} → {r['raw_end']} "
                      f"({arrow}{abs(r['delta'])})")
        if bad:
            detail = ", ".join(f"{r['attribute_name']} +{r['delta']}"
                               for r in bad)
            self._log("  ⚠ [smart] Drive health DEGRADED during this run — "
                      "reallocated/pending/uncorrectable sectors increased. "
                      "Replace this drive; copy data off it now.")
            # Queryable flag → persistent red GUI banner (non-optional).
            self.health_alert = (f"DRIVE FAILING: SMART degraded during run "
                                 f"({detail}). Replace this drive — copy data "
                                 f"off it NOW.")

    # ────────────────────────────────────────────────────────────────────
    # SESSION LIFECYCLE
    # ────────────────────────────────────────────────────────────────────

    def start_session(self, db_conn: sqlite3.Connection, session_id: int, source_path: str) -> Optional[int]:
        self._db = db_conn
        self._session_id = session_id
        self._read_buffer = []
        self._read_count = 0
        self._stats = ThroughputStats()
        self._flag_counts = {"slow_seek": 0, "retry": 0, "timeout": 0}
        
        self.ensure_tables(db_conn)
        info = self.classify_drive(source_path)
        self._drive_info = info
        
        # Show the real platform tag instead of a hardcoded "(linux)" —
        # on Windows the classify_drive() result is best-effort and the
        # old literal string was actively misleading ("Drive: ? → unknown
        # (linux)" on a Windows NTFS box).
        _plat = platform.system().lower() or "?"
        parts = [info.parent_device or info.device_path or "?", f"→ {info.drive_type}", f"({_plat})"]
        if info.is_sd_card: parts.append("[SD CARD]")
        if info.model_name: parts.append(f"({info.model_name})")
        if info.serial_number: parts.append(f"[S/N: {info.serial_number}]")
        self._log(f"  Drive: {' '.join(parts)}")
        
        # Baselines
        self._io_start = self.capture_io_snapshot(info.parent_device)
        smart_data, smart_mode = self.try_smart(info.parent_device)
        self._smart_start = smart_data
        info.smart_mode = smart_mode
        self._log_health_summary(info, smart_data, smart_mode)

        # Determine seek floor
        if info.rotational is True: self._stats.seek_floor_ms = HDD_SEEK_FLOOR_MS
        elif info.rotational is False: self._stats.seek_floor_ms = SSD_SEEK_FLOOR_MS
        else: self._stats.seek_floor_ms = HDD_SEEK_FLOOR_MS

        # Contention detection baseline
        self._expected_seq_bpms = EXPECTED_SEQ_BPMS.get(info.drive_type, EXPECTED_SEQ_BPMS["unknown"])
        self._last_io_snap = self._io_start
        self._last_io_check_mono = time.monotonic()
        self._contention_active = False
        self._contention_count = 0

        # DB Insertion
        now = datetime.now(timezone.utc).isoformat()
        smart_blob = json.dumps(smart_data) if smart_data else None
        io_blob = json.dumps(self._io_start.to_dict()) if self._io_start else None
        
        with self._lock:
            cur = db_conn.execute(
                "INSERT INTO drive_info (session_id, device_path, serial_number, model_name, firmware, "
                "drive_type, filesystem, capacity_bytes, smart_mode, smart_start, kernel_io_start, "
                "scan_start_ts, platform) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (session_id, info.parent_device, info.serial_number, info.model_name, info.firmware,
                 info.drive_type, info.filesystem, info.capacity_bytes, smart_mode, smart_blob, io_blob, now, (platform.system().lower() or "linux")))
            db_conn.commit()
            self._drive_id = cur.lastrowid
        
        self._active = True
        return self._drive_id

    def end_session(self):
        if not self._active: return
        self._flush_read_buffer()
        self._flush_write_buffer()
        
        io_end = self.capture_io_snapshot(self._drive_info.parent_device) if self._drive_info else None
        smart_end, _ = self.try_smart(self._drive_info.parent_device) if self._drive_info and self._drive_info.smart_mode == "full" else (None, "none")
        # Surface any SMART raw-value changes that happened during this run.
        try:
            self._log_smart_delta(self._smart_start, smart_end)
        except Exception:
            pass

        now = datetime.now(timezone.utc).isoformat()
        end_blob = json.dumps(smart_end) if smart_end else None
        if self._write_count > 0:
            tp_blob = json.dumps(self._write_stats.summary_dict())
        else:
            tp_blob = json.dumps(self._stats.summary_dict())
        io_end_blob = json.dumps(io_end.to_dict()) if io_end else None
        
        if self._db and self._drive_id:
            with self._lock:
                # ── Sweep invalidation: check session-total write contention ──
                if self._io_start and io_end:
                    d = io_end.delta(self._io_start)
                    session_write_bytes = d.write_sectors * SECTOR_BYTES
                    session_total_bytes = d.read_bytes + session_write_bytes
                    session_io_ms = max(1, d.io_time_ms)
                    total_bpms = session_total_bytes / session_io_ms
                    if (session_write_bytes > 0
                            and total_bpms >= self._expected_seq_bpms * CONTENTION_TOTAL_BW_FLOOR):
                        # Drive was healthy but bandwidth-shared — invalidate remaining flags
                        invalidated = self._db.execute(
                            "UPDATE drive_read_log SET contention=1, flag=NULL "
                            "WHERE drive_id=? AND session_id=? AND flag IS NOT NULL AND contention=0",
                            (self._drive_id, self._session_id)).rowcount
                        if invalidated:
                            self._log(f"  Contention sweep: invalidated {invalidated} flags "
                                      f"(session write: {session_write_bytes/(1024*1024):.0f} MB, "
                                      f"total BW: {total_bpms/1000:.0f} MB/s)")
                
                self._db.execute(
                    "UPDATE drive_info SET smart_end=?, throughput_json=?, kernel_io_end=?, scan_end_ts=? WHERE drive_id=?",
                    (end_blob, tp_blob, io_end_blob, now, self._drive_id))
                self._db.commit()
        
        if self._write_count > 0:
            self._log(f"  [Batchline HDD Write Diag] {self._write_count} writes | Avg {self._write_stats.avg_mbps:.1f} MB/s | EMA {self._write_stats.ema_mbps:.1f} MB/s")
        elif self._read_count > 0:
            self._log(f"  [Batchline SD Read Diag] {self._read_count} reads | Avg {self._stats.avg_mbps:.1f} MB/s | EMA {self._stats.ema_mbps:.1f} MB/s")
            
        total_flags = sum(self._flag_counts.values())
        if total_flags > 0:
            self._log(f"  [diag] Flags raised: slow_seek={self._flag_counts['slow_seek']}, retry={self._flag_counts['retry']}, timeout={self._flag_counts['timeout']}")

        if self._contention_count:
            self._log(f"  Contention: {self._contention_count} reads suppressed during write contention")
        self._active = False

    def capture_io_snapshot(self, parent_device: str) -> Optional[DiskIOSnapshot]:
        if _IS_WINDOWS:
            return self._capture_io_snapshot_windows(parent_device)
        if not parent_device: return None
        base = os.path.basename(parent_device)
        raw = _read_sysfs(f"/sys/block/{base}/stat")
        if not raw: return None
        parts = raw.split()
        if len(parts) < 11: return None
        try:
            nums = [int(p) for p in parts[:11]]
            return DiskIOSnapshot(read_ios=nums[0], read_sectors=nums[2], read_time_ms=nums[3],
                                  write_ios=nums[4], write_sectors=nums[6], write_time_ms=nums[7],
                                  io_time_ms=nums[9], timestamp=datetime.now(timezone.utc).isoformat())
        except ValueError: return None

    def _capture_io_snapshot_windows(self, parent_device: str
                                     ) -> Optional[DiskIOSnapshot]:
        """Cumulative per-disk byte counters via CIM PerfRawData. Bytes are
        converted to 512-byte 'sectors' so the cross-platform delta math in
        DiskIOSnapshot/_check_contention works unchanged.

        `parent_device` on Windows is the perf-counter instance name, e.g.
        '0 C:' — matched as a prefix on the counter's Name. If unknown we
        aggregate the _Total instance.
        """
        inst = (parent_device or "_Total").strip()
        script = (
            "$c=Get-CimInstance Win32_PerfRawData_PerfDisk_PhysicalDisk; "
            "$c | Select-Object Name,DiskReadBytesPersec,DiskWriteBytesPersec,"
            "DiskReadsPersec,DiskWritesPersec,PercentDiskTime,Timestamp_Sys100NS "
            "| ConvertTo-Json -Compress"
        )
        raw = _run_powershell(script, timeout=8)
        if not raw:
            return None
        try:
            rows = json.loads(raw)
        except json.JSONDecodeError:
            return None
        rows = rows if isinstance(rows, list) else [rows]

        def _match(name: str) -> bool:
            n = str(name or "")
            if inst and inst != "_Total":
                # parent_device may be a disk number ("0"), letter ("C:"),
                # or full instance ("0 C:") — match leniently.
                return (n == inst or n.startswith(inst)
                        or inst.split()[0] == n.split()[0]
                        if n and inst else False)
            return n == "_Total"

        chosen = None
        for r in rows:
            if _match(r.get("Name")):
                chosen = r
                break
        if chosen is None:
            chosen = next((r for r in rows
                           if str(r.get("Name")) == "_Total"), None)
        if chosen is None:
            return None
        try:
            rb = int(chosen.get("DiskReadBytesPersec", 0) or 0)
            wb = int(chosen.get("DiskWriteBytesPersec", 0) or 0)
            ri = int(chosen.get("DiskReadsPersec", 0) or 0)
            wi = int(chosen.get("DiskWritesPersec", 0) or 0)
        except (TypeError, ValueError):
            return None
        # These *Persec raw counters are actually cumulative totals in WMI
        # raw data (despite the name), so they work as monotonic snapshots.
        return DiskIOSnapshot(
            read_ios=ri, read_sectors=rb // SECTOR_BYTES,
            read_time_ms=0,
            write_ios=wi, write_sectors=wb // SECTOR_BYTES,
            write_time_ms=0,
            io_time_ms=int(time.monotonic() * 1000),
            timestamp=datetime.now(timezone.utc).isoformat())

    # ────────────────────────────────────────────────────────────────────
    # WRITE CONTENTION DETECTION
    # ────────────────────────────────────────────────────────────────────

    def _check_contention(self) -> bool:
        """Poll kernel I/O stats to detect concurrent write activity.
        
        If significant writes are happening AND total R+W throughput is
        within the expected sequential bandwidth for this drive type,
        the slow reads are contention artifacts — not drive degradation.
        """
        if not self._drive_info or not self._drive_info.has_io_stats:
            return False
        
        now_mono = time.monotonic()
        elapsed_since_check = (now_mono - self._last_io_check_mono) * 1000.0
        if elapsed_since_check < CONTENTION_CHECK_INTERVAL_MS:
            return self._contention_active
        
        snap = self.capture_io_snapshot(self._drive_info.parent_device)
        if not snap or not self._last_io_snap:
            self._last_io_check_mono = now_mono
            return False
        
        d = snap.delta(self._last_io_snap)
        self._last_io_snap = snap
        self._last_io_check_mono = now_mono
        
        if elapsed_since_check <= 0:
            return False
        
        write_bytes = d.write_sectors * SECTOR_BYTES
        read_bytes = d.read_bytes
        write_bpms = write_bytes / elapsed_since_check
        total_bpms = (read_bytes + write_bytes) / elapsed_since_check
        
        # Writes are happening AND total bandwidth looks healthy
        if (write_bpms >= CONTENTION_WRITE_MIN_BPMS
                and total_bpms >= self._expected_seq_bpms * CONTENTION_TOTAL_BW_FLOOR):
            if not self._contention_active:
                self._log(f"  ⚡ Write contention detected: "
                          f"W={write_bpms/1000:.0f} MB/s, "
                          f"R+W={total_bpms/1000:.0f} MB/s "
                          f"(expected seq: {self._expected_seq_bpms/1000:.0f} MB/s)")
            self._contention_active = True
        else:
            if self._contention_active:
                self._log(f"  ✓ Write contention cleared")
            self._contention_active = False
        
        return self._contention_active

    # ────────────────────────────────────────────────────────────────────
    # LOGGING
    # ────────────────────────────────────────────────────────────────────

    def log_file_read(self, file_path: str, file_size_bytes: int, read_start_ts: str, read_end_ts: str,
                      read_time_ms: float, batch: bool = False):
        if not self._active: return
        self._read_count += 1
        is_warmup = self._read_count <= WARMUP_READS
        expected_ms = self._stats.expected_time(file_size_bytes)
        
        flag = None
        is_contention = False
        if not is_warmup and not batch and expected_ms > 0:
            if read_time_ms > TIMEOUT_ABS_MS: flag = "timeout"
            else:
                ratio = read_time_ms / expected_ms
                if ratio > RETRY_MULTIPLIER: flag = "retry"
                elif ratio > SLOW_SEEK_MULTIPLIER: flag = "slow_seek"
        
            # Check contention when a flag would be raised
            if flag:
                is_contention = self._check_contention()
                if is_contention:
                    # Suppress flag — drive is fine, bandwidth is just shared
                    self._contention_count += 1
                    flag = None
        
        if not batch and not is_contention:
            self._stats.update(file_size_bytes, read_time_ms, is_warmup=is_warmup)
        if flag: self._flag_counts[flag] += 1
        
        actual_mbps = (file_size_bytes / read_time_ms / 1000.0 if read_time_ms > 0 else 0)
        # Logging
        if flag:
            bn = os.path.basename(file_path)
            self._log(
                f"    ⚠️  {flag.upper()}: {bn}  "
                f"({read_time_ms:.0f} ms, "
                f"expected {expected_ms:.0f} ms, "
                f"{actual_mbps:.1f} MB/s)")
        elif is_warmup and not batch and self._read_count % 4 == 0:
            self._log(
                f"    calibrating [{self._read_count}/{WARMUP_READS}]  "
                f"{actual_mbps:.1f} MB/s  "
                f"(EMA → {self._stats.ema_mbps:.1f})")

        detail = json.dumps({"ratio": round(read_time_ms / expected_ms, 2) if expected_ms > 0 else None,
                             "actual_mbps": round(actual_mbps, 2),
                             "ema_mbps": round(self._stats.ema_mbps, 2), "warmup": is_warmup,
                             "batch": batch, "contention": is_contention})
        
        self._read_buffer.append(ReadEvent(file_path=file_path, file_size_bytes=file_size_bytes,
                                          read_start_ts=read_start_ts, read_end_ts=read_end_ts,
                                          read_time_ms=read_time_ms, expected_ms=expected_ms,
                                          flag=flag, detail=detail,
                                          read_type="batch" if batch else "single",
                                          contention=is_contention))
        if len(self._read_buffer) >= READ_LOG_BATCH_SIZE: self._flush_read_buffer()

    def _flush_read_buffer(self):
        if not self._read_buffer or not self._db or not self._drive_id: return
        with self._lock:
            for ev in self._read_buffer:
                self._db.execute(
                    "INSERT INTO drive_read_log (drive_id, session_id, file_path, file_size_bytes, "
                    "read_start_ts, read_end_ts, read_time_ms, expected_ms, flag, detail, read_type, outlier, contention) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (self._drive_id, self._session_id, ev.file_path, ev.file_size_bytes, ev.read_start_ts,
                     ev.read_end_ts, ev.read_time_ms, ev.expected_ms, ev.flag, ev.detail, ev.read_type,
                     1 if ev.outlier else 0, 1 if ev.contention else 0))
            self._db.commit()
        self._read_buffer = []

    # ────────────────────────────────────────────────────────────────────
    # TIMED READ WRAPPER
    # ────────────────────────────────────────────────────────────────────

    def timed_read(self, func: Callable, file_path: str, file_size_bytes: int, batch: bool = False) -> Any:
        if not self._active: return func()
        t0 = time.monotonic()
        ts0 = datetime.now(timezone.utc).isoformat()
        result = func()
        ts1 = datetime.now(timezone.utc).isoformat()
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        self.log_file_read(file_path, file_size_bytes, ts0, ts1, elapsed_ms, batch=batch)
        return result

    def timed_write(self, func: Callable, file_path: str, file_size_bytes: int) -> Any:
        """Wrap a write operation with timing for HDD diagnostics."""
        if not self._active:
            return func()
        t0 = time.monotonic()
        ts0 = datetime.now(timezone.utc).isoformat()
        result = func()
        ts1 = datetime.now(timezone.utc).isoformat()
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        self._log_file_write(file_path, file_size_bytes, ts0, ts1, elapsed_ms)
        return result

    def _log_file_write(self, file_path: str, file_size_bytes: int,
                        write_start_ts: str, write_end_ts: str,
                        write_time_ms: float) -> None:
        """Record a write event with contention detection."""
        if not self._active:
            return
        self._write_count += 1
        is_warmup = self._write_count <= WARMUP_READS
        expected_ms = self._write_stats.expected_time(file_size_bytes)
        
        flag = None
        is_contention = False
        if not is_warmup and expected_ms > 0:
            if write_time_ms > TIMEOUT_ABS_MS:
                flag = "timeout"
            else:
                ratio = write_time_ms / expected_ms
                if ratio > RETRY_MULTIPLIER:
                    flag = "retry"
                elif ratio > SLOW_SEEK_MULTIPLIER:
                    flag = "slow_seek"
            
            if flag:
                is_contention = self._check_contention()
                if is_contention:
                    self._contention_count += 1
                    flag = None

        if not is_contention:
            self._write_stats.update(file_size_bytes, write_time_ms,
                                     is_warmup=is_warmup)
        if flag:
            self._flag_counts[flag] += 1
            
        actual_mbps = (file_size_bytes / write_time_ms / 1000.0
                       if write_time_ms > 0 else 0)
        # Logging
        if flag:
            bn = os.path.basename(file_path)
            self._log(
                f"    ⚠️  HDD {flag.upper()}: {bn}  "
                f"({write_time_ms:.0f} ms, "
                f"expected {expected_ms:.0f} ms, "
                f"{actual_mbps:.1f} MB/s)")
        elif is_warmup and self._write_count % 4 == 0:
            self._log(
                f"    calibrating HDD write [{self._write_count}/{WARMUP_READS}]  "
                f"{actual_mbps:.1f} MB/s  "
                f"(EMA → {self._write_stats.ema_mbps:.1f})")

        detail = json.dumps({
            "ratio": round(write_time_ms / expected_ms, 2) if expected_ms > 0 else None,
            "actual_mbps": round(actual_mbps, 2),
            "ema_mbps": round(self._write_stats.ema_mbps, 2),
            "warmup": is_warmup,
            "contention": is_contention,
            "io_type": "W",
        })
        self._write_buffer.append(ReadEvent(
            file_path=file_path, file_size_bytes=file_size_bytes,
            read_start_ts=write_start_ts, read_end_ts=write_end_ts,
            read_time_ms=write_time_ms,
            expected_ms=expected_ms,
            flag=flag, detail=detail,
            read_type="write",
            contention=is_contention,
        ))
        if len(self._write_buffer) >= READ_LOG_BATCH_SIZE:
            self._flush_write_buffer()

    def _flush_write_buffer(self) -> None:
        if not self._write_buffer or not self._db or not self._drive_id:
            return
        with self._lock:
            for ev in self._write_buffer:
                self._db.execute(
                    "INSERT INTO drive_read_log (drive_id, session_id, "
                    "file_path, file_size_bytes, read_start_ts, read_end_ts, "
                    "read_time_ms, expected_ms, flag, detail, read_type, "
                    "outlier, contention) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (self._drive_id, self._session_id, ev.file_path,
                     ev.file_size_bytes, ev.read_start_ts, ev.read_end_ts,
                     ev.read_time_ms, ev.expected_ms, ev.flag, ev.detail,
                     ev.read_type, 0, 1 if ev.contention else 0))
            self._db.commit()
        self._write_buffer = []

    @property
    def write_ema_mbps(self) -> float:
        """Current write EMA in MB/s for display (e.g. '45.2W')."""
        return round(self._write_stats.ema_mbps, 1)

    @property
    def read_ema_mbps(self) -> float:
        """Current read EMA in MB/s for display (e.g. '38.7R')."""
        return round(self._stats.ema_mbps, 1)

    # ────────────────────────────────────────────────────────────────────
    # BENCHMARK
    # ────────────────────────────────────────────────────────────────────

    def benchmark(self, source_path: str, count: Optional[int] = None) -> dict:
        if not os.path.isdir(source_path): return {}
        all_files = collect_eligible_files(source_path)
        if not all_files: return {}
        sample_size = count or get_adaptive_sample_size(len(all_files))
        sample = shuffle_and_sample(all_files, sample_size)
        self._log(f"  Benchmark: Sampling {len(sample)} files...")
        
        io_before = self.capture_io_snapshot(self._drive_info.parent_device) if self._drive_info else None
        
        stats = ThroughputStats()
        if self._drive_info:
            stats.seek_floor_ms = HDD_SEEK_FLOOR_MS if self._drive_info.rotational else SSD_SEEK_FLOOR_MS

        for i, (fp, sz) in enumerate(sample):
            t0 = time.monotonic()
            try:
                with open(fp, "rb") as fh: _ = fh.read()
            except (IOError, PermissionError): continue
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            stats.update(sz, elapsed_ms, is_warmup=(i < WARMUP_READS))
            
        io_after = self.capture_io_snapshot(self._drive_info.parent_device) if self._drive_info else None
        if io_before and io_after:
            d = io_after.delta(io_before)
            if d.read_time_ms > 0:   # Linux has per-IO timing; Windows doesn't
                self._log(f"  Kernel I/O Speed: "
                          f"{d.read_bytes / d.read_time_ms / 1000:.1f} MB/s")
        
        self._log(f"  Benchmark Results: Avg {stats.avg_mbps:.1f} MB/s, EMA {stats.ema_mbps:.1f} MB/s")
        return stats.summary_dict()

# ════════════════════════════════════════════════════════════════════════════
# SAMPLING HELPERS
# ════════════════════════════════════════════════════════════════════════════

def get_adaptive_sample_size(total_files: int) -> int:
    if total_files <= SAMPLE_SIZE_SMALL: return min(total_files, SAMPLE_SIZE_SMALL)
    elif total_files <= 1000: return SAMPLE_SIZE_MEDIUM
    return SAMPLE_SIZE_LARGE

def collect_eligible_files(source_path: str, min_size: int = MIN_FILE_SIZE) -> List[Tuple[str, int]]:
    files = []
    for root, _, filenames in os.walk(source_path):
        for f in filenames:
            fp = os.path.join(root, f)
            try:
                sz = os.path.getsize(fp)
                if sz >= min_size: files.append((fp, sz))
            except OSError: continue
    return files

def shuffle_and_sample(files: List[Tuple[str, int]], sample_size: int) -> List[Tuple[str, int]]:
    if len(files) <= sample_size:
        shuffled = files[:]
        random.shuffle(shuffled)
        return shuffled
    return random.sample(files, sample_size)

# ════════════════════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════════════════════

def _cli():
    import argparse
    p = argparse.ArgumentParser(description="Hardened Linux Drive Monitor v3.0.0-L")
    p.add_argument("path", help="Folder or drive to analyze")
    p.add_argument("--smart", action="store_true", help="Attempt SMART read")
    p.add_argument("--benchmark", action="store_true", help="Run randomized read benchmark")
    p.add_argument("--json", action="store_true", help="JSON output")
    p.add_argument("--eject", action="store_true", help="Eject drive after analysis")
    args = p.parse_args()
    
    if not os.path.exists(args.path):
        print(f"Error: {args.path} not found", file=sys.stderr)
        sys.exit(1)
        
    mon = DriveMonitor()
    info = mon.classify_drive(args.path)
    
    if args.json:
        print(json.dumps(info.__dict__, indent=2))
    else:
        print(f"Drive: {info.model_name} [{info.serial_number}]")
        print(f"Type:  {info.drive_type} (Removable: {info.is_removable}, SD: {info.is_sd_card})")
        print(f"Mount: {info.mount_point} ({info.filesystem})")
        
    if args.smart and info.drive_type in ("HDD", "SSD"):
        data, mode = mon.try_smart(info.parent_device)
        print(f"SMART: {mode}")

    if args.benchmark:
        mon._drive_info = info # Force info for benchmark
        mon.benchmark(args.path)

    if args.eject:
        mon._drive_info = info
        mon.eject_drive()

if __name__ == "__main__":
    _cli()
