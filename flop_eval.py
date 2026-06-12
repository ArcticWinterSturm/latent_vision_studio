#!/usr/bin/env python3
# =============================================================================
# flop_eval.py — GPU Capability Evaluator for SDhopper v3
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
flop_eval.py — Hardware Capability & AI Execution Modality Evaluator

=============================================================================
                          ARCHITECTURE OVERVIEW
=============================================================================
This module provides zero-runtime-cost estimation of GPU processing throughput,
memory bandwidth, and tensor core resources. It avoids costly and volatile
in-situ calibration steps by utilizing built-in lookup catalogs mapping known
GPU string patterns to official microarchitectural specifications.

These estimations are directly consumed by `local_processor.py` and `ai_process.py`
to dynamically size inference execution batches (e.g., scoring batch sizes for
CLIP, captioning batch sizes for Florence-2) to ensure maximum hardware saturation
without exceeding VRAM allocation boundaries.

=============================================================================
             NVIDIA GPU ARCHITECTURES & CORE SCHEDULING
=============================================================================
Compute Capability (major, minor) exposes the exact underlying execution logic
governing physical Streaming Multiprocessors (SMs). This script queries these
numbers via the PyTorch CUDA runtime API and maps them to physical structures:
  - Fermi (CC 2.x)       : 32 or 48 Single-Precision (SP) CUDA cores per SM.
  - Kepler (CC 3.x)      : 192 cores/SM (introducing Kepler's extreme parallelism).
  - Maxwell (CC 5.x)     : 128 cores/SM (re-engineered for superior thermal profiles).
  - Pascal (CC 6.1)      : 128 cores/SM.
  - Volta (CC 7.0)       : 64 cores/SM (featuring discrete INT32/FP32 paths + Tensor Cores).
  - Turing (CC 7.5)      : 64 cores/SM (adding RT cores and refined FP16 execution).
  - Ampere (CC 8.0/8.6)  : 64 cores/SM (A100) or 128 cores/SM (Consumer RTX 30xx).
  - Ada Lovelace (CC 8.9): 128 cores/SM (RTX 40xx, Ada execution layout).
  - Hopper (CC 9.0)      : 128 cores/SM (Enterprise H100, DPX instructions).
  - Blackwell (CC 10.0)  : 128 cores/SM (Next-gen architecture).

=============================================================================
             FP16 TFLOPS & FLORENCE-2 PERFORMANCE MODELING
=============================================================================
For deep learning models like Florence-2 and CLIP, the execution bottleneck shifts
fluidly between memory bandwidth limit (memory-bound) and raw compute limits
(compute-bound).
This evaluator estimates theoretical FP16 performance using:
  $TFLOPS_{FP16} = 2 \times SMs \times CoresPerSM \times BoostClock \times 10^{-6}$
  
For models utilizing Tensor Cores, performance scales based on architectural TFLOPS multiplier
lookups mapped through the `_GPURef` catalog.

Batch Size Optimization Formula:
Optimal batch size ($B_{opt}$) is computed dynamically as a function of VRAM capacity ($V$)
and the combined parameter density ($P$) of active models:
  $B_{opt} = \max\left(1, \left\lfloor \frac{V_{available} - V_{overhead}}{M_{bytes\_per\_image}} \right\rfloor\right)$
This ensures that machines ranging from low-power Jetson Orin boards to high-end
workstations run at absolute peak efficiency without triggering Out-of-Memory (OOM) faults.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

__version__ = "1.1.0"

# ════════════════════════════════════════════════════════════════════════════
# CUDA CORES PER SM — by compute capability (major, minor)
# Source: NVIDIA programming guides per architecture.
# ════════════════════════════════════════════════════════════════════════════
_CORES_PER_SM: Dict[Tuple[int, int], int] = {
    # Fermi
    (2, 0): 32,   (2, 1): 48,
    # Kepler
    (3, 0): 192,  (3, 2): 192,  (3, 5): 192,  (3, 7): 192,
    # Maxwell
    (5, 0): 128,  (5, 2): 128,  (5, 3): 128,
    # Pascal
    (6, 0): 64,   # P100, GP100
    (6, 1): 128,  # GTX 10xx, GP104/106/107
    (6, 2): 128,  # Tegra (Xavier SoC variant)
    # Volta
    (7, 0): 64,   # V100, GV100
    (7, 2): 64,   # Xavier AGX
    # Turing
    (7, 5): 64,   # RTX 20xx, T4, Quadro RTX
    # Ampere
    (8, 0): 64,   # A100, A30
    (8, 6): 128,  # RTX 30xx, A40, A16
    (8, 7): 128,  # Jetson Orin
    (8, 9): 128,  # RTX 40xx (Ada Lovelace)
    # Hopper
    (9, 0): 128,  # H100, H200
    # Blackwell
    (10, 0): 128, # B100, B200
    (10, 2): 128, # B200A (estimated)
}


def _cores_for_sm(major: int, minor: int) -> int:
    """Lookup CUDA cores per SM. Falls back to nearest known arch."""
    if (major, minor) in _CORES_PER_SM:
        return _CORES_PER_SM[(major, minor)]
    # Try major-only match (take highest minor for that major)
    candidates = {k: v for k, v in _CORES_PER_SM.items() if k[0] == major}
    if candidates:
        return candidates[max(candidates)]
    # Unknown future arch — assume 128
    return 128


# ════════════════════════════════════════════════════════════════════════════
# GPU SPECS DATABASE — baked-in reference data
#
# Each entry: (bandwidth_gbps, boost_clock_mhz, fp16_tflops, tensor_cores)
# Matched by substring against GPU name (case-insensitive, first match wins)
# Order matters: more specific patterns before general ones.
# ════════════════════════════════════════════════════════════════════════════
@dataclass
class _GPURef:
    bw: float       # memory bandwidth GB/s
    boost: int      # boost clock MHz
    fp16: float     # FP16 TFLOPS (theoretical peak)
    tc: int         # tensor core count (0 = none)


_GPU_DB: List[Tuple[str, _GPURef]] = [
    # ── Blackwell (RTX 50xx) ──────────────────────────────────────────────
    ("RTX 5090",        _GPURef(bw=1792, boost=2407, fp16=419.2, tc=680)),
    ("RTX 5080",        _GPURef(bw=960,  boost=2617, fp16=226.0, tc=400)),
    ("RTX 5070 TI",     _GPURef(bw=896,  boost=2452, fp16=177.2, tc=340)),
    ("RTX 5070",        _GPURef(bw=672,  boost=2512, fp16=125.0, tc=240)),

    # ── Ada Lovelace (RTX 40xx) ──────────────────────────────────────────
    ("RTX 4090",        _GPURef(bw=1008, boost=2520, fp16=165.2, tc=512)),
    ("RTX 4080 SUPER",  _GPURef(bw=736,  boost=2550, fp16=104.6, tc=400)),
    ("RTX 4080",        _GPURef(bw=717,  boost=2505, fp16=97.5,  tc=384)),
    ("RTX 4070 TI SUPER", _GPURef(bw=672, boost=2610, fp16=93.2, tc=336)),
    ("RTX 4070 TI",     _GPURef(bw=504,  boost=2610, fp16=81.7,  tc=320)),
    ("RTX 4070 SUPER",  _GPURef(bw=504,  boost=2475, fp16=70.5,  tc=280)),
    ("RTX 4070",        _GPURef(bw=504,  boost=2475, fp16=59.1,  tc=240)),
    ("RTX 4060 TI",     _GPURef(bw=288,  boost=2535, fp16=44.1,  tc=176)),
    ("RTX 4060",        _GPURef(bw=272,  boost=2460, fp16=30.5,  tc=128)),
    ("RTX 4050",        _GPURef(bw=192,  boost=2370, fp16=19.4,  tc=96)),

    # ── Ampere (RTX 30xx) ────────────────────────────────────────────────
    ("RTX 3090 TI",     _GPURef(bw=1008, boost=1860, fp16=80.0,  tc=336)),
    ("RTX 3090",        _GPURef(bw=936,  boost=1695, fp16=71.0,  tc=328)),
    ("RTX 3080 TI",     _GPURef(bw=912,  boost=1665, fp16=68.0,  tc=320)),
    ("RTX 3080 12GB",   _GPURef(bw=912,  boost=1710, fp16=60.0,  tc=280)),
    ("RTX 3080",        _GPURef(bw=760,  boost=1710, fp16=59.8,  tc=272)),
    ("RTX 3070 TI",     _GPURef(bw=608,  boost=1770, fp16=43.8,  tc=192)),
    ("RTX 3070",        _GPURef(bw=448,  boost=1730, fp16=40.6,  tc=184)),
    ("RTX 3060 TI",     _GPURef(bw=448,  boost=1665, fp16=32.4,  tc=152)),
    ("RTX 3060",        _GPURef(bw=360,  boost=1780, fp16=25.4,  tc=112)),
    ("RTX 3050",        _GPURef(bw=224,  boost=1780, fp16=18.2,  tc=80)),

    # ── Turing (RTX 20xx) ────────────────────────────────────────────────
    ("RTX 2080 TI",     _GPURef(bw=616,  boost=1545, fp16=26.9,  tc=544)),
    ("RTX 2080 SUPER",  _GPURef(bw=496,  boost=1815, fp16=22.3,  tc=384)),
    ("RTX 2080",        _GPURef(bw=448,  boost=1710, fp16=20.1,  tc=368)),
    ("RTX 2070 SUPER",  _GPURef(bw=448,  boost=1770, fp16=18.1,  tc=320)),
    ("RTX 2070",        _GPURef(bw=448,  boost=1620, fp16=14.9,  tc=288)),
    ("RTX 2060 SUPER",  _GPURef(bw=448,  boost=1650, fp16=14.5,  tc=272)),
    ("RTX 2060",        _GPURef(bw=336,  boost=1680, fp16=12.9,  tc=240)),

    # ── Turing (GTX 16xx — no tensor cores) ──────────────────────────────
    ("GTX 1660 TI",     _GPURef(bw=288,  boost=1770, fp16=5.5,   tc=0)),
    ("GTX 1660 SUPER",  _GPURef(bw=336,  boost=1785, fp16=5.0,   tc=0)),
    ("GTX 1660",        _GPURef(bw=192,  boost=1785, fp16=5.0,   tc=0)),
    ("GTX 1650 SUPER",  _GPURef(bw=192,  boost=1725, fp16=4.4,   tc=0)),
    ("GTX 1650",        _GPURef(bw=128,  boost=1665, fp16=3.0,   tc=0)),

    # ── Pascal (GTX 10xx) ────────────────────────────────────────────────
    ("GTX 1080 TI",     _GPURef(bw=484,  boost=1582, fp16=0.18,  tc=0)),
    ("GTX 1080",        _GPURef(bw=320,  boost=1733, fp16=0.14,  tc=0)),
    ("GTX 1070 TI",     _GPURef(bw=256,  boost=1683, fp16=0.13,  tc=0)),
    ("GTX 1070",        _GPURef(bw=256,  boost=1683, fp16=0.10,  tc=0)),
    ("GTX 1060 6GB",    _GPURef(bw=192,  boost=1708, fp16=0.09,  tc=0)),
    ("GTX 1060 3GB",    _GPURef(bw=192,  boost=1708, fp16=0.07,  tc=0)),
    ("GTX 1060",        _GPURef(bw=192,  boost=1708, fp16=0.09,  tc=0)),
    ("GTX 1050 TI",     _GPURef(bw=112,  boost=1392, fp16=0.04,  tc=0)),
    ("GTX 1050",        _GPURef(bw=112,  boost=1455, fp16=0.03,  tc=0)),

    # ── Datacenter / Cloud ───────────────────────────────────────────────
    ("H100",            _GPURef(bw=3350, boost=1845, fp16=267.6, tc=528)),
    ("H200",            _GPURef(bw=4800, boost=1845, fp16=267.6, tc=528)),
    ("A100 80GB",       _GPURef(bw=2039, boost=1410, fp16=77.97, tc=432)),
    ("A100",            _GPURef(bw=1555, boost=1410, fp16=77.97, tc=432)),
    ("A40",             _GPURef(bw=696,  boost=1740, fp16=74.8,  tc=336)),
    ("A30",             _GPURef(bw=933,  boost=1440, fp16=41.0,  tc=224)),
    ("A16",             _GPURef(bw=200,  boost=1695, fp16=17.6,  tc=80)),
    ("A10G",            _GPURef(bw=600,  boost=1695, fp16=62.5,  tc=288)),
    ("A10",             _GPURef(bw=600,  boost=1695, fp16=62.5,  tc=288)),
    ("L40S",            _GPURef(bw=864,  boost=2520, fp16=183.0, tc=568)),
    ("L40",             _GPURef(bw=864,  boost=2490, fp16=181.1, tc=568)),
    ("L4",              _GPURef(bw=300,  boost=2040, fp16=60.0,  tc=240)),
    ("V100S",           _GPURef(bw=1134, boost=1600, fp16=32.4,  tc=640)),
    ("V100",            _GPURef(bw=900,  boost=1530, fp16=28.3,  tc=640)),
    ("P100",            _GPURef(bw=732,  boost=1329, fp16=18.7,  tc=0)),
    ("T4",              _GPURef(bw=300,  boost=1590, fp16=65.1,  tc=320)),
    ("P40",             _GPURef(bw=346,  boost=1531, fp16=0.09,  tc=0)),

    # ── Quadro / RTX Pro ─────────────────────────────────────────────────
    ("RTX 6000 ADA",    _GPURef(bw=960,  boost=2505, fp16=182.6, tc=568)),
    ("RTX 5000 ADA",    _GPURef(bw=576,  boost=2550, fp16=113.2, tc=400)),
    ("RTX 4000 ADA",    _GPURef(bw=360,  boost=2175, fp16=52.6,  tc=192)),
    ("RTX A6000",       _GPURef(bw=768,  boost=1800, fp16=77.4,  tc=336)),
    ("RTX A5000",       _GPURef(bw=768,  boost=1695, fp16=65.3,  tc=256)),
    ("RTX A4000",       _GPURef(bw=448,  boost=1560, fp16=38.7,  tc=192)),
    ("TITAN RTX",       _GPURef(bw=672,  boost=1770, fp16=32.6,  tc=576)),
    ("TITAN V",         _GPURef(bw=653,  boost=1455, fp16=29.8,  tc=640)),
]


def _lookup_gpu(name: str) -> Tuple[Optional[_GPURef], str]:
    """Match GPU name against the database. Case-insensitive word-boundary.

    Returns (ref, matched_pattern) or (None, "").
    Uses word-boundary-aware matching to prevent "L4" matching "L40",
    "A10" matching "A100", etc.  More specific patterns come first in
    _GPU_DB so longer strings naturally win.
    """
    import re
    up = name.upper()
    for pattern, ref in _GPU_DB:
        pat_up = pattern.upper()
        # Word-boundary match: pattern must not be followed by a digit
        # that would make it a prefix of a longer model name.
        escaped = re.escape(pat_up)
        if re.search(r'(?:^|\s|\b)' + escaped + r'(?!\d)', up):
            return ref, pattern
    # Fallback: simple substring for edge cases (unusual naming)
    for pattern, ref in _GPU_DB:
        if pattern.upper() in up:
            return ref, pattern
    return None, ""


# ════════════════════════════════════════════════════════════════════════════
# FLORENCE-2 INFERENCE MODEL
#
# Empirical model calibrated against real-world Florence-2-large timings.
# The model is ~70% memory-bandwidth bound (autoregressive decoder) and
# ~30% compute bound (vision encoder forward pass).
#
# Reference point: RTX 3060 (360 GB/s, 12.7 FP16 TFLOPS) ≈ 2000ms/image
# ════════════════════════════════════════════════════════════════════════════
_REF_MS    = 2000.0    # reference time (ms per image, batch=1)
_REF_BW    = 360.0     # reference bandwidth (GB/s)
_REF_FP16  = 12.7      # reference FP16 TFLOPS
_BW_WEIGHT = 0.70      # fraction of time that is bandwidth-bound
_FP_WEIGHT = 0.30      # fraction of time that is compute-bound

# Florence-2-large model characteristics
_FLORENCE_PARAMS_B  = 0.77    # billions of parameters
_FLORENCE_VRAM_FP16 = 1.6     # GB for FP16 weights
_ACTIVATION_PER_IMG = 0.4     # GB per image in batch (KV cache + activations)
_CUDA_OVERHEAD_GB   = 0.5     # reserved for CUDA runtime

# Scoring / edge map rough timing (much lighter than Florence)
_SCORE_MS_REF   = 45.0        # ms per image on reference GPU
_EDGE_MS_REF    = 80.0        # ms per image on reference GPU


def _estimate_ms(bw_gbps: float, fp16_tflops: float,
                 ref_ms: float = _REF_MS) -> float:
    """Estimate per-image inference time from GPU specs."""
    if bw_gbps <= 0 or fp16_tflops <= 0:
        return ref_ms * 5.0  # pessimistic fallback
    bw_ratio = _REF_BW / bw_gbps
    fp_ratio = _REF_FP16 / fp16_tflops
    return ref_ms * (_BW_WEIGHT * bw_ratio + _FP_WEIGHT * fp_ratio)


def _batch_scaling(batch_size: int) -> float:
    """Per-image time multiplier for a given batch size.

    Doubling batch ≈ 35-40% per-image speedup due to encoder amortization,
    diminishing returns from decoder remaining sequential.
    Floor at 0.35 — even with infinite batch the decoder is serial.
    """
    if batch_size <= 1:
        return 1.0
    return max(0.35, 0.35 + 0.65 / (batch_size ** 0.45))


def _max_batch(vram_gb: float) -> int:
    """Maximum Florence-2 batch size that fits in VRAM."""
    available = vram_gb - _FLORENCE_VRAM_FP16 - _CUDA_OVERHEAD_GB
    if available <= 0:
        return 1
    return max(1, int(available / _ACTIVATION_PER_IMG))


# ════════════════════════════════════════════════════════════════════════════
# PUBLIC API
# ════════════════════════════════════════════════════════════════════════════

@dataclass
class GPUProfile:
    """GPU capability profile with inference time estimates."""
    # Raw from torch.cuda
    name: str = ""
    vram_bytes: int = 0
    sm_count: int = 0
    compute_major: int = 0
    compute_minor: int = 0

    # Derived
    cuda_cores: int = 0
    fp16_tflops: float = 0.0
    bandwidth_gbps: float = 0.0
    tensor_cores: int = 0

    # Florence-2 estimates
    florence2_ms: float = 0.0          # per image, batch=1
    max_batch: int = 1
    optimal_batch: int = 1
    score_ms: float = 0.0             # aesthetic scorer per image
    edge_ms: float = 0.0              # HED edge map per image

    # Source of specs
    matched_ref: str = ""             # which DB entry matched (empty = computed)

    @property
    def vram_gb(self) -> float:
        return self.vram_bytes / (1024 ** 3)

    def caption_time_estimate(self, n_images: int,
                              batch_size: int = 0) -> float:
        """Estimate total captioning time in seconds for n_images.
        If batch_size=0, uses optimal_batch."""
        bs = batch_size or self.optimal_batch
        per_img_ms = self.florence2_ms * _batch_scaling(bs)
        return (n_images * per_img_ms) / 1000.0

    def score_time_estimate(self, n_images: int) -> float:
        """Estimate total scoring time in seconds."""
        return (n_images * self.score_ms) / 1000.0

    def edge_time_estimate(self, n_images: int) -> float:
        """Estimate total edge map time in seconds."""
        return (n_images * self.edge_ms) / 1000.0

    def total_ai_estimate(self, n_images: int,
                          batch_size: int = 0) -> float:
        """Estimate total AI pipeline time (all 3 phases) in seconds."""
        return (self.caption_time_estimate(n_images, batch_size)
                + self.score_time_estimate(n_images)
                + self.edge_time_estimate(n_images))

    def summary_lines(self) -> List[str]:
        """Human-readable summary for log output."""
        lines = [
            f"GPU: {self.name}",
            f"  VRAM:        {self.vram_gb:.1f} GB",
            f"  SM count:    {self.sm_count}",
            f"  CUDA cores:  {self.cuda_cores}",
            f"  Compute:     {self.compute_major}.{self.compute_minor}",
            f"  FP16:        {self.fp16_tflops:.1f} TFLOPS",
            f"  Bandwidth:   {self.bandwidth_gbps:.0f} GB/s",
        ]
        if self.tensor_cores:
            lines.append(f"  Tensor cores: {self.tensor_cores}")
        lines.extend([
            f"  Florence-2:  {self.florence2_ms:.0f} ms/img (batch=1), "
            f"max batch={self.max_batch}",
            f"  Scorer:      {self.score_ms:.0f} ms/img",
            f"  Edge mapper: {self.edge_ms:.0f} ms/img",
        ])
        if self.matched_ref:
            lines.append(f"  Matched ref: {self.matched_ref}")
        return lines

    def to_dict(self) -> Dict[str, Any]:
        """Serializable dict for logging/JSON output."""
        return {
            "name": self.name,
            "vram_gb": round(self.vram_gb, 2),
            "sm_count": self.sm_count,
            "cuda_cores": self.cuda_cores,
            "compute": f"{self.compute_major}.{self.compute_minor}",
            "fp16_tflops": round(self.fp16_tflops, 2),
            "bandwidth_gbps": round(self.bandwidth_gbps, 1),
            "tensor_cores": self.tensor_cores,
            "florence2_ms": round(self.florence2_ms, 1),
            "max_batch": self.max_batch,
            "optimal_batch": self.optimal_batch,
            "score_ms": round(self.score_ms, 1),
            "edge_ms": round(self.edge_ms, 1),
            "matched_ref": self.matched_ref,
        }


_WARMUP_SKIP = 1  # skip first N samples (CUDA JIT warmup)


def _robust_median(samples: List[float]) -> float:
    """Median of samples after skipping warmup outliers.

    Drops the first _WARMUP_SKIP samples (CUDA JIT / memory alloc makes
    the first inference 2-5x slower).  If not enough samples remain after
    dropping, uses all samples.  Proper median for even-length lists.
    """
    usable = samples[_WARMUP_SKIP:] if len(samples) > _WARMUP_SKIP else samples
    if not usable:
        return 0.0
    s = sorted(usable)
    n = len(s)
    if n % 2 == 1:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


@dataclass
class LiveEstimator:
    """Tracks real inference timing and updates estimates after first batch.

    Skips the first sample in each phase to avoid CUDA warmup skew.
    Uses median of remaining samples for robust ETA.
    """
    _profile: GPUProfile
    _caption_samples: List[float] = field(default_factory=list)
    _score_samples: List[float] = field(default_factory=list)
    _edge_samples: List[float] = field(default_factory=list)

    def record_caption(self, elapsed_ms: float, batch_size: int = 1) -> None:
        """Record a single captioning measurement."""
        per_img = elapsed_ms / max(batch_size, 1)
        self._caption_samples.append(per_img)

    def record_score(self, elapsed_ms: float, batch_size: int = 1) -> None:
        per_img = elapsed_ms / max(batch_size, 1)
        self._score_samples.append(per_img)

    def record_edge(self, elapsed_ms: float, batch_size: int = 1) -> None:
        per_img = elapsed_ms / max(batch_size, 1)
        self._edge_samples.append(per_img)

    def caption_remaining(self, done: int, total: int) -> float:
        """Estimated seconds remaining for captioning."""
        remaining = max(0, total - done)
        if self._caption_samples:
            return (remaining * _robust_median(self._caption_samples)) / 1000.0
        return self._profile.caption_time_estimate(remaining)

    def score_remaining(self, done: int, total: int) -> float:
        remaining = max(0, total - done)
        if self._score_samples:
            return (remaining * _robust_median(self._score_samples)) / 1000.0
        return self._profile.score_time_estimate(remaining)

    def edge_remaining(self, done: int, total: int) -> float:
        remaining = max(0, total - done)
        if self._edge_samples:
            return (remaining * _robust_median(self._edge_samples)) / 1000.0
        return self._profile.edge_time_estimate(remaining)


def probe_gpu(device_index: int = 0) -> Optional[GPUProfile]:
    """
    Detect GPU capabilities via PyTorch. Returns None if no CUDA device.

    Uses only torch.cuda.get_device_properties() plus baked-in lookup
    tables — no calibration runs, no external dependencies.
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        if device_index >= torch.cuda.device_count():
            return None

        props = torch.cuda.get_device_properties(device_index)
        name = props.name
        vram = props.total_memory
        sm = props.multi_processor_count
        major = props.major
        minor = props.minor
    except (ImportError, RuntimeError, AttributeError):
        return None

    cores = sm * _cores_for_sm(major, minor)
    ref, matched = _lookup_gpu(name)

    if ref is not None:
        bw = ref.bw
        fp16 = ref.fp16
        tc = ref.tc
    else:
        # Estimate from SM count and compute capability
        # FP32 TFLOPS ≈ cores × 2 × boost_clock / 1e12
        # Assume 1500 MHz boost as conservative default
        fp32_est = cores * 2 * 1500e6 / 1e12
        # FP16 multiplier depends on architecture
        if major >= 7:  # Turing+ with tensor cores
            fp16 = fp32_est * 2.0
        else:
            fp16 = fp32_est * 0.064  # Pascal consumer FP16 is crippled
        # Bandwidth estimate: heuristic from compute capability + VRAM
        vram_gb = vram / (1024 ** 3)
        if major >= 10:       # Blackwell — very fast buses
            bw = 900.0 if vram_gb >= 16 else 600.0
        elif major >= 8:      # Ampere/Ada
            bw = 700.0 if vram_gb >= 20 else 450.0 if vram_gb >= 10 else 250.0
        elif major >= 7:      # Turing/Volta
            bw = 450.0 if vram_gb >= 10 else 300.0
        else:                 # Pascal and older
            if vram_gb >= 10:
                bw = 400.0
            elif vram_gb >= 6:
                bw = 250.0
            else:
                bw = 150.0
        tc = 0

    vram_gb = vram / (1024 ** 3)
    florence_ms = _estimate_ms(bw, fp16)
    mb = _max_batch(vram_gb)
    # Optimal batch: largest power-of-2 ≤ max_batch, capped at 32
    opt = 1
    while opt * 2 <= mb and opt * 2 <= 32:
        opt *= 2

    profile = GPUProfile(
        name=name,
        vram_bytes=vram,
        sm_count=sm,
        compute_major=major,
        compute_minor=minor,
        cuda_cores=cores,
        fp16_tflops=fp16,
        bandwidth_gbps=bw,
        tensor_cores=tc,
        florence2_ms=florence_ms,
        max_batch=mb,
        optimal_batch=opt,
        score_ms=_estimate_ms(bw, fp16, _SCORE_MS_REF),
        edge_ms=_estimate_ms(bw, fp16, _EDGE_MS_REF),
        matched_ref=matched,
    )
    return profile


def make_estimator(profile: Optional[GPUProfile] = None,
                   device_index: int = 0) -> Optional[LiveEstimator]:
    """Create a LiveEstimator, probing GPU if no profile given."""
    if profile is None:
        profile = probe_gpu(device_index)
    if profile is None:
        return None
    return LiveEstimator(_profile=profile)


# ════════════════════════════════════════════════════════════════════════════
# CPU STUB — placeholder for future CPU estimation
# ════════════════════════════════════════════════════════════════════════════

def cpu_fallback_profile() -> GPUProfile:
    """Return a CPU-only profile for time estimation.

    Scales estimates by core count — a 16-core machine is ~2x faster
    than a 4-core for batch inference (PyTorch uses OpenMP/MKL).
    Reference point: 8-core Zen3 ≈ 12s/image for Florence-2.
    """
    import os
    cores = os.cpu_count() or 4
    # Rough scaling: sqrt(cores/8) — diminishing returns from parallelism
    scale = math.sqrt(max(cores, 1) / 8.0)
    base_florence = 12000.0    # ms on 8-core reference CPU
    base_score    = 200.0
    base_edge     = 500.0
    return GPUProfile(
        name=f"CPU ({cores} cores)",
        vram_bytes=0,
        sm_count=0,
        compute_major=0,
        compute_minor=0,
        cuda_cores=0,
        fp16_tflops=0.0,
        bandwidth_gbps=0.0,
        tensor_cores=0,
        florence2_ms=base_florence / max(scale, 0.25),
        max_batch=1,
        optimal_batch=1,
        score_ms=base_score / max(scale, 0.25),
        edge_ms=base_edge / max(scale, 0.25),
        matched_ref="cpu_fallback",
    )


# ════════════════════════════════════════════════════════════════════════════
# STANDALONE TEST
# ════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    profile = probe_gpu()
    if profile is None:
        print("No CUDA GPU detected, using CPU fallback")
        profile = cpu_fallback_profile()

    for line in profile.summary_lines():
        print(line)

    print()
    for n in (100, 500, 1000, 5000):
        cap_s = profile.caption_time_estimate(n)
        total_s = profile.total_ai_estimate(n)
        print(f"  {n:>5} images → caption {cap_s/60:.1f}min, "
              f"total AI {total_s/60:.1f}min")
