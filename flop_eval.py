#!/usr/bin/env python3
# =============================================================================
# flop_eval.py — GPU Capability Evaluator for Batchline v4
# Part of the Batchline project
#
# Copyright (C) 2026  Batchline Contributors
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# =============================================================================
r"""
flop_eval.py — Hardware Capability & AI Execution Modality Evaluator

Adds for v4:
  - Flash-attention availability probe (_probe_flash_attn).
  - GPUProfile.has_flash_attn field used by BatchlineScheduler to
    increase Florence-2 batch capacity and decrease per-image latency.
  - Entry for RTX 2080 Ti SUPER / custom 8 GB variant.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

__version__ = "4.0.0"

# ════════════════════════════════════════════════════════════════════════════
# CUDA CORES PER SM — by compute capability (major, minor)
# ════════════════════════════════════════════════════════════════════════════
_CORES_PER_SM: Dict[Tuple[int, int], int] = {
    (2, 0): 32,   (2, 1): 48,
    (3, 0): 192,  (3, 2): 192,  (3, 5): 192,  (3, 7): 192,
    (5, 0): 128,  (5, 2): 128,  (5, 3): 128,
    (6, 0): 64,
    (6, 1): 128,  (6, 2): 128,
    (7, 0): 64,   (7, 2): 64,
    (7, 5): 64,
    (8, 0): 64,   (8, 6): 128,  (8, 7): 128,  (8, 9): 128,
    (9, 0): 128,
    (10, 0): 128, (10, 2): 128,
}


def _cores_for_sm(major: int, minor: int) -> int:
    if (major, minor) in _CORES_PER_SM:
        return _CORES_PER_SM[(major, minor)]
    candidates = {k: v for k, v in _CORES_PER_SM.items() if k[0] == major}
    if candidates:
        return candidates[max(candidates)]
    return 128


# ════════════════════════════════════════════════════════════════════════════
# GPU SPECS DATABASE — baked-in reference data
# ════════════════════════════════════════════════════════════════════════════
@dataclass
class _GPURef:
    bw: float
    boost: int
    fp16: float
    tc: int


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
    ("RTX 2080 TI SUPER", _GPURef(bw=560, boost=1650, fp16=24.0,  tc=480)),  # custom / oc 8GB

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

    # ── AMD GPUs (ROCm / HIP) ──────────────────────────────────────────────
    ("RX 580",          _GPURef(bw=256,  boost=1257, fp16=5.8,   tc=0)),
    ("RX 570",          _GPURef(bw=224,  boost=1244, fp16=4.9,   tc=0)),
    ("RX 480",          _GPURef(bw=256,  boost=1266, fp16=5.8,   tc=0)),
    ("RX 470",          _GPURef(bw=211,  boost=1206, fp16=4.4,   tc=0)),
    ("RX VEGA 64",      _GPURef(bw=484,  boost=1546, fp16=25.5,  tc=0)),
    ("RX VEGA 56",      _GPURef(bw=410,  boost=1471, fp16=21.4,  tc=0)),
    ("VEGA FRONTIER",   _GPURef(bw=484,  boost=1382, fp16=19.6,  tc=0)),
    ("RX 5700 XT",      _GPURef(bw=448,  boost=1905, fp16=17.5,  tc=0)),
    ("RX 5700",         _GPURef(bw=448,  boost=1725, fp16=15.5,  tc=0)),
    ("RX 5600 XT",      _GPURef(bw=336,  boost=1750, fp16=15.1,  tc=0)),
    ("RX 5500 XT",      _GPURef(bw=224,  boost=1845, fp16=10.4,  tc=0)),
    ("RX 6900 XT",      _GPURef(bw=512,  boost=2250, fp16=48.3,  tc=0)),
    ("RX 6800 XT",      _GPURef(bw=512,  boost=2250, fp16=44.6,  tc=0)),
    ("RX 6800",         _GPURef(bw=512,  boost=2105, fp16=40.6,  tc=0)),
    ("RX 6700 XT",      _GPURef(bw=384,  boost=2581, fp16=25.8,  tc=0)),
    ("RX 6600 XT",      _GPURef(bw=256,  boost=2589, fp16=16.3,  tc=0)),
    ("RX 6600",         _GPURef(bw=224,  boost=2491, fp16=12.6,  tc=0)),
    ("RX 6500 XT",      _GPURef(bw=144,  boost=2825, fp16=11.0,  tc=0)),
    ("RX 6400",         _GPURef(bw=128,  boost=2321, fp16=7.6,   tc=0)),
    ("RX 7900 XTX",     _GPURef(bw=960,  boost=2500, fp16=122.8, tc=0)),
    ("RX 7900 XT",      _GPURef(bw=800,  boost=2400, fp16=109.0, tc=0)),
    ("RX 7800 XT",      _GPURef(bw=624,  boost=2430, fp16=61.4,  tc=0)),
    ("RX 7700 XT",      _GPURef(bw=432,  boost=2544, fp16=42.0,  tc=0)),
    ("RX 7600",         _GPURef(bw=288,  boost=2655, fp16=24.4,  tc=0)),
]

_AMD_NAME_ALIASES = {
    "ELLESMERE": "RX 580",
    "FIJI": "RX VEGA 64",
    "TONGA": "RX 580",
    "POLARIS10": "RX 580",
    "POLARIS11": "RX 570",
    "POLARIS12": "RX 5500 XT",
    "POLARIS20": "RX 580",
    "POLARIS21": "RX 570",
    "POLARIS22": "RX 5500 XT",
    "POLARIS30": "RX 5600 XT",
    "NAVI10": "RX 5700 XT",
    "NAVI12": "RX 5500 XT",
    "NAVI14": "RX 5500 XT",
    "NAVI21": "RX 6900 XT",
    "NAVI22": "RX 6700 XT",
    "NAVI23": "RX 6600",
    "NAVI24": "RX 6500 XT",
    "NAVI31": "RX 7900 XTX",
    "NAVI32": "RX 7800 XT",
    "NAVI33": "RX 7600",
}


def _probe_flash_attn() -> bool:
    """Return True if flash-attention C++ extension is importable."""
    try:
        import flash_attn  # noqa: F401
        return True
    except ImportError:
        return False


def _lookup_gpu(name: str) -> Tuple[Optional[_GPURef], str]:
    import re
    up_full = name.upper()
    for alias_key, alias_val in _AMD_NAME_ALIASES.items():
        if alias_key in up_full:
            normalized = up_full.replace(alias_key, alias_val.upper())
            for pattern, ref in _GPU_DB:
                if pattern.upper() in normalized:
                    return ref, pattern
            break
    up = name.upper()
    for pattern, ref in _GPU_DB:
        pat_up = pattern.upper()
        escaped = re.escape(pat_up)
        if re.search(r'(?:^|\s|\b)' + escaped + r'(?!\d)', up):
            return ref, pattern
    for pattern, ref in _GPU_DB:
        if pattern.upper() in up:
            return ref, pattern
    return None, ""


# ════════════════════════════════════════════════════════════════════════════
# FLORENCE-2 INFERENCE MODEL
# ════════════════════════════════════════════════════════════════════════════
_REF_MS    = 2000.0
_REF_BW    = 360.0
_REF_FP16  = 12.7
_BW_WEIGHT = 0.70
_FP_WEIGHT = 0.30

_FLORENCE_PARAMS_B  = 0.77
_FLORENCE_VRAM_FP16 = 1.6
_ACTIVATION_PER_IMG = 0.4
_CUDA_OVERHEAD_GB   = 0.5

_SCORE_MS_REF   = 45.0
_EDGE_MS_REF    = 80.0


def _estimate_ms(bw_gbps: float, fp16_tflops: float,
                 ref_ms: float = _REF_MS) -> float:
    if bw_gbps <= 0 or fp16_tflops <= 0:
        return ref_ms * 5.0
    bw_ratio = _REF_BW / bw_gbps
    fp_ratio = _REF_FP16 / fp16_tflops
    return ref_ms * (_BW_WEIGHT * bw_ratio + _FP_WEIGHT * fp_ratio)


def _batch_scaling(batch_size: int) -> float:
    if batch_size <= 1:
        return 1.0
    return max(0.35, 0.35 + 0.65 / (batch_size ** 0.45))


def _max_batch(vram_gb: float) -> int:
    available = vram_gb - _FLORENCE_VRAM_FP16 - _CUDA_OVERHEAD_GB
    if available <= 0:
        return 1
    return max(1, int(available / _ACTIVATION_PER_IMG))


# ════════════════════════════════════════════════════════════════════════════
# PUBLIC API
# ════════════════════════════════════════════════════════════════════════════

@dataclass
class GPUProfile:
    name: str = ""
    vram_bytes: int = 0
    sm_count: int = 0
    compute_major: int = 0
    compute_minor: int = 0
    cuda_cores: int = 0
    fp16_tflops: float = 0.0
    bandwidth_gbps: float = 0.0
    tensor_cores: int = 0
    florence2_ms: float = 0.0
    max_batch: int = 1
    optimal_batch: int = 1
    score_ms: float = 0.0
    edge_ms: float = 0.0
    matched_ref: str = ""
    has_flash_attn: bool = False

    @property
    def vram_gb(self) -> float:
        return self.vram_bytes / (1024 ** 3)

    def caption_time_estimate(self, n_images: int,
                              batch_size: int = 0) -> float:
        bs = batch_size or self.optimal_batch
        per_img_ms = self.florence2_ms * _batch_scaling(bs)
        if self.has_flash_attn and bs > 1:
            # flash-attn reduces memory-bound decoder latency ~15 %
            per_img_ms *= 0.85
        return (n_images * per_img_ms) / 1000.0

    def score_time_estimate(self, n_images: int) -> float:
        return (n_images * self.score_ms) / 1000.0

    def edge_time_estimate(self, n_images: int) -> float:
        return (n_images * self.edge_ms) / 1000.0

    def total_ai_estimate(self, n_images: int,
                          batch_size: int = 0) -> float:
        return (self.caption_time_estimate(n_images, batch_size)
                + self.score_time_estimate(n_images)
                + self.edge_time_estimate(n_images))

    def summary_lines(self) -> List[str]:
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
        lines.append(f"  Flash-Attn:  {'Yes' if self.has_flash_attn else 'No'}")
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
        return {
            "name": self.name,
            "vram_gb": round(self.vram_gb, 2),
            "sm_count": self.sm_count,
            "cuda_cores": self.cuda_cores,
            "compute": f"{self.compute_major}.{self.compute_minor}",
            "fp16_tflops": round(self.fp16_tflops, 2),
            "bandwidth_gbps": round(self.bandwidth_gbps, 1),
            "tensor_cores": self.tensor_cores,
            "has_flash_attn": self.has_flash_attn,
            "florence2_ms": round(self.florence2_ms, 1),
            "max_batch": self.max_batch,
            "optimal_batch": self.optimal_batch,
            "score_ms": round(self.score_ms, 1),
            "edge_ms": round(self.edge_ms, 1),
            "matched_ref": self.matched_ref,
        }


_WARMUP_SKIP = 1


def _robust_median(samples: List[float]) -> float:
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
    _profile: GPUProfile
    _caption_samples: List[float] = field(default_factory=list)
    _score_samples: List[float] = field(default_factory=list)
    _edge_samples: List[float] = field(default_factory=list)

    def record_caption(self, elapsed_ms: float, batch_size: int = 1) -> None:
        per_img = elapsed_ms / max(batch_size, 1)
        self._caption_samples.append(per_img)

    def record_score(self, elapsed_ms: float, batch_size: int = 1) -> None:
        per_img = elapsed_ms / max(batch_size, 1)
        self._score_samples.append(per_img)

    def record_edge(self, elapsed_ms: float, batch_size: int = 1) -> None:
        per_img = elapsed_ms / max(batch_size, 1)
        self._edge_samples.append(per_img)

    def caption_remaining(self, done: int, total: int) -> float:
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


def _is_rocm_build() -> bool:
    """Return True if the active PyTorch build is ROCm/HIP, not CUDA.

    PyTorch's ROCm build still uses the ``torch.cuda`` namespace and reports
    ``torch.cuda.is_available() == True``; the way to tell them apart is
    ``torch.version.hip`` (a non-empty string for ROCm builds, None for CUDA).
    The earlier code probed ``torch.hip`` which is not a public attribute
    and was therefore always False — that branch was dead.
    """
    try:
        import torch
        return bool(getattr(torch.version, "hip", None))
    except Exception:
        return False


def probe_gpu(device_index: int = 0) -> Optional[GPUProfile]:
    try:
        import torch

        if _is_rocm_build() and torch.cuda.is_available():
            if device_index >= torch.cuda.device_count():
                return None
            props = torch.cuda.get_device_properties(device_index)
            name = props.name
            vram = props.total_memory
            sm = props.multi_processor_count
            major, minor = 0, 0
            ref, matched = _lookup_gpu(name)
            if ref is not None:
                vram_gb = vram / (1024 ** 3)
                florence_ms = _estimate_ms(ref.bw, ref.fp16)
                mb = _max_batch(vram_gb)
                opt = 1
                while opt * 2 <= mb and opt * 2 <= 32:
                    opt *= 2
                return GPUProfile(
                    name=name, vram_bytes=vram, sm_count=sm,
                    compute_major=0, compute_minor=0,
                    cuda_cores=0, fp16_tflops=ref.fp16,
                    bandwidth_gbps=ref.bw, tensor_cores=0,
                    florence2_ms=florence_ms, max_batch=mb,
                    optimal_batch=opt,
                    score_ms=_estimate_ms(ref.bw, ref.fp16, _SCORE_MS_REF),
                    edge_ms=_estimate_ms(ref.bw, ref.fp16, _EDGE_MS_REF),
                    matched_ref=matched,
                    has_flash_attn=False,  # ROCm flash-attn support limited
                )
            vram_gb = vram / (1024 ** 3)
            bw = 256.0
            fp16 = 5.0
            florence_ms = _estimate_ms(bw, fp16)
            mb = _max_batch(vram_gb)
            opt = 1
            while opt * 2 <= mb and opt * 2 <= 32:
                opt *= 2
            return GPUProfile(
                name=name, vram_bytes=vram, sm_count=sm,
                compute_major=0, compute_minor=0,
                cuda_cores=0, fp16_tflops=fp16,
                bandwidth_gbps=bw, tensor_cores=0,
                florence2_ms=florence_ms, max_batch=mb,
                optimal_batch=opt,
                score_ms=_estimate_ms(bw, fp16, _SCORE_MS_REF),
                edge_ms=_estimate_ms(bw, fp16, _EDGE_MS_REF),
                matched_ref="",
                has_flash_attn=False,
            )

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

    has_fa = _probe_flash_attn()

    if ref is not None:
        bw = ref.bw
        fp16 = ref.fp16
        tc = ref.tc
    else:
        fp32_est = cores * 2 * 1500e6 / 1e12
        if major >= 7:
            fp16 = fp32_est * 2.0
        else:
            fp16 = fp32_est * 0.064
        vram_gb = vram / (1024 ** 3)
        if major >= 10:
            bw = 900.0 if vram_gb >= 16 else 600.0
        elif major >= 8:
            bw = 700.0 if vram_gb >= 20 else 450.0 if vram_gb >= 10 else 250.0
        elif major >= 7:
            bw = 450.0 if vram_gb >= 10 else 300.0
        else:
            if vram_gb >= 10:
                bw = 400.0
            elif vram_gb >= 6:
                bw = 250.0
            else:
                bw = 150.0
        tc = 0

    vram_gb = vram / (1024 ** 3)
    florence_ms = _estimate_ms(bw, fp16)
    # With flash-attn, decoder throughput improves ~15 %
    if has_fa:
        florence_ms *= 0.85
    mb = _max_batch(vram_gb)
    opt = 1
    while opt * 2 <= mb and opt * 2 <= 32:
        opt *= 2

    return GPUProfile(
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
        has_flash_attn=has_fa,
    )


def make_estimator(profile: Optional[GPUProfile] = None,
                   device_index: int = 0) -> Optional[LiveEstimator]:
    if profile is None:
        profile = probe_gpu(device_index)
    if profile is None:
        return None
    return LiveEstimator(_profile=profile)


def cpu_fallback_profile() -> GPUProfile:
    import os
    cores = os.cpu_count() or 4
    scale = math.sqrt(max(cores, 1) / 8.0)
    base_florence = 12000.0
    base_score = 200.0
    base_edge = 500.0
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
        has_flash_attn=False,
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
