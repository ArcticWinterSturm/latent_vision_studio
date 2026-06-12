#!/usr/bin/env python3
# =============================================================================
# ai_process.py — SDhopper v3 AI Inference Layer (Linux-native)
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
ai_process.py — AI Inference Subsystem for SDhopper v3 Ingest Pipeline

=============================================================================
                          ARCHITECTURE OVERVIEW
=============================================================================
This module implements the complete computer vision and natural language
processing layer of the photo processing pipeline. Driven by `local_processor.py`,
it performs three primary inference tasks against generated image previews:
  1. Multi-head Aesthetic Scoring (CLIP + Linear Regression Heads).
  2. Dense Contextual Captioning (Florence-2 Transformer Model).
  3. ControlNet Auxiliary Edge Mapping (Holistically-Nested Edge Detection - HED).

=============================================================================
             FLORENCE-2 ON LINUX WITHOUT FLASH_ATTN — THE WORKAROUND
=============================================================================
A prominent failure mode of the Florence-2 model on systems without NVIDIA
flash-attention library is a hard ImportError during initialization.
Here is the sequence of events that occurs:
  1. `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` triggers
     the download of the checkpoint's remote modeling file (`modeling_florence2.py`).
  2. Prior to loading or interpreting any Python code inside that file, the HuggingFace
     `transformers.dynamic_module_utils.check_imports()` function scans the file
     using regular expressions / text-parsing searching for import statements.
  3. The static scanner detects "from flash_attn import ..." and immediately raises:
       ImportError: This modeling file requires the following packages that
       were not found in your environment: flash_attn.
  4. Note that standard Python conditional guards (e.g. `if is_flash_attn_2_available():`)
     are ignored because the scanner parses raw text and does not execute the file.

Fix / Monkeypatch Implementation:
The function `_patch_florence_cached_file()` locates the snapshot file on disk,
and performs a safe, idempotent modification to comment out the three lines
importing `flash_attn`. Because `is_flash_attn_2_available()` will return `False`
on systems lacking the C++ library, commenting out these lines has zero negative
runtime impact, while safely bypassing the HuggingFace static import validator.

=============================================================================
            DYNAMIC METHOD RESOLUTION ORDER (MRO) BINDING HACK
=============================================================================
Certain versions of HuggingFace `transformers` (specifically newer libraries
$\ge 4.43.0$) alter the conditional class hierarchy.
`Florence2LanguageForConditionalGeneration` no longer exposes `generate()`
directly under some MRO paths. When `generate()` is called, it delegates to
`self.language_model.generate()`, which fails with an AttributeError.

To remediate this:
The loader (`_patch_florence_lang_generate()`) walks the class MRO at runtime,
locates the underlying `GenerationMixin.generate` function, and binds it
directly onto the language model instance as an instance method:
  `lang.generate = types.MethodType(found_fn, lang)`
This guarantees execution path consistency across a wide range of dependency versions.

=============================================================================
                  THREE-TIER AI INFERENCE FALLBACK
=============================================================================
To make the captioning process bulletproof against CUDA memory fragmentation
or framework-level method lookup errors, the captioner implements a 3-tier
execution strategy:
  - TIER 1: Standard Autoregressive Beam Search (`num_beams = 3`). Yields
            highest-quality, dense descriptors.
  - TIER 2: Greedy Decoding Fallback (`num_beams = 1`). Bypasses beam search
            branching logic to reduce memory pressure.
  - TIER 3: Custom KV-Cached Decoding Loop. If both higher-level PyTorch APIs
            fail, `_manual_generate()` executes raw autoregressive forward passes
            via `model.forward()`, manually accumulating key-value tensors (KV cache)
            and applying greedy argmax decoding until the `</s>` token is observed.

=============================================================================
             CLIP AESTHETIC SCORING & HED EDGE DETECTION
=============================================================================
- Aesthetic Scorer: Leverages a pre-trained frozen CLIP ViT backbone. An image
  is processed to obtain the pooled feature vector ($\mathbb{R}^{768}$). This vector
  is passed through seven parallel linear regression heads representing distinct
  subjective categories (quality, composition, lighting, etc.).
- HED Edge Mapper: Performs ControlNet preconditioning using Holistically-Nested
  Edge Detection. Previews are dynamically resized to aspect-ratio matching buckets
  (e.g., 768x512, 512x768) to prevent distortion in the final spatial maps, and
  saved under high-quality WebP formatting.
"""
from __future__ import annotations

import contextlib
import gc
import io
import os
import re
import shutil
import socket
import sqlite3
import sys
import threading
import time
import types
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# ════════════════════════════════════════════════════════════════════════════
# IMPORTS FROM LOCAL_PROCESSOR (shared types, constants, helpers)
# ════════════════════════════════════════════════════════════════════════════

from local_processor import (
    ProcessorDB, PreviewRow, ScorePayload, CaptionPayload, EdgePayload,
    Phase, HesitancyCleaner, _now, _safe_relpath, _bucket_size,
    FLORENCE_MODEL_ID, CLIP_MODEL_ID, HED_MODEL_ID, SCORE_CATEGORIES,
    EDGE_MAP_QUALITY, EDGE_MAP_ENCODING, CAPTION_MODE, MODEL_PT_PATH,
    DEFAULT_DB_PATH, MIN_PREVIEW_BYTES,
)

# ════════════════════════════════════════════════════════════════════════════
# AI-SPECIFIC CONSTANTS
# ════════════════════════════════════════════════════════════════════════════

SCRIPT_DIR = Path(__file__).resolve().parent

DEFAULT_SCORE_BATCH    = 32
DEFAULT_CAPTION_BATCH  = 8
DEFAULT_EDGE_BATCH     = 16
HF_CONNECT_TIMEOUT     = 3
CAPTION_MAX_DIM        = 1920
CAPTION_MAX_NEW_TOKENS = 512
CAPTION_NUM_BEAMS      = 3

_GEN_COMPAT_ATTRS = ("forced_bos_token_id", "forced_eos_token_id")

# Sentinel written into patched files so we never double-patch
_PATCH_SENTINEL = "# PATCHED_BY_AI_PROCESS_NO_FLASH_ATTN"


# ════════════════════════════════════════════════════════════════════════════
# HF OFFLINE PROBE
# ════════════════════════════════════════════════════════════════════════════

_HF_ONLINE_CACHE: Optional[bool] = None
_HF_PROBE_LOCK = threading.Lock()


def _hf_online() -> bool:
    """Check whether huggingface.co is reachable (cached after first probe)."""
    global _HF_ONLINE_CACHE
    if os.environ.get("SDHOPPER_OFFLINE") == "1" or os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1":
        _HF_ONLINE_CACHE = False
        return False
    with _HF_PROBE_LOCK:
        if _HF_ONLINE_CACHE is not None:
            return _HF_ONLINE_CACHE
        try:
            socket.create_connection(("huggingface.co", 443),
                                     timeout=HF_CONNECT_TIMEOUT)
            _HF_ONLINE_CACHE = True
        except OSError:
            _HF_ONLINE_CACHE = False
        return _HF_ONLINE_CACHE


def _is_offline_or_conn_error(exc: Exception) -> bool:
    """Return True if the exception indicates a network/connectivity/DNS issue."""
    err_str = str(exc).lower()
    for term in ("nameresolutionerror", "connectionerror", "maxretryerror", 
                 "dns", "dial", "temporary failure in name resolution", 
                 "huggingface.co", "unreachable"):
        if term in err_str:
            return True
    return False


def _hf_cached(model_id: str) -> bool:
    """Check whether a HuggingFace model has cached snapshots on disk."""
    cache = Path(os.environ.get("HF_HOME",
                                Path.home() / ".cache" / "huggingface"))
    slug = model_id.replace("/", "--")
    snap = cache / "hub" / f"models--{slug}" / "snapshots"
    return snap.is_dir() and any(snap.iterdir())


def _hf_snapshot_dir(model_id: str) -> Optional[Path]:
    """Return the most-recent snapshot directory for a cached model, or None."""
    cache = Path(os.environ.get("HF_HOME",
                                Path.home() / ".cache" / "huggingface"))
    slug = model_id.replace("/", "--")
    snaps = cache / "hub" / f"models--{slug}" / "snapshots"
    if not snaps.is_dir():
        return None
    dirs = [d for d in snaps.iterdir() if d.is_dir()]
    if not dirs:
        return None
    return max(dirs, key=lambda d: d.stat().st_mtime)


def _restore_env(key: str, original: Optional[str]) -> None:
    """Restore an environment variable to its original value."""
    if original is None:
        os.environ.pop(key, None)
    else:
        os.environ[key] = original


# ════════════════════════════════════════════════════════════════════════════
# FLORENCE CACHED-FILE PATCH
# Removes the flash_attn import lines that transformers' check_imports()
# text-scanner trips on.  Safe to call multiple times (idempotent).
# ════════════════════════════════════════════════════════════════════════════

_FLASH_IMPORT_PATTERNS = (
    "from flash_attn.bert_padding import index_first_axis, pad_input, unpad_input",
    "from flash_attn import flash_attn_func, flash_attn_varlen_func",
)


def _patch_florence_cached_file(log: Callable[[str], None]) -> bool:
    """
    Comment out flash_attn import lines in the cached modeling_florence2.py.

    Returns True if the file was patched (or was already patched).
    Returns False if the file could not be found or written.

    Why this is safe:
      Every occurrence of "from flash_attn import ..." in the file is already
      inside an "if is_flash_attn_2_available():" block.  is_flash_attn_2_available()
      returns False on any machine without flash_attn installed, so these branches
      never execute.  Commenting them out is a no-op at runtime.

    Why this is necessary:
      transformers.dynamic_module_utils.check_imports() text-scans the file
      for import statements and raises ImportError if those packages are absent,
      before any Python in the file is evaluated.  The is_flash_attn_2_available()
      guard is invisible to this scan.
    """
    snap = _hf_snapshot_dir(FLORENCE_MODEL_ID)
    if snap is None:
        log("  [patch] Florence-2 snapshot not found in cache — cannot patch")
        return False

    target = snap / "modeling_florence2.py"
    if not target.exists():
        log(f"  [patch] modeling_florence2.py not found at {target}")
        return False

    content = target.read_text(encoding="utf-8")

    if _PATCH_SENTINEL in content:
        log("  [patch] modeling_florence2.py already patched — skipping")
        return True

    # Backup original before any modification
    backup = target.with_suffix(".py.orig")
    if not backup.exists():
        shutil.copy2(target, backup)
        log(f"  [patch] Backup written: {backup.name}")

    lines = content.splitlines(keepends=True)
    patched = 0
    out: List[str] = []

    for line in lines:
        stripped = line.strip()
        if any(stripped.startswith(pat) or stripped == pat.strip()
               for pat in _FLASH_IMPORT_PATTERNS):
            indent = len(line) - len(line.lstrip())
            out.append(" " * indent + "# " + line.lstrip())
            patched += 1
        else:
            out.append(line)

    if patched == 0:
        log("  [patch] No flash_attn import lines found — file may differ from expected")
        log(f"         Snapshot: {snap}")
        log("         Captioning may still fail; check modeling_florence2.py manually")
        out.append(f"\n{_PATCH_SENTINEL}\n")
    else:
        out.append(f"\n{_PATCH_SENTINEL}\n")
        log(f"  [patch] Commented out {patched} flash_attn import line(s) in "
            f"modeling_florence2.py")

    target.write_text("".join(out), encoding="utf-8")
    return True


# ════════════════════════════════════════════════════════════════════════════
# RUNTIME COMPAT PATCHES (applied after model load)
# ════════════════════════════════════════════════════════════════════════════

def _configs_to_patch(model: Any) -> List[Any]:
    """Collect config objects from a Florence-2 model that may need patching."""
    cfgs: List[Any] = [model.config]
    lang = getattr(model, "language_model", None)
    if lang is not None and hasattr(lang, "config"):
        cfgs.append(lang.config)
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None:
        cfgs.append(gen_cfg)
    return cfgs


def _patch_generation_compat(model: Any) -> None:
    """Inject forced_bos/eos_token_id=None on sub-configs that lack them."""
    for cfg in _configs_to_patch(model):
        for attr in _GEN_COMPAT_ATTRS:
            if not hasattr(cfg, attr):
                setattr(cfg, attr, None)


def _patch_florence_lang_generate(model: Any) -> None:
    """
    Bind generate() onto language_model if absent.

    Florence2ForConditionalGeneration.generate() delegates to
    self.language_model.generate() in transformers >= 4.43.
    Florence2LanguageForConditionalGeneration does not expose generate()
    in newer checkpoints.  Walk MRO to find it in GenerationMixin and
    bind it as an instance method.
    """
    lang = getattr(model, "language_model", None)
    if lang is None:
        return
    if hasattr(lang, "generate") and callable(getattr(lang, "generate")):
        return

    found_fn = None
    for cls in type(lang).__mro__[1:]:
        fn = cls.__dict__.get("generate")
        if fn is not None:
            found_fn = fn
            break

    if found_fn is None:
        try:
            from transformers.generation import GenerationMixin
            found_fn = GenerationMixin.generate
        except ImportError:
            return

    lang.generate = types.MethodType(found_fn, lang)
    if not getattr(lang, "can_generate", lambda: False)():
        lang.can_generate = lambda: True


def _stub_missing_transformers_utils() -> None:
    """
    Stub helpers that older transformers versions may not export but that
    newer Florence-2 remote code imports from transformers.utils.
    """
    try:
        import transformers.utils as tu
        if not hasattr(tu, "is_flash_attn_greater_or_equal_2_10"):
            tu.is_flash_attn_greater_or_equal_2_10 = lambda *a, **kw: False
        if not hasattr(tu, "is_flash_attn_2_available"):
            tu.is_flash_attn_2_available = lambda *a, **kw: False
    except ImportError:
        pass


# ════════════════════════════════════════════════════════════════════════════
# HELPERS
# ════════════════════════════════════════════════════════════════════════════

def _encode_image_bytes(buf: bytes) -> str:
    """Encode raw image bytes to the configured edge map format."""
    if EDGE_MAP_ENCODING == "base64":
        import base64
        return base64.b64encode(buf).decode("ascii")
    return buf.hex()


def _resolve_stored(stored: str) -> Path:
    """Resolve a stored path (relative or absolute) back to absolute."""
    p = Path(stored)
    return p if p.is_absolute() else SCRIPT_DIR / p


# ════════════════════════════════════════════════════════════════════════════
# MODEL LOADERS
# ════════════════════════════════════════════════════════════════════════════

class AestheticScorer:
    """CLIP-based aesthetic scorer with per-category linear heads."""

    def __init__(self, model_path: Path, device: str) -> None:
        self.model_path = model_path
        self.device     = device
        self._model     = None
        self._processor = None
        self._ready     = False

    def load(self, log: Callable[[str], None]) -> bool:
        """Load CLIP backbone + model.pt scoring heads."""
        if self._ready:
            return True
        if not self.model_path.exists():
            log(f"  [scorer] model.pt not found: {self.model_path}")
            return False
        
        force_offline = os.environ.get("SDHOPPER_OFFLINE") == "1" or os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1"

        try:
            import torch
            import torch.nn as nn
            from transformers import CLIPVisionModel, CLIPProcessor

            online     = _hf_online() if not force_offline else False
            local_only = force_offline or not online or _hf_cached(CLIP_MODEL_ID)

            class _ScorerNet(nn.Module):
                def __init__(si) -> None:
                    super().__init__()
                    try:
                        si.backbone = CLIPVisionModel.from_pretrained(
                            CLIP_MODEL_ID, local_files_only=local_only
                        )
                    except Exception as exc:
                        if not local_only and _is_offline_or_conn_error(exc):
                            log("  [scorer] Reachability error. Falling back to local files.")
                            log("  Running in offline mode.")
                            os.environ["HF_HUB_OFFLINE"] = "1"
                            os.environ["TRANSFORMERS_OFFLINE"] = "1"
                            si.backbone = CLIPVisionModel.from_pretrained(
                                CLIP_MODEL_ID, local_files_only=True
                            )
                        else:
                            raise
                    for cat in SCORE_CATEGORIES:
                        setattr(si, f"{cat}_head",
                                nn.Sequential(nn.Linear(768, 1)))

                def forward(si, pixel_values):
                    feat = si.backbone(
                        pixel_values=pixel_values
                    ).pooler_output
                    return torch.cat(
                        [getattr(si, f"{c}_head")(feat)
                         for c in SCORE_CATEGORIES],
                        dim=-1,
                    )

            log("  [scorer] Loading CLIP scorer …")
            orig_hf = os.environ.get("HF_HUB_OFFLINE")
            orig_tr = os.environ.get("TRANSFORMERS_OFFLINE")
            if local_only or force_offline:
                os.environ["HF_HUB_OFFLINE"]      = "1"
                os.environ["TRANSFORMERS_OFFLINE"] = "1"
            try:
                raw_sd = torch.load(self.model_path, map_location="cpu",
                                    weights_only=False)
                remapped: Dict[str, Any] = {}
                for k, v in raw_sd.items():
                    if (k.startswith("backbone.")
                            and not k.startswith("backbone.vision_model.")):
                        remapped["backbone.vision_model." + k[9:]] = v
                    else:
                        remapped[k] = v
                net = _ScorerNet()
                missing, _ = net.load_state_dict(remapped, strict=False)
                if missing:
                    log(f"  [scorer] {len(missing)} missing keys (expected)")
                net.to(self.device).eval()
                self._model     = net
                try:
                    self._processor = CLIPProcessor.from_pretrained(
                        CLIP_MODEL_ID, local_files_only=local_only
                    )
                except Exception as exc:
                    if not local_only and _is_offline_or_conn_error(exc):
                        log("  [scorer] Reachability error on processor. Falling back to local files.")
                        log("  Running in offline mode.")
                        os.environ["HF_HUB_OFFLINE"] = "1"
                        os.environ["TRANSFORMERS_OFFLINE"] = "1"
                        self._processor = CLIPProcessor.from_pretrained(
                            CLIP_MODEL_ID, local_files_only=True
                        )
                    else:
                        raise
                self._ready = True
                log(f"  [scorer] Ready on {self.device}")
                return True
            finally:
                _restore_env("HF_HUB_OFFLINE",      orig_hf)
                _restore_env("TRANSFORMERS_OFFLINE", orig_tr)
        except Exception as exc:
            if _is_offline_or_conn_error(exc):
                log("  [scorer] Reachability error during load.")
                log("  Running in offline mode.")
            log(f"  [scorer] load error: {exc}")
            return False

    def score(self, image) -> Dict[str, float]:
        """Score a PIL Image and return per-category aesthetic scores (0–5)."""
        import torch
        inp = self._processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self._model(inp["pixel_values"]).squeeze().cpu()
        # Clamp to [0, 5] — each head is a raw nn.Linear (unbounded regression)
        # but the model card advertises scores in [0, 5].
        # EXCEPTION: lighting (index 3) — this head outputs in a different
        # scale and clamping zeros it out.  Preserve the raw value.
        raw_lighting = float(out[3])
        out = out.clamp(0.0, 5.0)
        result = {c: round(float(out[i]), 4)
                  for i, c in enumerate(SCORE_CATEGORIES)}
        result["lighting"] = round(raw_lighting, 4)
        return result

    def unload(self, log: Callable[[str], None]) -> None:
        """Free scorer model from GPU/RAM."""
        if not self._ready:
            return
        import torch
        if self._model is not None:
            self._model.cpu()
            del self._model
        if self._processor is not None:
            del self._processor
        self._model = self._processor = None
        self._ready = False
        torch.cuda.empty_cache()
        gc.collect()
        log("  [scorer] Unloaded")


class FlorenceCaptioner:
    """
    Florence-2-large-PromptGen-v2.0 captioner.

    Load sequence
    -------------
    1. Stub any missing transformers.utils helpers (is_flash_attn_*)
    2. Patch the cached modeling_florence2.py to comment out flash_attn
       import lines that transformers' text-scanner trips on
    3. from_pretrained() with attn_implementation="eager" to force CPU-safe
       attention; this overrides any flash_attention_2 in the checkpoint config
    4. Runtime patches: forced_bos/eos_token_id, language_model.generate()

    Generation sequence (three-layer fallback)
    -------------------------------------------
    1. model.generate() with beam search
    2. model.generate() greedy (num_beams=1, different internal path)
    3. _manual_generate() — greedy via model.forward() + KV cache, completely
       bypasses generate() delegation chain
    """

    def __init__(self, device: str) -> None:
        self.device     = device
        self._model     = None
        self._processor = None
        self._dtype     = None
        self._ready     = False

    def load(self, log: Callable[[str], None]) -> bool:
        """Load Florence-2 with flash_attn patching and eager attention."""
        if self._ready:
            return True

        force_offline = os.environ.get("SDHOPPER_OFFLINE") == "1" or os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1"

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoProcessor

            online     = _hf_online() if not force_offline else False
            local_only = force_offline or not online or _hf_cached(FLORENCE_MODEL_ID)

            # Step 1: stub missing transformers.utils helpers
            _stub_missing_transformers_utils()

            log("  [captioner] Loading Florence-2 …")

            if local_only and not _hf_cached(FLORENCE_MODEL_ID):
                log("  [captioner] not cached locally.")
                log(f"    huggingface-cli download {FLORENCE_MODEL_ID}")
                return False

            # Step 2: patch cached modeling_florence2.py
            _patch_florence_cached_file(log)

            dtype = torch.float16 if self.device == "cuda" else torch.float32

            orig_hf = os.environ.get("HF_HUB_OFFLINE")
            orig_tr = os.environ.get("TRANSFORMERS_OFFLINE")
            if local_only or force_offline:
                os.environ["HF_HUB_OFFLINE"]      = "1"
                os.environ["TRANSFORMERS_OFFLINE"] = "1"
            try:
                # Step 3: load with eager attention
                try:
                    self._model = AutoModelForCausalLM.from_pretrained(
                        FLORENCE_MODEL_ID,
                        torch_dtype=dtype,
                        trust_remote_code=True,
                        local_files_only=local_only,
                        attn_implementation="eager",
                    ).eval()
                except Exception as exc:
                    if not local_only and _is_offline_or_conn_error(exc):
                        log("  [captioner] Reachability error. Falling back to local files.")
                        log("  Running in offline mode.")
                        os.environ["HF_HUB_OFFLINE"] = "1"
                        os.environ["TRANSFORMERS_OFFLINE"] = "1"
                        self._model = AutoModelForCausalLM.from_pretrained(
                            FLORENCE_MODEL_ID,
                            torch_dtype=dtype,
                            trust_remote_code=True,
                            local_files_only=True,
                            attn_implementation="eager",
                        ).eval()
                    else:
                        raise

                # Step 4a: forced_bos/eos_token_id on sub-configs
                _patch_generation_compat(self._model)

                # Step 4b: language_model.generate() from MRO if absent
                _patch_florence_lang_generate(self._model)

                try:
                    self._processor = AutoProcessor.from_pretrained(
                        FLORENCE_MODEL_ID,
                        trust_remote_code=True,
                        local_files_only=local_only,
                    )
                except Exception as exc:
                    if not local_only and _is_offline_or_conn_error(exc):
                        log("  [captioner] Reachability error on processor. Falling back to local files.")
                        log("  Running in offline mode.")
                        os.environ["HF_HUB_OFFLINE"] = "1"
                        os.environ["TRANSFORMERS_OFFLINE"] = "1"
                        self._processor = AutoProcessor.from_pretrained(
                            FLORENCE_MODEL_ID,
                            trust_remote_code=True,
                            local_files_only=True,
                        )
                    else:
                        raise

                self._dtype = dtype
                self._ready = True
                log(f"  [captioner] Ready "
                    f"(device={self.device}, dtype={dtype}, attn=eager)")
                return True
            finally:
                _restore_env("HF_HUB_OFFLINE",      orig_hf)
                _restore_env("TRANSFORMERS_OFFLINE", orig_tr)

        except OSError as exc:
            if _is_offline_or_conn_error(exc):
                log("  [captioner] Reachability error during load.")
                log("  Running in offline mode.")
            log(f"  [captioner] OSError: {exc}")
            log(f"    huggingface-cli download {FLORENCE_MODEL_ID}")
            return False
        except Exception as exc:
            if _is_offline_or_conn_error(exc):
                log("  [captioner] Reachability error during load.")
                log("  Running in offline mode.")
            log(f"  [captioner] load error: {exc}")
            return False

    def caption(self, image) -> str:
        """Generate a detailed caption for a PIL Image."""
        import torch

        if max(image.width, image.height) > CAPTION_MAX_DIM:
            image = image.copy()
            image.thumbnail((CAPTION_MAX_DIM, CAPTION_MAX_DIM))

        self._model.to(self.device)
        try:
            inp = self._processor(
                text=CAPTION_MODE,
                images=image,
                return_tensors="pt",
            ).to(self.device, self._dtype)

            with torch.no_grad():
                generated_ids = self._generate(inp)

            raw = self._processor.batch_decode(
                generated_ids, skip_special_tokens=False
            )[0]
            result = self._processor.post_process_generation(
                raw,
                task=CAPTION_MODE,
                image_size=(image.width, image.height),
            )
            return result[CAPTION_MODE].strip()
        finally:
            self._model.cpu()
            torch.cuda.empty_cache()

    def _generate(self, inp: Any) -> Any:
        """Three-tier generate fallback: beam → greedy → manual forward."""
        import torch
        input_ids    = inp["input_ids"]
        pixel_values = inp["pixel_values"]

        # Strategy 1: beam search
        try:
            return self._model.generate(
                input_ids      = input_ids,
                pixel_values   = pixel_values,
                max_new_tokens = CAPTION_MAX_NEW_TOKENS,
                do_sample      = False,
                num_beams      = CAPTION_NUM_BEAMS,
            )
        except (AttributeError, TypeError) as exc:
            if ("generate" not in str(exc).lower()
                    and "attribute" not in str(exc).lower()):
                raise

        # Strategy 2: greedy
        try:
            return self._model.generate(
                input_ids      = input_ids,
                pixel_values   = pixel_values,
                max_new_tokens = CAPTION_MAX_NEW_TOKENS,
                do_sample      = False,
                num_beams      = 1,
            )
        except (AttributeError, TypeError):
            pass

        # Strategy 3: manual forward loop
        return self._manual_generate(input_ids, pixel_values)

    def _manual_generate(self, input_ids: Any, pixel_values: Any) -> Any:
        """
        Greedy decode via model.forward() + KV cache.
        Bypasses generate() delegation entirely.
        model.forward() works even when generate() doesn't.
        """
        import torch

        tok    = self._processor.tokenizer
        eos_id = getattr(tok, "eos_token_id", None)
        if eos_id is None:
            eos_id = tok.convert_tokens_to_ids("</s>")
        if isinstance(eos_id, list):
            eos_id = eos_id[0]
        if eos_id is None:
            eos_id = 2

        generated = input_ids.clone()
        past_kv   = None

        for _ in range(CAPTION_MAX_NEW_TOKENS):
            cur_ids = generated if past_kv is None else generated[:, -1:]
            cur_pv  = pixel_values if past_kv is None else None

            with torch.no_grad():
                out = self._model(
                    input_ids       = cur_ids,
                    pixel_values    = cur_pv,
                    past_key_values = past_kv,
                    use_cache       = True,
                    return_dict     = True,
                )

            next_id = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            past_kv = out.past_key_values
            generated = torch.cat([generated, next_id], dim=-1)

            if next_id.item() == eos_id:
                break

        return generated

    def unload(self, log: Callable[[str], None]) -> None:
        """Free captioner model from GPU/RAM."""
        if not self._ready:
            return
        import torch
        if self._model is not None:
            self._model.cpu()
            del self._model
        if self._processor is not None:
            del self._processor
        self._model = self._processor = self._dtype = None
        self._ready = False
        torch.cuda.empty_cache()
        gc.collect()
        log("  [captioner] Unloaded")


# ════════════════════════════════════════════════════════════════════════════
# EDGE MAPPER
# ════════════════════════════════════════════════════════════════════════════

class EdgeMapper:
    """HED-based edge detection for ControlNet conditioning."""

    def __init__(self, device: str) -> None:
        self.device = device
        self._hed   = None
        self._ready = False

    def load(self, log: Callable[[str], None]) -> bool:
        """Load HED detector from controlnet_aux."""
        if self._ready:
            return True

        force_offline = os.environ.get("SDHOPPER_OFFLINE") == "1" or os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1"

        try:
            from controlnet_aux import HEDdetector
            online     = _hf_online() if not force_offline else False
            local_only = force_offline or not online or _hf_cached(HED_MODEL_ID)
            log("  [edge] Loading HED detector …")
            if local_only and not _hf_cached(HED_MODEL_ID):
                log(f"  [edge] not cached — huggingface-cli download {HED_MODEL_ID}")
                return False
            orig_hf = os.environ.get("HF_HUB_OFFLINE")
            if local_only or force_offline:
                os.environ["HF_HUB_OFFLINE"] = "1"
            try:
                try:
                    self._hed   = HEDdetector.from_pretrained(HED_MODEL_ID)
                except Exception as exc:
                    if not local_only and _is_offline_or_conn_error(exc):
                        log("  [edge] Reachability error. Falling back to local files.")
                        log("  Running in offline mode.")
                        os.environ["HF_HUB_OFFLINE"] = "1"
                        self._hed = HEDdetector.from_pretrained(HED_MODEL_ID)
                    else:
                        raise
                self._ready = True
                log("  [edge] Ready")
                return True
            finally:
                _restore_env("HF_HUB_OFFLINE", orig_hf)
        except ImportError:
            log("  [edge] controlnet_aux not installed — pip install controlnet-aux")
            return False
        except Exception as exc:
            if _is_offline_or_conn_error(exc):
                log("  [edge] Reachability error during load.")
                log("  Running in offline mode.")
            log(f"  [edge] load error: {exc}")
            return False

    def detect(self, image) -> str:
        """Detect edges, resize to bucket, encode as hex/base64."""
        target = _bucket_size(image.width, image.height)
        edges  = self._hed(
            image, detect_resolution=512,
            image_resolution=max(target), safe=True,
        )
        buf = io.BytesIO()
        edges.resize(target).save(buf, format="WEBP", quality=EDGE_MAP_QUALITY)
        return _encode_image_bytes(buf.getvalue())

    def unload(self, log: Callable[[str], None]) -> None:
        """Free HED detector from GPU/RAM."""
        if not self._ready:
            return
        import torch
        del self._hed
        self._hed   = None
        self._ready = False
        torch.cuda.empty_cache()
        gc.collect()
        log("  [edge] Unloaded")


# ════════════════════════════════════════════════════════════════════════════
# AI CONFIG
# ════════════════════════════════════════════════════════════════════════════

@dataclass
class AIConfig:
    """Configuration for AI inference phases."""
    skip_scoring:       bool  = False
    skip_captioning:    bool  = False
    skip_edge_maps:     bool  = False
    score_batch_size:   int   = DEFAULT_SCORE_BATCH
    caption_batch_size: int   = DEFAULT_CAPTION_BATCH
    edge_batch_size:    int   = DEFAULT_EDGE_BATCH
    device:             str   = "cpu"
    model_path:         Path  = MODEL_PT_PATH
    db_path:            Path  = DEFAULT_DB_PATH
    caption_first:      bool  = False   # SDhopper mode: Florence-2 before scorer
    hesitancy_cleaner:  Optional[HesitancyCleaner] = None


# ════════════════════════════════════════════════════════════════════════════
# AI DATABASE WRAPPER
# Opens its own connection.  Assumes ProcessorDB has already migrated
# the schema (V1–V4 + AI columns).  Adds any missing AI columns if
# this is the first AI run against an older DB.
# ════════════════════════════════════════════════════════════════════════════

_NEW_PREVIEW_COLS: Dict[str, str] = {
    "scored":            "INTEGER NOT NULL DEFAULT 0",
    "score_overall":     "REAL",
    "score_quality":     "REAL",
    "score_composition": "REAL",
    "score_lighting":    "REAL",
    "score_color":       "REAL",
    "score_dof":         "REAL",
    "score_content":     "REAL",
    "captioned":         "INTEGER NOT NULL DEFAULT 0",
    "caption":           "TEXT",
    "edge_mapped":       "INTEGER NOT NULL DEFAULT 0",
    "edge_map_data":     "TEXT",
    "edge_map_encoding": "TEXT DEFAULT 'hex'",
    "ai_updated_at":     "TEXT",
}
_NEW_SESSION_COLS: Dict[str, str] = {
    "ai_status":     "TEXT DEFAULT 'pending'",
    "ai_updated_at": "TEXT",
}
_AI_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_previews_scored    ON previews(scored);
CREATE INDEX IF NOT EXISTS idx_previews_captioned ON previews(captioned);
CREATE INDEX IF NOT EXISTS idx_previews_edge      ON previews(edge_mapped);
"""
_REQUIRED_COLS = frozenset(_NEW_PREVIEW_COLS) | {
    "preview_id", "file_id", "preview_path"
}


class AIDB:
    """Thin DB wrapper for AI inference queries — opens its own connection."""

    def __init__(self, db_path: Path) -> None:
        if not db_path.exists():
            raise FileNotFoundError(
                f"Database not found: {db_path}\n"
                f"Run local_processor.py first."
            )
        self.path = Path(db_path)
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
        self._verify()

    def _connect_and_setup(self) -> None:
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")

    def _migrate(self) -> None:
        """Add any missing AI columns (idempotent)."""
        ep = self._cols("previews")
        es = self._cols("sessions")
        with self._lock:
            for col, td in _NEW_PREVIEW_COLS.items():
                if col not in ep:
                    with contextlib.suppress(sqlite3.OperationalError):
                        self.conn.execute(
                            f"ALTER TABLE previews ADD COLUMN {col} {td}"
                        )
            for col, td in _NEW_SESSION_COLS.items():
                if col not in es:
                    with contextlib.suppress(sqlite3.OperationalError):
                        self.conn.execute(
                            f"ALTER TABLE sessions ADD COLUMN {col} {td}"
                        )
            with contextlib.suppress(sqlite3.OperationalError):
                self.conn.executescript(_AI_INDEXES)
            self.conn.commit()

    def _verify(self) -> None:
        """Ensure all required columns are present."""
        missing = _REQUIRED_COLS - self._cols("previews")
        if missing:
            raise RuntimeError(
                f"Schema incomplete — missing columns: {sorted(missing)}"
            )

    def _cols(self, table: str) -> set:
        return {r[1] for r in
                self.conn.execute(f"PRAGMA table_info({table})").fetchall()}

    # ── Session queries ───────────────────────────────────────────────────

    def list_sessions(self) -> List[dict]:
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM sessions ORDER BY session_id DESC"
        ).fetchall()]

    def get_session(self, sid: int) -> Optional[dict]:
        r = self.conn.execute(
            "SELECT * FROM sessions WHERE session_id=?", (sid,)
        ).fetchone()
        return dict(r) if r else None

    def set_ai_status(self, sid: int, status: str) -> None:
        with self._lock:
            self.conn.execute(
                "UPDATE sessions SET ai_status=?, ai_updated_at=? "
                "WHERE session_id=?",
                (status, _now(), sid),
            )
            self.conn.commit()

    # ── Preview queries ───────────────────────────────────────────────────

    def get_previews(self, sid: int) -> List[PreviewRow]:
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
            (sid,),
        ).fetchall()
        return [
            PreviewRow(r["preview_id"], r["file_id"], r["preview_path"],
                       r["scored"], r["captioned"], r["edge_mapped"])
            for r in rows
        ]

    def get_unscored(self, sid: int) -> List[PreviewRow]:
        return [p for p in self.get_previews(sid) if not p.scored    and p.exists]

    def get_uncaptioned(self, sid: int) -> List[PreviewRow]:
        return [p for p in self.get_previews(sid) if not p.captioned and p.exists]

    def get_unmapped(self, sid: int) -> List[PreviewRow]:
        return [p for p in self.get_previews(sid) if not p.edge_mapped and p.exists]

    # ── Batch writes ──────────────────────────────────────────────────────

    def batch_write_scores(self, payloads: List[ScorePayload]) -> None:
        if not payloads:
            return
        now = _now()
        with self._lock:
            for p in payloads:
                sc = p.scores
                self.conn.execute(
                    """UPDATE previews SET scored=1,
                        score_overall=?,     score_quality=?,
                        score_composition=?, score_lighting=?,
                        score_color=?,       score_dof=?,
                        score_content=?,     ai_updated_at=?
                       WHERE preview_id=?""",
                    (sc.get("overall"),     sc.get("quality"),
                     sc.get("composition"), sc.get("lighting"),
                     sc.get("color"),       sc.get("dof"),
                     sc.get("content"),     now,
                     p.preview_id),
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

    # ── Phase reset ───────────────────────────────────────────────────────

    def reset_phase(self, sid: int, phase: str) -> int:
        col_map = {
            "scoring":    ("scored=0, score_overall=NULL, score_quality=NULL, "
                           "score_composition=NULL, score_lighting=NULL, "
                           "score_color=NULL, score_dof=NULL, score_content=NULL"),
            "captioning": "captioned=0, caption=NULL",
            "edge_maps":  "edge_mapped=0, edge_map_data=NULL",
        }
        if phase not in col_map:
            raise ValueError(f"Unknown phase {phase!r}")
        with self._lock:
            cur = self.conn.execute(
                f"UPDATE previews SET {col_map[phase]} "
                f"WHERE file_id IN (SELECT file_id FROM files WHERE session_id=?)",
                (sid,),
            )
            self.conn.commit()
            return cur.rowcount

    # ── Summary ───────────────────────────────────────────────────────────

    def ai_summary(self, sid: int) -> dict:
        rows    = self.get_previews(sid)
        total   = len(rows)
        present = sum(1 for r in rows if r.exists)
        scored  = sum(1 for r in rows if r.scored)
        cap     = sum(1 for r in rows if r.captioned)
        mapped  = sum(1 for r in rows if r.edge_mapped)
        return {
            "total_previews":  total,
            "present_on_disk": present,
            "scored":          scored,
            "captioned":       cap,
            "edge_mapped":     mapped,
            "unscored":        present - scored,
            "uncaptioned":     present - cap,
            "unmapped":        present - mapped,
        }

    def close(self) -> None:
        self.conn.close()


# ════════════════════════════════════════════════════════════════════════════
# AI ENGINE
# ════════════════════════════════════════════════════════════════════════════

class AIProcessorEngine:
    """
    Orchestrates the three AI inference phases (scoring, captioning, edge maps)
    against a session's previews.

    Imported and driven by local_processor.py — not a standalone runner.
    Supports pause/resume, cancellation, progress callbacks, and batching.
    """

    def __init__(
        self,
        config:   AIConfig,
        log:      Callable[[str], None]                           = print,
        progress: Optional[Callable[[str, int, int, str], None]] = None,
        cancel:   Optional[threading.Event]                       = None,
    ) -> None:
        self.config    = config
        self._log      = log
        self._prog     = progress or (lambda *a: None)
        self.cancel    = cancel or threading.Event()
        self._pause    = threading.Event()
        self._pause.set()
        self.db:       Optional[AIDB] = None
        self.scorer    = AestheticScorer(config.model_path, config.device)
        self.captioner = FlorenceCaptioner(config.device)
        self.edger     = EdgeMapper(config.device)

    def pause(self)  -> None:
        """Pause inference (VRAM held)."""
        self._pause.clear()

    def resume(self) -> None:
        """Resume paused inference."""
        self._pause.set()

    @property
    def is_paused(self) -> bool:
        return not self._pause.is_set()

    def _check(self) -> None:
        """Check for pause or cancellation between images."""
        if not self._pause.is_set():
            self._log("  ⏸  Paused (VRAM held)")
            self._pause.wait()
        if self.cancel.is_set():
            raise InterruptedError("Cancelled")

    def unload_all(self) -> None:
        """Unload all models from GPU/RAM."""
        self.scorer.unload(self._log)
        self.captioner.unload(self._log)
        self.edger.unload(self._log)

    def run(self, session_id: int) -> dict:
        """
        Run AI inference on all pending previews for a session.

        Returns a result dict with status, counts, and elapsed time.
        Detects missing dependencies and reports them clearly instead
        of silently reporting "completed" with zero work done.
        """
        self._log("=" * 60)
        self._log(f"ai_process.py  —  session {session_id}")
        self._log(f"  DB      : {self.config.db_path}")
        self._log(f"  Device  : {self.config.device}")
        self._log(f"  Network : {'online' if _hf_online() else 'OFFLINE'}")
        self._log(f"  Batch   : {'ON' if self.config.caption_first else 'OFF'}")
        self._log(
            f"  Score/Caption/Edge : "
            f"{'skip' if self.config.skip_scoring   else 'on'} / "
            f"{'skip' if self.config.skip_captioning else 'on'} / "
            f"{'skip' if self.config.skip_edge_maps  else 'on'}"
        )

        # ── Pre-flight dependency check ───────────────────────────────
        deps = _probe_ai_deps()
        dep_lines = []
        for pkg, avail in deps.items():
            status = "✓" if avail else "✗ MISSING"
            dep_lines.append(f"  {pkg}: {status}")
        self._log("  Dependencies:")
        for ln in dep_lines:
            self._log(f"    {ln}")

        missing_pkgs = [p for p, ok in deps.items() if not ok]
        # torch is required for ALL AI phases — fail fast if absent
        if not deps.get("torch", False):
            self._log("")
            self._log("  ✗ FATAL: torch is not installed.")
            self._log("    No AI processing is possible without PyTorch.")
            self._log("    Install:  pip install torch torchvision")
            if not deps.get("controlnet_aux", False):
                self._log("              pip install controlnet-aux")
            self._log("")
            self._log("  AI session NOT marked as completed ")
            self._log("  (will retry automatically after dependencies are installed)")
            self._log("=" * 60)
            # Open DB just to set status, if possible
            try:
                db = AIDB(self.config.db_path)
                db.set_ai_status(session_id, "deps_missing")
                db.close()
            except Exception:
                pass
            return {
                "status":       "deps_missing",
                "session_id":   session_id,
                "missing_deps": missing_pkgs,
                "scored":       0,
                "captioned":    0,
                "edge_mapped":  0,
                "elapsed_s":    0.0,
                "device":       self.config.device,
            }

        self._log("=" * 60)

        self.db  = AIDB(self.config.db_path)
        sess     = self.db.get_session(session_id)
        if not sess:
            raise ValueError(f"Session {session_id} not found")

        self._log(f"  Session : {sess.get('session_name', '?')}")
        self._log(f"  Source  : {sess.get('source_folder', '?')}")
        sm = self.db.ai_summary(session_id)
        self._log(
            f"  Previews: {sm['total_previews']} total, "
            f"{sm['present_on_disk']} on disk"
        )
        self._log(
            f"  Pending : scored={sm['unscored']}  "
            f"captioned={sm['uncaptioned']}  edge={sm['unmapped']}"
        )
        if sm["present_on_disk"] == 0:
            raise RuntimeError(
                "No previews on disk. Run local_processor.py first."
            )

        self.db.set_ai_status(session_id, "running")
        t0 = time.monotonic()
        try:
            if self.config.caption_first:
                # SDhopper mode: Florence-2 before scoring, HED last
                self._phase_captioning(session_id)
                self._phase_scoring(session_id)
                self._phase_edge_maps(session_id)
            else:
                # Standard: score → caption → edge
                self._phase_scoring(session_id)
                self._phase_captioning(session_id)
                self._phase_edge_maps(session_id)
        except InterruptedError:
            self.db.set_ai_status(session_id, "interrupted")
            self._log("\n✋ Interrupted — progress saved to DB")
            self.db.close()
            return {"status": "interrupted", "session_id": session_id}
        except Exception as exc:
            self.db.set_ai_status(session_id, "error")
            self._log(f"\n✗ Error: {exc}")
            self.db.close()
            raise

        elapsed = time.monotonic() - t0
        final   = self.db.ai_summary(session_id)

        # ── Detect "all phases skipped" due to partial dep issues ─────
        had_pending = (
            sm["unscored"] > 0
            or sm["uncaptioned"] > 0
            or sm["unmapped"] > 0
        )
        did_nothing = (
            final["scored"] == sm.get("scored", 0)
            and final["captioned"] == sm.get("captioned", 0)
            and final["edge_mapped"] == sm.get("edge_mapped", 0)
        )

        if had_pending and did_nothing and missing_pkgs:
            # All phases had work but all were skipped — deps problem
            status_label = "deps_missing"
            self.db.set_ai_status(session_id, "deps_missing")
            self._log("")
            self._log("  ⚠ ALL AI phases skipped — missing dependencies:")
            for pkg in missing_pkgs:
                self._log(f"    • {pkg}")
            self._log("  Session NOT marked completed (will retry after install)")
        elif had_pending and did_nothing:
            # All phases had work but all failed for other reasons
            status_label = "all_skipped"
            self.db.set_ai_status(session_id, "all_skipped")
            self._log("")
            self._log("  ⚠ ALL AI phases skipped — check model files and logs")
        else:
            status_label = "completed"
            self.db.set_ai_status(session_id, "completed")

        self.db.close()

        result = {
            "status":       status_label,
            "session_id":   session_id,
            "session_name": sess.get("session_name", ""),
            "scored":       final["scored"],
            "captioned":    final["captioned"],
            "edge_mapped":  final["edge_mapped"],
            "elapsed_s":    round(elapsed, 1),
            "device":       self.config.device,
        }
        if missing_pkgs:
            result["missing_deps"] = missing_pkgs

        self._log("\n" + "=" * 60)
        if status_label == "completed":
            self._log("AI COMPLETE")
        else:
            self._log(f"AI FINISHED — status: {status_label}")
        for k, v in result.items():
            if k != "status":
                self._log(f"  {k}: {v}")
        self._log("=" * 60)
        return result

    # ── Phase A: Aesthetic Scoring ────────────────────────────────────────

    def _phase_scoring(self, sid: int) -> None:
        self._log("\nPhase A · Aesthetic Scoring")
        if self.config.skip_scoring:
            self._log("  SKIP (--skip-scoring)"); return
        pending = self.db.get_unscored(sid)
        self._log(f"  Pending: {len(pending)}")
        if not pending:
            self._log("  Nothing to do"); return
        if not self.scorer.load(self._log):
            self._log("  Scoring unavailable — skipping"); return
        from PIL import Image
        buf: List[ScorePayload] = []
        bs = self.config.score_batch_size
        try:
            for i, row in enumerate(pending):
                self._check()
                try:
                    img    = Image.open(row.abs_path).convert("RGB")
                    scores = self.scorer.score(img)
                    buf.append(ScorePayload(row.preview_id, scores))
                    self._log(
                        f"    [{i+1}/{len(pending)}] {row.abs_path.name}: "
                        + "  ".join(f"{k[:3]}={v:+.2f}"
                                    for k, v in scores.items())
                    )
                except Exception as exc:
                    self._log(f"    ✗ {row.abs_path.name}: {exc}")
                if len(buf) >= bs:
                    self.db.batch_write_scores(buf)
                    self._log(f"    → {len(buf)} scores written")
                    buf = []
                self._prog(Phase.SCORING, i + 1, len(pending), row.abs_path.name)
        finally:
            if buf:
                self.db.batch_write_scores(buf)
                self._log(f"    → {len(buf)} scores written (flush)")
            self.scorer.unload(self._log)

    # ── Phase B: Captioning ───────────────────────────────────────────────

    def _phase_captioning(self, sid: int) -> None:
        self._log("\nPhase B · Captioning")
        if self.config.skip_captioning:
            self._log("  SKIP (--skip-captioning)"); return
        pending = self.db.get_uncaptioned(sid)
        self._log(f"  Pending: {len(pending)}")
        if not pending:
            self._log("  Nothing to do"); return
        if not self.captioner.load(self._log):
            self._log("  Captioning unavailable — skipping"); return
        from PIL import Image
        cleaner = self.config.hesitancy_cleaner
        buf: List[CaptionPayload] = []
        bs = self.config.caption_batch_size
        try:
            for i, row in enumerate(pending):
                self._check()
                try:
                    img = Image.open(row.abs_path).convert("RGB")
                    cap = self.captioner.caption(img)
                    # Apply hesitancy cleaning before DB write
                    if cleaner is not None:
                        cap = cleaner.clean(cap)
                    buf.append(CaptionPayload(row.preview_id, cap))
                    wc  = len(cap.split())
                    self._log(
                        f"    [{i+1}/{len(pending)}] {row.abs_path.name} "
                        f"({wc}w): {cap[:90]}"
                        + ("…" if len(cap) > 90 else "")
                    )
                except Exception as exc:
                    self._log(f"    ✗ {row.abs_path.name}: {exc}")
                if len(buf) >= bs:
                    self.db.batch_write_captions(buf)
                    self._log(f"    → {len(buf)} captions written")
                    buf = []
                self._prog(Phase.CAPTIONING, i + 1, len(pending), row.abs_path.name)
        finally:
            if buf:
                self.db.batch_write_captions(buf)
                self._log(f"    → {len(buf)} captions written (flush)")
            self.captioner.unload(self._log)

    # ── Phase C: Edge Maps ────────────────────────────────────────────────

    def _phase_edge_maps(self, sid: int) -> None:
        self._log("\nPhase C · Edge Maps")
        if self.config.skip_edge_maps:
            self._log("  SKIP (--skip-edge-maps)"); return
        pending = self.db.get_unmapped(sid)
        self._log(f"  Pending: {len(pending)}")
        if not pending:
            self._log("  Nothing to do"); return
        if not self.edger.load(self._log):
            self._log("  Edge mapping unavailable — skipping"); return
        from PIL import Image
        buf: List[EdgePayload] = []
        bs = self.config.edge_batch_size
        try:
            for i, row in enumerate(pending):
                self._check()
                try:
                    img  = Image.open(row.abs_path).convert("RGB")
                    data = self.edger.detect(img)
                    kb   = (len(data) / 2 / 1024 if EDGE_MAP_ENCODING == "hex"
                            else len(data) * 3 / 4 / 1024)
                    buf.append(EdgePayload(row.preview_id, data, EDGE_MAP_ENCODING))
                    self._log(
                        f"    [{i+1}/{len(pending)}] "
                        f"{row.abs_path.name}: {kb:.1f} KB"
                    )
                except Exception as exc:
                    self._log(f"    ✗ {row.abs_path.name}: {exc}")
                if len(buf) >= bs:
                    self.db.batch_write_edge_maps(buf)
                    self._log(f"    → {len(buf)} edge maps written")
                    buf = []
                self._prog(Phase.EDGE_MAPS, i + 1, len(pending), row.abs_path.name)
        finally:
            if buf:
                self.db.batch_write_edge_maps(buf)
                self._log(f"    → {len(buf)} edge maps written (flush)")
            self.edger.unload(self._log)


# ════════════════════════════════════════════════════════════════════════════
# DEPENDENCY PROBE
# ════════════════════════════════════════════════════════════════════════════

def _probe_ai_deps() -> Dict[str, bool]:
    """
    Check availability of required AI packages.

    Returns a dict of {package_name: is_available}.
    This runs BEFORE any model loading so we can fail fast with
    actionable feedback instead of silently skipping all phases.
    """
    deps: Dict[str, bool] = {}

    # torch — required for ALL AI phases
    try:
        import torch  # noqa: F401
        deps["torch"] = True
    except ImportError:
        deps["torch"] = False

    # transformers — required for scoring + captioning
    try:
        import transformers  # noqa: F401
        deps["transformers"] = True
    except ImportError:
        deps["transformers"] = False

    # controlnet_aux — required for edge maps only
    try:
        import controlnet_aux  # noqa: F401
        deps["controlnet_aux"] = True
    except ImportError:
        deps["controlnet_aux"] = False

    # PIL — required for all image loading
    try:
        from PIL import Image  # noqa: F401
        deps["pillow"] = True
    except ImportError:
        deps["pillow"] = False

    return deps


# ════════════════════════════════════════════════════════════════════════════
# DEVICE DETECTION
# ════════════════════════════════════════════════════════════════════════════

def _pick_device(requested: str) -> str:
    """Resolve a device string ('auto', 'cuda', 'mps', 'cpu') to a usable device."""
    if requested not in ("auto", "cuda", "mps", "cpu"):
        return "cpu"
    try:
        import torch
        if requested == "auto":
            if torch.cuda.is_available():
                return "cuda"
            if (hasattr(torch.backends, "mps")
                    and torch.backends.mps.is_available()):
                return "mps"
            return "cpu"
        if requested == "cuda" and not torch.cuda.is_available():
            return "cpu"
        if requested == "mps":
            if (hasattr(torch.backends, "mps")
                    and torch.backends.mps.is_available()):
                return "mps"
            return "cpu"
        return requested
    except ImportError:
        return "cpu"
