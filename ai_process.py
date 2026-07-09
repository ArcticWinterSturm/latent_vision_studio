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

__version__ = "4.0.0"

# ════════════════════════════════════════════════════════════════════════════
# TRANSFORMERS 4.52+ COMPAT SHIM  (DaViT / Florence-2 init fix)
#
# Background — https://github.com/huggingface/transformers/issues/38358
# transformers >= 4.52 has a bug in PreTrainedModel.initialize_weights():
#
#     if hasattr(module, "_init_weights"):          # gates on OLD name
#         module.smart_apply(module._initialize_weights)   # but calls NEW name
#
# Modules that define `_init_weights` (the convention used by Florence-2's
# DaViT vision backbone — see modeling_florence2.py:618) trip this with:
#
#     AttributeError: 'DaViT' object has no attribute '_initialize_weights'
#
# The Florence model card pins transformers <= 4.51.3 as the workaround.
# We can't always control the user's pip state (an off-chain installer
# fix is the proper place to pin), so we ALSO provide this runtime shim:
# alias _initialize_weights -> _init_weights on torch.nn.Module so any
# class that has the old method gets the new name for free.
#
# Conditions for the shim to apply:
#   * torch is importable (else AI is broken anyway and we error elsewhere)
#   * nn.Module doesn't already have _initialize_weights (won't clobber
#     a future torch / transformers version that defines it natively)
#
# Performance: the shim adds one attribute lookup per .smart_apply() call,
# which fires once per model load. Imperceptible.
# ════════════════════════════════════════════════════════════════════════════
try:
    import torch.nn as _nn
    if not hasattr(_nn.Module, "_initialize_weights"):
        def _bl_compat_initialize_weights(self, *args, **kwargs):
            """Delegate to _init_weights for modules that only define the
            old (Florence-2 / DaViT / Qwen-VL Resampler / ...) name.

            Returns None if neither method exists — transformers will then
            silently skip init for that module, which is the same behaviour
            as if the buggy hasattr() check had failed.
            """
            fn = getattr(self, "_init_weights", None)
            if callable(fn):
                return fn(*args, **kwargs)
            return None
        _nn.Module._initialize_weights = _bl_compat_initialize_weights  # type: ignore[assignment]
        _BL_DAVIT_SHIM_APPLIED = True
    else:
        _BL_DAVIT_SHIM_APPLIED = False
except Exception:
    # torch missing — the FATAL dep check downstream will catch this and
    # tell the user. Don't shadow that error with a shim-install error.
    _BL_DAVIT_SHIM_APPLIED = False


# ════════════════════════════════════════════════════════════════════════════
# IMPORTS FROM LOCAL_PROCESSOR (shared types, constants, helpers)
# ════════════════════════════════════════════════════════════════════════════

from local_processor import (
    ProcessorDB, PreviewRow, ScorePayload, CaptionPayload, EdgePayload,
    Phase, HesitancyCleaner, _now, _safe_relpath, _bucket_size,  # HesitancyCleaner kept for back-compat (no-op shim)
    FLORENCE_MODEL_ID, CLIP_MODEL_ID, HED_MODEL_ID, SCORE_CATEGORIES,
    EDGE_MAP_QUALITY, EDGE_MAP_ENCODING, CAPTION_MODE, MODEL_PT_PATH,
    DEFAULT_DB_PATH, MIN_PREVIEW_BYTES,
)

# ════════════════════════════════════════════════════════════════════════════
# OPTIONAL: HESITANCY PARSER (caption cleaner)
#
# Imported lazily. If hesitancy_parser.py is missing, captions are written
# to the DB unchanged — no warning, no fallback chatter. This module is
# part of the LVS upstream tooling and is *optional* on the ingest side.
# ════════════════════════════════════════════════════════════════════════════

_HAVE_HESITANCY = False
try:
    from hesitancy_parser import HesitancyParser  # type: ignore
    _HAVE_HESITANCY = True
except Exception:
    HesitancyParser = None  # type: ignore[assignment,misc]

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

# Shared AI Generation Parameters (alterable mid-run)
AI_GEN_PARAMS = {
    "do_sample": False,
    "temperature": 0.0,
    "top_k": None,
    "top_p": None
}

_GEN_COMPAT_ATTRS = ("forced_bos_token_id", "forced_eos_token_id")

# Sentinel written into patched files so we never double-patch
_PATCH_SENTINEL = "# PATCHED_BY_AI_PROCESS_NO_FLASH_ATTN"


# ════════════════════════════════════════════════════════════════════════════
# HF OFFLINE PROBE
# ════════════════════════════════════════════════════════════════════════════

_HF_ONLINE_CACHE: Optional[bool] = None
_HF_PROBE_LOCK = threading.Lock()


def _hf_online(log: Optional[Callable[[str], None]] = None) -> bool:
    """Check whether huggingface.co is reachable (cached after first probe).

    Returns False immediately (no socket call) if all three model-weights
    directories exist in the local HF cache — we don't need to go online.
    This avoids firewall prompts and 3s timeouts on every startup when
    the user already has everything downloaded.
    """
    global _HF_ONLINE_CACHE
    if os.environ.get("SDHOPPER_OFFLINE") == "1" or os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1":
        _HF_ONLINE_CACHE = False
        return False
    with _HF_PROBE_LOCK:
        if _HF_ONLINE_CACHE is not None:
            return _HF_ONLINE_CACHE
        # Quick check: are ALL models cached locally?  If yes, skip the
        # network probe entirely — we don't need to go online and the
        # user won't get a firewall prompt for a connection we'll never use.
        try:
            _all_cached = (_hf_cached(FLORENCE_MODEL_ID)
                           and _hf_cached(CLIP_MODEL_ID)
                           and _hf_cached(HED_MODEL_ID))
        except Exception:
            _all_cached = False
        if _all_cached:
            _HF_ONLINE_CACHE = False
            if log is not None:
                try:
                    log("  [net] All model weights cached — offline mode")
                except Exception:
                    pass
            return False
        # Announce the probe BEFORE the socket call. The firewall prompt
        # appears on the same UI thread and the user needs context.
        if log is not None:
            try:
                log("  [net] Probing huggingface.co:443 "
                    "(your firewall may ask Python for permission)")
            except Exception:
                pass
        try:
            socket.create_connection(("huggingface.co", 443),
                                     timeout=HF_CONNECT_TIMEOUT)
            _HF_ONLINE_CACHE = True
            if log is not None:
                try:
                    log("  [net] huggingface.co reachable — online mode")
                except Exception:
                    pass
        except OSError as exc:
            _HF_ONLINE_CACHE = False
            if log is not None:
                try:
                    log(f"  [net] huggingface.co unreachable ({exc.__class__.__name__}) "
                        "— offline mode, will use cached weights only")
                except Exception:
                    pass
        return _HF_ONLINE_CACHE


def _is_offline_or_conn_error(exc: Exception) -> bool:
    """Return True if the exception indicates a network/connectivity/DNS issue.

    Note: do NOT match bare 'huggingface.co' or generic 'connect to' phrases
    because HF's offline error says "We couldn't connect to 'https://huggingface.co'
    to load the files, and couldn't find them in the cached files." — that is a
    local cache miss, not a network failure. Real network errors will have
    ConnectionError / MaxRetryError / NameResolutionError in the exception type
    name or message, which the terms below catch correctly.
    """
    err_str = str(exc).lower()
    for term in ("nameresolutionerror", "connectionerror", "maxretryerror",
                 "dns", "dial", "temporary failure in name resolution",
                 "unreachable"):
        if term in err_str:
            return True
    return False



def _hf_cached(model_id: str) -> bool:
    """Check whether a HuggingFace model has cached snapshots on disk.

    Checks both the new hub layout (HF_HOME/hub/models--<slug>/snapshots/)
    and the legacy layout (HF_HOME/models--<slug>/snapshots/).
    """
    local_cache = SCRIPT_DIR / ".hf-cache"
    default_cache = local_cache if local_cache.is_dir() else Path.home() / ".cache" / "huggingface"
    cache = Path(os.environ.get("HF_HOME", default_cache))
    slug = model_id.replace("/", "--")
    # New hub layout
    snap = cache / "hub" / f"models--{slug}" / "snapshots"
    if snap.is_dir() and any(snap.iterdir()):
        return True
    # Legacy layout (used by some models like lllyasviel/Annotators)
    snap = cache / f"models--{slug}" / "snapshots"
    return snap.is_dir() and any(snap.iterdir())


def _hf_snapshot_dir(model_id: str) -> Optional[Path]:
    """Return the most-recent snapshot directory for a cached model, or None.

    Checks both the new hub layout and the legacy layout.
    """
    local_cache = SCRIPT_DIR / ".hf-cache"
    default_cache = local_cache if local_cache.is_dir() else Path.home() / ".cache" / "huggingface"
    cache = Path(os.environ.get("HF_HOME", default_cache))
    slug = model_id.replace("/", "--")
    candidates = []
    # New hub layout
    snaps = cache / "hub" / f"models--{slug}" / "snapshots"
    if snaps.is_dir():
        candidates.extend(d for d in snaps.iterdir() if d.is_dir())
    # Legacy layout
    snaps = cache / f"models--{slug}" / "snapshots"
    if snaps.is_dir():
        candidates.extend(d for d in snaps.iterdir() if d.is_dir())
    if not candidates:
        return None
    return max(candidates, key=lambda d: d.stat().st_mtime)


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


def _find_florence_modeling_files(log: Callable[[str], None]) -> List[Path]:
    """Find all cached copies of modeling_florence2.py across cache layouts.

    HuggingFace uses two parallel cache structures:
      - HF hub cache:    HF_HOME/hub/models--<slug>/snapshots/<commit>/modeling_florence2.py
      - Legacy layout:   HF_HOME/models--<slug>/snapshots/<commit>/modeling_florence2.py
      - Transformers cache: HF_HOME/transformers/models--<slug>/snapshots/<commit>/
    Both may exist; both may be loaded depending on which cache resolves first.
    We also check the blob files themselves since symlinks resolve to them.
    """
    from pathlib import Path as _P
    import os as _os

    _local_cache = SCRIPT_DIR / ".hf-cache"
    _default_cache = _local_cache if _local_cache.is_dir() else _P.home() / ".cache" / "huggingface"
    cache = _P(_os.environ.get("HF_HOME", _default_cache))
    slug = FLORENCE_MODEL_ID.replace("/", "--")
    files: List[Path] = []

    # Commit hash from hub refs
    refs_main = cache / "hub" / f"models--{slug}" / "refs" / "main"
    commit = None
    if refs_main.exists():
        commit = refs_main.read_text().strip()
        log(f"  [patch] Florence commit: {commit[:12]}")

    # Search all known cache layouts — hub, legacy (no hub/ prefix), and transformers
    candidates = [
        cache / "hub" / f"models--{slug}" / "snapshots",      # new hub layout
        cache / f"models--{slug}" / "snapshots",              # legacy layout (no hub/)
        cache / "transformers" / f"models--{slug}" / "snapshots",
        cache / "modules" / "transformers_modules" / FLORENCE_MODEL_ID,
    ]

    seen_resolved: set = set()
    for base in candidates:
        if not base.is_dir():
            continue
        # Search for modeling_florence2.py in any subdirectory
        for p in base.rglob("modeling_florence2.py"):
            resolved = p.resolve()
            if resolved not in seen_resolved:
                seen_resolved.add(resolved)
                files.append(p)
                log(f"  [patch] Found: {p}")

    if not files:
        # Last resort: check the downloads/ folder alongside the script
        local = SCRIPT_DIR / "downloads" / "modeling_florence2.py"
        if local.exists():
            files.append(local)
            log(f"  [patch] Found (local): {local}")

    return files


def _patch_modeling_file(target: Path, log: Callable[[str], None]) -> bool:
    """Patch a single modeling_florence2.py so it parses cleanly without flash_attn.

    Strategy (v4.1.5+): for every ``if is_flash_attn_2_available():`` block
    in the file, REWRITE the entire block (header + all indented body
    lines, blank lines included) as::

        if False:  # flash_attn disabled by Batchline runtime patcher
            pass

    Why this is correct:
      * Python always parses the result (no dangling ``if`` with a
        commented body — that was the v4.1.4 SyntaxError on line 62).
      * Transformers' ``check_imports()`` text-scans for "from flash_attn
        import" — those substrings are gone after the rewrite, so the
        scan passes.
      * ``is_flash_attn_2_available()`` would have returned False on a
        flash_attn-less install anyway, so runtime behaviour is identical
        — the `if False` branch is dead code at runtime too.

    Idempotent: writes a sentinel comment at the file's end and bails
    early on subsequent runs.

    Older v4.1.4 patches sometimes left ``if is_flash_attn_2_available():``
    followed by a commented body (broken Python). This routine ALSO heals
    that case: even if the file is currently a SyntaxError, the text
    rewrite still finds the header line and replaces the whole block,
    producing valid output. If the file was already broken AND already
    sentinel'd by the old patcher, the caller should delete the
    sentinel comment (or the whole modeling file from the cache) so
    this routine can re-patch it cleanly.
    """
    try:
        content = target.read_text(encoding="utf-8")
    except OSError as exc:
        log(f"  [patch] Cannot read {target}: {exc}")
        return False

    if _PATCH_SENTINEL in content:
        # File claims to be patched. Verify it actually parses — if not,
        # the v4.1.4 patcher left it broken; strip the sentinel and
        # re-patch from the .orig backup if we have one.
        try:
            compile(content, str(target), "exec")
            log(f"  [patch] Already patched: {target.name}")
            return True
        except SyntaxError as exc:
            log(f"  [patch] Sentinel present but file is broken ({exc.msg}); "
                f"re-patching from scratch")
            backup = target.with_suffix(".py.orig")
            if backup.exists():
                try:
                    content = backup.read_text(encoding="utf-8")
                    log(f"  [patch] Restored from {backup.name}")
                except OSError:
                    pass
            else:
                # No backup — fall through and try to heal in place by
                # stripping the sentinel and the old half-patches.
                content = content.replace(_PATCH_SENTINEL, "")

    # Backup original (only if we don't already have one)
    backup = target.with_suffix(".py.orig")
    if not backup.exists():
        try:
            shutil.copy2(target, backup)
            log(f"  [patch] Backup: {backup.name}")
        except OSError:
            pass

    new_content, n_blocks = _rewrite_flash_attn_blocks(content)

    if n_blocks > 0:
        new_content += f"\n{_PATCH_SENTINEL}\n"
        # Verify the rewrite parses before committing it to disk —
        # nothing worse than a patcher that itself produces SyntaxErrors.
        try:
            compile(new_content, str(target), "exec")
        except SyntaxError as exc:
            log(f"  [patch] Refusing to write broken patch: {exc.msg} "
                f"(line {exc.lineno})")
            return False
        target.write_text(new_content, encoding="utf-8")
        log(f"  [patch] Patched {n_blocks} flash_attn block(s) in {target.name}")
        return True
    else:
        # No blocks found — file structure may differ. Still mark with
        # sentinel so we don't re-attempt on every load.
        new_content += f"\n{_PATCH_SENTINEL}\n"
        target.write_text(new_content, encoding="utf-8")
        log(f"  [patch] No flash_attn blocks found in {target.name} — sentinel added")
        return True


def _rewrite_flash_attn_blocks(content: str) -> Tuple[str, int]:
    """Find every ``if is_flash_attn_2_available():`` block and replace
    the whole thing (header + body) with ``if False: pass``. Returns the
    rewritten content and the count of blocks replaced.

    Body detection: lines indented strictly more than the header, plus
    blank lines that are sandwiched between body lines (so a block can
    contain blank separators). The block ends at the first non-blank
    line whose indent is <= the header's indent.
    """
    HEADER = "if is_flash_attn_2_available():"
    REPLACEMENT_LINES = (
        "if False:  # flash_attn disabled by Batchline runtime patcher\n",
        "    pass\n",
    )

    lines = content.splitlines(keepends=True)
    out: List[str] = []
    i = 0
    replaced = 0
    while i < len(lines):
        line = lines[i]
        if line.strip() == HEADER:
            indent = len(line) - len(line.lstrip())
            for repl in REPLACEMENT_LINES:
                out.append(" " * indent + repl)
            # Skip header
            i += 1
            # Skip body
            while i < len(lines):
                bl = lines[i]
                bstripped = bl.strip()
                if bstripped == "":
                    # Look ahead past blank lines
                    j = i + 1
                    while j < len(lines) and lines[j].strip() == "":
                        j += 1
                    if j >= len(lines):
                        break
                    nxt_indent = len(lines[j]) - len(lines[j].lstrip())
                    if nxt_indent > indent:
                        i += 1
                        continue
                    break
                bl_indent = len(bl) - len(bl.lstrip())
                if bl_indent <= indent:
                    break
                i += 1
            replaced += 1
        else:
            out.append(line)
            i += 1
    return ("".join(out), replaced)


def _patch_florence_cached_file(log: Callable[[str], None]) -> bool:
    """
    Patch ALL cached copies of modeling_florence2.py to disable flash_attn blocks.

    Returns True if at least one file was patched successfully.
    Returns False if no files could be found or all patches failed.

    Why this is necessary:
      transformers.dynamic_module_utils.check_imports() text-scans the modeling
      file and raises ImportError if flash_attn packages are absent, BEFORE any
      Python in the file executes. The is_flash_attn_2_available() runtime guard
      is invisible to the static scanner.

    Additionally, simply commenting out import lines inside the `if` block
    leaves a bare "if ...:" with no body, which is a SyntaxError in Python 3.14.
    We comment out the entire if block header to avoid both issues.
    """
    from pathlib import Path as _P
    import os as _os

    files = _find_florence_modeling_files(log)

    if not files:
        log("  [patch] No modeling_florence2.py found in any cache location")
        # Last-ditch: try to find via importlib resolution
        try:
            import importlib.util
            spec = importlib.util.find_spec("transformers")
            if spec and spec.origin:
                _tx_root = _P(spec.origin).parent
                _mod_cache = _tx_root / "modules" / "transformers_modules" / FLORENCE_MODEL_ID
                if _mod_cache.is_dir():
                    for _p in _mod_cache.rglob("modeling_florence2.py"):
                        files.append(_p)
                        log(f"  [patch] Found via importlib: {_p}")
        except Exception:
            pass

    if not files:
        log("  [patch] Cannot locate modeling_florence2.py — captioning will likely fail")
        return False

    any_ok = False
    for target in files:
        try:
            if _patch_modeling_file(target, log):
                any_ok = True
        except Exception as exc:
            log(f"  [patch] Error patching {target}: {exc}")

    return any_ok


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
        self._log       = None          # set in load(); used for 1-shot raw dump
        self._raw_logged = False        # debug: dump first raw head vector once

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

            online     = _hf_online(log) if not force_offline else False
            local_only = force_offline or not online or _hf_cached(CLIP_MODEL_ID)

            # Resolve local snapshot path when offline — pass it directly to
            # from_pretrained so HF never attempts a hub network lookup at all.
            _clip_snap = _hf_snapshot_dir(CLIP_MODEL_ID) if (local_only or force_offline) else None
            _clip_src  = str(_clip_snap) if _clip_snap else CLIP_MODEL_ID
            if _clip_snap:
                log(f"  [scorer] Loading CLIP from local snapshot: {_clip_snap.name}")
            class _ScorerNet(nn.Module):
                def __init__(si) -> None:
                    super().__init__()
                    try:
                        si.backbone = CLIPVisionModel.from_pretrained(
                            _clip_src,
                            local_files_only=local_only,
                            use_safetensors=False,  # cached as pytorch_model.bin
                        )
                    except Exception as exc:
                        if not local_only and _is_offline_or_conn_error(exc):
                            log("  [scorer] Reachability error. Falling back to local files.")
                            log("  Running in offline mode.")
                            os.environ["HF_HUB_OFFLINE"] = "1"
                            os.environ["TRANSFORMERS_OFFLINE"] = "1"
                            _snap_fb = _hf_snapshot_dir(CLIP_MODEL_ID)
                            si.backbone = CLIPVisionModel.from_pretrained(
                                str(_snap_fb) if _snap_fb else CLIP_MODEL_ID,
                                local_files_only=True,
                                use_safetensors=False,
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
                        _clip_src, local_files_only=local_only
                    )
                except Exception as exc:
                    if not local_only and _is_offline_or_conn_error(exc):
                        log("  [scorer] Reachability error on processor. Falling back to local files.")
                        log("  Running in offline mode.")
                        os.environ["HF_HUB_OFFLINE"] = "1"
                        os.environ["TRANSFORMERS_OFFLINE"] = "1"
                        _snap_fb2 = _hf_snapshot_dir(CLIP_MODEL_ID)
                        self._processor = CLIPProcessor.from_pretrained(
                            str(_snap_fb2) if _snap_fb2 else CLIP_MODEL_ID,
                            local_files_only=True,
                        )
                    else:
                        raise
                self._ready = True
                self._log = log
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
        """Score a PIL Image and return per-category aesthetic scores.

        Head post-processing (v4.1.12):
          * Most heads are raw nn.Linear regressions advertised as [0, 5];
            we clamp those to [0, 5].
          * lighting (idx 3): kept RAW — clamping zeros it out (different
            scale). Unchanged, as before.
          * overall  (idx 0): the head emits NEGATIVE values on real RAW
            photos, so the old clamp(0,5) floored it to 0.00 every time.
            We take abs() of the raw output so its magnitude survives.
            (Diagnostic-first: the raw vector is dumped once per session so
            you can sanity-check the heads rather than trusting the clamp.)
        """
        import torch
        inp = self._processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self._model(inp["pixel_values"]).squeeze().cpu()

        raw = [float(out[i]) for i in range(len(SCORE_CATEGORIES))]

        # One-shot raw-head dump so the actual head behaviour is visible.
        if not self._raw_logged and self._log is not None:
            self._raw_logged = True
            dump = "  ".join(f"{c}={raw[i]:+.3f}"
                             for i, c in enumerate(SCORE_CATEGORIES))
            self._log(f"  [scorer:raw] first-image head outputs (pre-transform): "
                      f"{dump}")

        clamped = out.clamp(0.0, 5.0)
        result = {c: round(float(clamped[i]), 4)
                  for i, c in enumerate(SCORE_CATEGORIES)}
        # overall: abs() of raw so negative-emitting head isn't floored to 0.
        result["overall"] = round(abs(raw[0]), 4)
        # lighting: raw, unclamped (different scale).
        result["lighting"] = round(raw[3], 4)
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

    def __init__(self, device: str, attn_implementation: str = "eager",
                 force_fp32: bool = False) -> None:
        self.device     = device
        self._attn      = attn_implementation  # "eager", "sdpa", or "flash_attention_2"
        self._force_fp32 = force_fp32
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

            online     = _hf_online(log) if not force_offline else False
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

            # Pascal / no-tensor-core guard: FP16 runs at 1/64 native rate on
            # compute-capability < 7.0 (GTX 10xx and older NVIDIA).  Force FP32
            # unless the user has explicitly set force_fp32=False on a newer GPU.
            _use_fp32 = self._force_fp32
            if self.device == "cuda" and not _use_fp32:
                try:
                    major, _ = torch.cuda.get_device_capability()
                    if major < 7:
                        _use_fp32 = True
                        log("  [captioner] Pascal/pre-Volta GPU (CC < 7.0) detected "
                            "— forcing dtype=fp32 (Pascal/no-TC)")
                except Exception:
                    pass
            if _use_fp32 and self.device == "cuda":
                dtype = torch.float32

            # ROCm RX 500 series (GCN 4/5) has very slow FP16 — force FP32
            # Check if this is an older AMD GPU by inspecting device name
            _device_is_old_amd = False
            if hasattr(torch, "hip") and torch.hip.is_available():
                _dev_name = torch.cuda.get_device_properties(0).name.upper()
                _old_archs = ("RX 5", "RX 4", "RX VEGA", "RADEON R9", "RADEON R7",
                              "FIJI", "TONGA", "ELLESMERE", "POLARIS", "HAWAII",
                              "TOPAZ", "BONAIRE", "KAVERI", "KABINI", "MULLINS")
                _device_is_old_amd = any(a in _dev_name for a in _old_archs)
            if _device_is_old_amd:
                dtype = torch.float32

            orig_hf = os.environ.get("HF_HUB_OFFLINE")
            orig_tr = os.environ.get("TRANSFORMERS_OFFLINE")
            if local_only or force_offline:
                os.environ["HF_HUB_OFFLINE"]      = "1"
                os.environ["TRANSFORMERS_OFFLINE"] = "1"
            try:
                # Step 3: load with eager attention
                # When offline, resolve the local snapshot dir and pass it
                # directly so from_pretrained never touches the HF hub at all.
                _snap = _hf_snapshot_dir(FLORENCE_MODEL_ID) if (local_only or force_offline) else None
                _florence_src = str(_snap) if _snap else FLORENCE_MODEL_ID
                if _snap:
                    log(f"  [captioner] Loading from local snapshot: {_snap.name}")
                try:
                    self._model = AutoModelForCausalLM.from_pretrained(
                        _florence_src,
                        torch_dtype=dtype,
                        trust_remote_code=True,
                        local_files_only=local_only,
                        attn_implementation=self._attn,
                    ).eval()
                except Exception as exc:
                    if not local_only and _is_offline_or_conn_error(exc):
                        log("  [captioner] Reachability error. Falling back to local files.")
                        log("  Running in offline mode.")
                        os.environ["HF_HUB_OFFLINE"] = "1"
                        os.environ["TRANSFORMERS_OFFLINE"] = "1"
                        _snap2 = _hf_snapshot_dir(FLORENCE_MODEL_ID)
                        _florence_src2 = str(_snap2) if _snap2 else FLORENCE_MODEL_ID
                        self._model = AutoModelForCausalLM.from_pretrained(
                            _florence_src2,
                            torch_dtype=dtype,
                            trust_remote_code=True,
                            local_files_only=True,
                            attn_implementation=self._attn,
                        ).eval()
                    else:
                        raise

                # Step 4a: forced_bos/eos_token_id on sub-configs
                _patch_generation_compat(self._model)

                # Step 4b: language_model.generate() from MRO if absent
                _patch_florence_lang_generate(self._model)

                try:
                    self._processor = AutoProcessor.from_pretrained(
                        _florence_src,
                        trust_remote_code=True,
                        local_files_only=local_only,
                    )
                except Exception as exc:
                    if not local_only and _is_offline_or_conn_error(exc):
                        log("  [captioner] Reachability error on processor. Falling back to local files.")
                        log("  Running in offline mode.")
                        os.environ["HF_HUB_OFFLINE"] = "1"
                        os.environ["TRANSFORMERS_OFFLINE"] = "1"
                        _snap3 = _hf_snapshot_dir(FLORENCE_MODEL_ID)
                        _florence_src3 = str(_snap3) if _snap3 else FLORENCE_MODEL_ID
                        self._processor = AutoProcessor.from_pretrained(
                            _florence_src3,
                            trust_remote_code=True,
                            local_files_only=True,
                        )
                    else:
                        raise

                # Move model to target device once (not per-image)
                self._model.to(self.device)
                self._dtype = dtype
                self._ready = True
                log(f"  [captioner] Ready "
                    f"(device={self.device}, dtype={dtype}, attn={self._attn})")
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

        # Model stays on device for the entire phase (moved once in load()).
        # Per-call .to() / .cpu() ping-pong was wasting ~2-3s per image on
        # GPU systems just shuffling weights across PCIe.
        try:
            inp = self._processor(
                text=CAPTION_MODE,
                images=image,
                return_tensors="pt",
            ).to(self.device, self._dtype)

            # Guard: certain HF tokenizer versions can return input_ids=None
            # on CPU with eager attention when the cache is stale or the
            # tokenizer is incompatible with the model checkpoint.
            if inp.get("input_ids") is None:
                raise ValueError(
                    "Processor returned None for input_ids — "
                    "tokenizer may be corrupted or incompatible"
                )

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
        except Exception as exc:
            # Safety net: one bad image must not abort the entire phase.
            # The batch handler catches RuntimeError, logs it, and continues.
            raise RuntimeError(
                f"Caption generation failed: {exc}"
            ) from exc

    def _generate(self, inp: Any) -> Any:
        """Three-tier generate fallback: beam → greedy → manual forward with alterable parameters."""
        import torch
        input_ids    = inp["input_ids"]
        pixel_values = inp["pixel_values"]

        is_cpu = self.device == "cpu"

        # Read dynamic generation parameters
        do_sample = AI_GEN_PARAMS.get("do_sample", False)
        temp = AI_GEN_PARAMS.get("temperature", 0.0)
        tk = AI_GEN_PARAMS.get("top_k", None)
        tp = AI_GEN_PARAMS.get("top_p", None)

        # A non-zero temperature is meaningless under beam/greedy search, so a
        # temperature > 0 implicitly enables sampling. This makes the GUI's
        # "Creativity" slider authoritative — the user no longer has to also
        # toggle a separate do_sample flag for the temperature to take effect.
        if temp is not None and temp > 0.0:
            do_sample = True

        gen_kwargs = {
            "input_ids": input_ids,
            "pixel_values": pixel_values,
            "max_new_tokens": CAPTION_MAX_NEW_TOKENS,
        }

        if do_sample:
            gen_kwargs["do_sample"] = True
            if temp is not None and temp > 0.0:
                gen_kwargs["temperature"] = temp
            if tk is not None:
                gen_kwargs["top_k"] = tk
            if tp is not None:
                gen_kwargs["top_p"] = tp
            # Standard single-beam generation when sampling
            gen_kwargs["num_beams"] = 1
        else:
            gen_kwargs["do_sample"] = False
            if is_cpu:
                gen_kwargs["num_beams"] = 1
            else:
                gen_kwargs["num_beams"] = CAPTION_NUM_BEAMS

        # early_stopping only applies to beam search (num_beams > 1). Setting it
        # with num_beams=1 triggers a HuggingFace UserWarning every call; pin it
        # explicitly so the flag always matches the search mode.
        gen_kwargs["early_stopping"] = gen_kwargs["num_beams"] > 1

        # Strategy 1: generate with customized parameters (sampling, temperature, etc.)
        try:
            return self._model.generate(**gen_kwargs)
        except Exception as exc:
            # Fallback to standard greedy
            try:
                fallback_kwargs = {
                    "input_ids": input_ids,
                    "pixel_values": pixel_values,
                    "max_new_tokens": CAPTION_MAX_NEW_TOKENS,
                    "do_sample": False,
                    "num_beams": 1,
                    "early_stopping": False,
                }
                return self._model.generate(**fallback_kwargs)
            except Exception:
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
            online     = _hf_online(log) if not force_offline else False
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
                    self._hed = HEDdetector.from_pretrained(HED_MODEL_ID)
                except Exception as exc:
                    exc_str = str(exc)
                    if "Missing key" in exc_str or "Unexpected key" in exc_str:
                        # Weight format mismatch: network-bsds500.pth uses old moduleVgg*
                        # keys but ControlNetHED_Apache2 expects block* keys.
                        log("  [edge] Weight format mismatch — trying direct local load")
                        self._hed = self._load_hed_local(log)
                        if self._hed is None:
                            raise
                    elif "cannot find the requested files" in exc_str.lower() or "local cache" in exc_str.lower() or not local_only and _is_offline_or_conn_error(exc):
                        # HF hub can't resolve the model (legacy cache layout, offline, etc.)
                        log("  [edge] HF hub resolution failed — trying local load")
                        self._hed = self._load_hed_local(log)
                        if self._hed is None:
                            raise
                    else:
                        raise
                if self._hed is not None:
                    self._ready = True
                    log("  [edge] Ready")
                    return True
                else:
                    return False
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

    def _load_hed_local(self, log: Callable[[str], None]):
        """Load HED detector from local remapped weights.

        The cached network-bsds500.pth has old-format keys (moduleVgg*, moduleScore*)
        incompatible with ControlNetHED_Apache2's expected block* keys.
        A pre-remapped ControlNetHED.pth is kept in downloads/.
        """
        from controlnet_aux import HEDdetector

        hed_dir = SCRIPT_DIR / "downloads" / "lllyasviel__Annotators"
        hed_file = hed_dir / "ControlNetHED.pth"

        if hed_file.exists() and hed_file.stat().st_size > 10000:
            try:
                return HEDdetector.from_pretrained(str(hed_dir))
            except Exception as exc:
                log(f"  [edge] Remapped load failed: {exc}")
                return None

        # Fallback: try to create remapped weights from network-bsds500.pth
        old_file = hed_dir / "network-bsds500.pth"
        if not old_file.exists() or old_file.stat().st_size < 10000:
            log(f"  [edge] No valid local weights found")
            return None

        log("  [edge] Remapping BSDS500 weights to ControlNetHED format...")
        import torch
        try:
            sd = torch.load(str(old_file), map_location="cpu", weights_only=False)
            remap = {}
            for suffix in ['weight', 'bias']:
                remap[f'moduleVggOne.0.{suffix}'] = f'block1.convs.0.{suffix}'
                remap[f'moduleVggOne.2.{suffix}'] = f'block1.convs.1.{suffix}'
                remap[f'moduleVggTwo.1.{suffix}'] = f'block2.convs.0.{suffix}'
                remap[f'moduleVggTwo.3.{suffix}'] = f'block2.convs.1.{suffix}'
                remap[f'moduleVggThr.1.{suffix}'] = f'block3.convs.0.{suffix}'
                remap[f'moduleVggThr.3.{suffix}'] = f'block3.convs.1.{suffix}'
                remap[f'moduleVggThr.5.{suffix}'] = f'block3.convs.2.{suffix}'
                remap[f'moduleVggFou.1.{suffix}'] = f'block4.convs.0.{suffix}'
                remap[f'moduleVggFou.3.{suffix}'] = f'block4.convs.1.{suffix}'
                remap[f'moduleVggFou.5.{suffix}'] = f'block4.convs.2.{suffix}'
                remap[f'moduleVggFiv.1.{suffix}'] = f'block5.convs.0.{suffix}'
                remap[f'moduleVggFiv.3.{suffix}'] = f'block5.convs.1.{suffix}'
                remap[f'moduleVggFiv.5.{suffix}'] = f'block5.convs.2.{suffix}'
                remap[f'moduleScoreOne.{suffix}'] = f'block1.projection.{suffix}'
                remap[f'moduleScoreTwo.{suffix}'] = f'block2.projection.{suffix}'
                remap[f'moduleScoreThr.{suffix}'] = f'block3.projection.{suffix}'
                remap[f'moduleScoreFou.{suffix}'] = f'block4.projection.{suffix}'
                remap[f'moduleScoreFiv.{suffix}'] = f'block5.projection.{suffix}'
            new_sd = {}
            for k, v in sd.items():
                if k in remap:
                    new_sd[remap[k]] = v
            new_sd['norm'] = torch.tensor([[[[0.485*255]], [[0.456*255]], [[0.406*255]]]])
            torch.save(new_sd, str(hed_file))
            log(f"  [edge] Saved remapped weights: {hed_file}")
            return HEDdetector.from_pretrained(str(hed_dir))
        except Exception as exc:
            log(f"  [edge] Remap error: {exc}")
            return None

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
    attn_implementation: str  = "eager"   # "eager", "sdpa", or "flash_attention_2"
    force_fp32:         bool  = False     # force FP32 regardless of GPU (GUI toggle)
    model_path:         Path  = MODEL_PT_PATH
    db_path:            Path  = DEFAULT_DB_PATH
    caption_first:      bool  = False   # SDhopper mode: Florence-2 before scorer
    hesitancy_cleaner:  Optional[HesitancyCleaner] = None
    # Optional zero-arg callable returning "^" or "v" — lets the GUI's
    # clickable scorer ball switch interleaved score logging live.
    score_log_mode_getter: Optional[Callable[[], str]] = None
    # Optional zero-arg callable returning "^" or "" — caption-log toggle
    # on the captioning ball ("^" shows cleaned-caption heads, "" silent).
    caption_log_mode_getter: Optional[Callable[[], str]] = None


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

    def get_done_ids_for_phase(self, session_id: int, phase: str) -> set:
        """Return set of preview_ids already processed for `phase`.

        Used by the concurrent pipeline to skip already-done items on
        resume — prevents re-scoring / re-captioning / re-edge-mapping
        work that was completed in a prior run.
        """
        col_map = {
            "scoring":    "scored",
            "captioning": "captioned",
            "edge_maps":  "edge_mapped",
        }
        col = col_map.get(phase)
        if not col:
            return set()
        rows = self.conn.execute(
            f"""SELECT p.preview_id FROM previews p
                JOIN files f ON p.file_id = f.file_id
                WHERE f.session_id = ? AND p.{col} = 1""",
            (session_id,),
        ).fetchall()
        return {int(r[0]) for r in rows}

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
        self.captioner = FlorenceCaptioner(config.device,
                                         config.attn_implementation,
                                         getattr(config, "force_fp32", False))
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
        # Pass our log so the firewall-prompt context shows in the GUI/CLI
        # instead of pythonw silently calling out and tripping SimpleWall.
        self._log(f"  Network : {'online' if _hf_online(self._log) else 'OFFLINE'}")
        if _BL_DAVIT_SHIM_APPLIED:
            self._log(
                "  Compat  : transformers 4.52+ DaViT shim active "
                "(workaround for HF issue #38358)")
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

        missing_pkgs = [p for p, ok in deps.items() if not ok and not p.startswith("_")]
        # torch is required for ALL AI phases — fail fast if absent
        if not deps.get("torch", False):
            self._log("")
            self._log("  ✗ FATAL: torch is not installed in this Python.")
            self._log(f"    Python: {sys.executable}")
            # Check if a venv with deps was found
            if deps.get("_venv_python"):
                _venv_path = deps.get("_venv_path", "venv")
                _venv_exe = deps.get("_venv_python_exe", "")
                self._log("")
                self._log(f"  → A venv with dependencies was detected at: {_venv_path}")
                self._log("  → You are not running inside it. Restart from the venv:")
                if os.name == "nt":
                    # Windows: show CMD activation + double-clickable .bat
                    self._log(f"      {_venv_path}\\Scripts\\activate.bat")
                    self._log(f"      python batchline_gui.py")
                    self._log("")
                    self._log("    Or just double-click Batchline.bat in this folder")
                    self._log("    (the installer created it to launch from the venv).")
                else:
                    self._log(f"      source {_venv_path}/bin/activate")
                    self._log(f"      python3 batchline_gui.py")
            else:
                self._log("    Install:  pip install torch torchvision")
                if not deps.get("controlnet_aux", False):
                    self._log("              pip install controlnet-aux")
            self._log("")
            self._log("  AI session NOT marked as completed")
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

        # Caption cleaner: prefer the new HesitancyParser (lazy, silent
        # when hesitancy.txt is missing). Fall back to the legacy
        # `hesitancy_cleaner` field on AIConfig only if someone is still
        # passing it in (it's a no-op shim in v4.1.4+).
        clean_fn = lambda s: s  # noqa: E731 — pass-through default
        if _HAVE_HESITANCY and HesitancyParser is not None:
            try:
                _parser = HesitancyParser(workspace_dir=str(SCRIPT_DIR))
                clean_fn = _parser.clean_caption
            except Exception as exc:
                # Don't let a parser hiccup take down captioning
                self._log(f"  [hesitancy] parser disabled ({exc})")
        elif self.config.hesitancy_cleaner is not None:
            _legacy = self.config.hesitancy_cleaner
            clean_fn = _legacy.clean

        buf: List[CaptionPayload] = []
        bs = self.config.caption_batch_size
        try:
            for i, row in enumerate(pending):
                self._check()
                try:
                    img = Image.open(row.abs_path).convert("RGB")
                    cap = self.captioner.caption(img)
                    # Apply hesitancy cleaning before DB write
                    cap = clean_fn(cap)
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

    # If torch is missing, try to find a venv that has it. Check both
    # Windows (`venv\Scripts\python.exe`) and POSIX (`venv/bin/python3`)
    # layouts so the message is correct on whichever platform the user
    # is on.
    if not deps.get("torch", False):
        from pathlib import Path as _P
        _script_dir = _P(__file__).resolve().parent
        _venv_dir = _script_dir / "venv"
        _candidates = (
            _venv_dir / "Scripts" / "python.exe",   # Windows
            _venv_dir / "Scripts" / "pythonw.exe",  # Windows GUI
            _venv_dir / "bin" / "python3",          # POSIX
            _venv_dir / "bin" / "python",           # POSIX fallback
        )
        _venv_py = next((p for p in _candidates if p.exists()), None)
        if _venv_py is not None:
            deps["_venv_python"] = True       # sentinel
            deps["_venv_path"] = str(_venv_dir)
            deps["_venv_python_exe"] = str(_venv_py)
        else:
            deps["_venv_python"] = False

    return deps


# ════════════════════════════════════════════════════════════════════════════
# DEVICE DETECTION
# ════════════════════════════════════════════════════════════════════════════

def _pick_device(requested: str) -> str:
    """Resolve a device string ('auto', 'cuda', 'hip', 'mps', 'cpu') to a usable device.

    Supports:
      - 'auto': cuda (NVIDIA) → hip (AMD ROCm) → mps (Apple) → cpu
      - 'cuda': NVIDIA CUDA
      - 'hip':  AMD ROCm
      - 'mps':  Apple Metal
      - 'cpu':  CPU fallback
    """
    if requested not in ("auto", "cuda", "hip", "mps", "cpu"):
        return "cpu"
    try:
        import torch
        if requested == "auto":
            if torch.cuda.is_available():
                return "cuda"
            # ROCm exposes torch.cuda but also has torch.hip
            if hasattr(torch, "hip") and torch.hip.is_available():
                return "cuda"   # ROCm uses "cuda" device string in PyTorch
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
            return "cpu"
        if requested == "cuda" and not torch.cuda.is_available():
            return "cpu"
        if requested == "hip":
            if hasattr(torch, "hip") and torch.hip.is_available():
                return "cuda"   # ROCm HIP uses "cuda" device namespace
            return "cpu"
        if requested == "mps":
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
            return "cpu"
        return requested
    except ImportError:
        return "cpu"
