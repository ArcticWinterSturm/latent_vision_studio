#!/usr/bin/env python3
"""
installer.py — Batchline Windows-11-first installer

Renamed from batchline_installer.py; "batchline_" prefix dropped (the
project is Batchline). This installer is Windows-only — the previous
apt/pacman/dnf/.desktop code was deleted to keep one path well-tested.

What it does (v4.1.6 — end-user-first refresh)
==============================================
1. Detects environment (Windows, Python, admin, disk space, GPU)
2. Interactively asks which device to install for (CUDA / CPU)
3. LOOKS for a local transfer archive next to the installer:
       batchline-transfer-*.7z   (or batchline-transfer-*.7z.001)
   The `*` is the timestamp portion of the
   `<kind>-<ver>-<YYYYMMDD-HHMMSS>.<ext>` convention every artefact
   uses, so any prior install's archive is recognised by glob.
   The DECISION TREE for system tools is gated on this:

       archive present?  ──yes──>  ensure 7-Zip (extract + verify)
                                   SKIP aria2c entirely
                                   SKIP model downloads
                                   route models into HF cache via
                                   `_populate_hf_cache_from_dir`
                                   (the path that already works)
                       ──no ──>  ensure 7-Zip (still nice to have)
                                 ensure aria2c via winget;
                                   deep fallback: choco install aria2
                                   (admin bootstraps choco if needed)
                                 download ~5 GB from HuggingFace

4. Creates an isolated Python environment under .\\venv\\ and installs
   the required Python packages there. The end user never has to know
   the word "venv": double-click installer.bat, then double-click
   Batchline.bat when it finishes.
5. Populates the HF Hub cache layout so transformers can find everything
6. Patches Florence-2's flash_attn imports for offline operation
7. Remaps HED weights to the controlnet_aux-compatible key layout
8. Writes Batchline.bat / Batchline-CLI.bat / Batchline.ps1 launchers
9. Creates a Start-Menu .lnk shortcut pointing at the GUI
10. Writes receipt.md + install_manifest.json AND timestamped copies
    (receipt-<ver>-<YYYYMMDD-HHMMSS>.md, install_manifest-<ver>-<ts>.json)
    so re-runs never silently clobber an earlier good snapshot.
    Transfer archive uses the same convention:
    batchline-transfer-<ver>-<YYYYMMDD-HHMMSS>.7z[.NNN]

Usage
-----
    py installer.py             # full interactive install
    py installer.py --audit     # report what's installed / missing
    py installer.py --packages  # only pip packages
    py installer.py --models    # only HF models + extras
    py installer.py --no-shortcut

The included installer.bat wrapper double-clicks straight into this.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ── paths ───────────────────────────────────────────────────────────────────

SCRIPT_DIR = Path(__file__).resolve().parent
DOWNLOAD_DIR = SCRIPT_DIR / "downloads"
VENV_DIR = SCRIPT_DIR / "venv"
VENV_PY = VENV_DIR / "Scripts" / "python.exe"
VENV_PYW = VENV_DIR / "Scripts" / "pythonw.exe"
VENV_PIP = VENV_DIR / "Scripts" / "pip.exe"
LOCAL_LIB = SCRIPT_DIR / "deps"
HF_CACHE = SCRIPT_DIR / ".hf-cache"
RECEIPT_PATH = SCRIPT_DIR / "receipt.md"
MANIFEST_PATH = SCRIPT_DIR / "install_manifest.json"
# Persists the user's CUDA/CPU choice so resuming an install (e.g. after a
# network drop) doesn't re-prompt. Stored next to the venv because the
# choice is implicitly tied to which torch wheels were installed there.
DEVICE_CHOICE_PATH = VENV_DIR / "batchline_install.json"

DOWNLOAD_DIR.mkdir(exist_ok=True)
LOCAL_LIB.mkdir(exist_ok=True)
HF_CACHE.mkdir(exist_ok=True)

os.environ["HF_HOME"] = str(HF_CACHE)
os.environ["HF_HUB_CACHE"] = str(HF_CACHE / "hub")
os.environ["TRANSFORMERS_CACHE"] = str(HF_CACHE / "transformers")

INSTALLER_VERSION = "4.1.6-win"

# ── manifest ────────────────────────────────────────────────────────────────

MANIFEST: Dict[str, Any] = {
    "version": INSTALLER_VERSION,
    "python_packages": {
        "torch": {
            "pip": "torch",
            "import": "torch",
            "index": "https://download.pytorch.org/whl/cpu",
            "desc": "PyTorch CPU (~200 MB)",
            "required": True,
        },
        "torchvision": {
            "pip": "torchvision",
            "import": "torchvision",
            "index": "https://download.pytorch.org/whl/cpu",
            "desc": "TorchVision CPU (~15 MB)",
            "required": True,
        },
        "transformers": {
            # Tightened in v4.1.6: 4.52.x broke Florence-2's DaViT vision
            # backbone (HF issue #38358 — `_initialize_weights` vs
            # `_init_weights` name mismatch). The runtime has a shim for
            # this, but the belt-and-braces install-side fix is to refuse
            # 4.52 outright. 4.51.x is the last known-good line for
            # Florence-2 PromptGen.
            "pip": "transformers>=4.51.0,<4.52.0",
            "import": "transformers",
            "desc": "HuggingFace Transformers (pinned <4.52: 4.52 broke Florence-2 DaViT)",
            "required": True,
        },
        "accelerate": {
            "pip": "accelerate",
            "import": "accelerate",
            "desc": "Device dispatch",
            "required": True,
        },
        "safetensors": {
            "pip": "safetensors",
            "import": "safetensors",
            "desc": "Fast weight loading",
            "required": True,
        },
        "huggingface_hub": {
            "pip": "huggingface_hub",
            "import": "huggingface_hub",
            "desc": "HF Hub client",
            "required": True,
        },
        "einops": {
            "pip": "einops",
            "import": "einops",
            "desc": "Tensor ops for Florence-2",
            "required": True,
        },
        "timm": {
            "pip": "timm",
            "import": "timm",
            "desc": "Vision backbones for Florence-2",
            "required": True,
        },
        "controlnet_aux": {
            "pip": "controlnet_aux",
            "import": "controlnet_aux",
            "desc": "HED edge detector",
            "required": True,
        },
        "pillow": {
            "pip": "Pillow",
            "import": "PIL",
            "desc": "Image processing",
            "required": True,
        },
        # Flash-attention is effectively unavailable on Windows for most
        # consumers (no pre-built wheels, requires CUDA toolkit + cl.exe).
        # We still try if the user has the toolchain; failure is non-fatal.
        "flash-attn": {
            "pip": "flash-attn>=2.3.0",
            "import": "flash_attn",
            "desc": "Flash Attention (experimental on Windows — usually skipped)",
            "required": False,
        },
    },
    "hf_models": {
        "florence-2": {
            "model_id": "MiaoshouAI/Florence-2-large-PromptGen-v2.0",
            "files": [
                "model.safetensors", "config.json", "configuration_florence2.py",
                "modeling_florence2.py", "processing_florence2.py",
                "tokenizer.json", "tokenizer_config.json", "vocab.json",
                "merges.txt", "special_tokens_map.json",
                "preprocessor_config.json", "generation_config.json",
                "added_tokens.json",
            ],
            "total_mb": 3200,
            "desc": "Florence-2 captioning (~3.1 GB)",
            "required": True,
        },
        "clip-vit-b32": {
            "model_id": "openai/clip-vit-base-patch32",
            # NOTE: This repo does NOT publish a model.safetensors. The
            # HF API's `siblings` list for openai/clip-vit-base-patch32
            # contains pytorch_model.bin only (plus flax/tf variants we
            # don't want). Asking HF for model.safetensors returns 404.
            # transformers loads CLIPVisionModel from pytorch_model.bin
            # without ceremony, so this is the correct file.
            "files": [
                "pytorch_model.bin", "config.json", "preprocessor_config.json",
                "tokenizer.json", "tokenizer_config.json", "vocab.json",
                "merges.txt", "special_tokens_map.json",
            ],
            "total_mb": 600,
            "desc": "CLIP ViT-B/32 scoring (~577 MB)",
            "required": True,
        },
        "hed-edge": {
            "model_id": "lllyasviel/Annotators",
            "files": ["network-bsds500.pth"],
            "total_mb": 56,
            "desc": "HED edge detection (~56 MB)",
            "required": True,
        },
    },
    "extra_files": {
        "model.pt": {
            "url": "https://huggingface.co/rsinema/aesthetic-scorer/resolve/main/model.pt",
            "path": str(SCRIPT_DIR / "model.pt"),
            "size_mb": 333,
            "sha256": None,
            "desc": "Aesthetic scoring weights (rsinema/aesthetic-scorer)",
            "required": True,
        },
    },
    # Windows winget package IDs
    "winget_tools": {
        "aria2c": "aria2.aria2",
        "7z":     "7zip.7zip",
    },
}

# ── helpers ─────────────────────────────────────────────────────────────────

def human(n: float) -> str:
    for u in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024:
            return f"{n:.1f} {u}"
        n /= 1024
    return f"{n:.1f} PB"

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def which(cmd: str) -> Optional[str]:
    return shutil.which(cmd)

def run(cmd: List[str], check: bool = True, capture: bool = False,
        timeout: int = 7200, env: Optional[dict] = None,
        **kwargs) -> subprocess.CompletedProcess:
    """Thin wrapper around subprocess.run.

    ``capture`` is our own shorthand: when True we set both
    ``capture_output=True`` and ``text=True`` so callers can read
    ``.stdout`` / ``.stderr`` as strings.

    Callers may also pass ``capture_output=`` and/or ``text=`` directly
    via kwargs; those take precedence and are NOT overwritten (the
    earlier version forwarded ``capture_output=capture`` unconditionally
    and crashed with TypeError when a caller also passed
    ``capture_output=True``).
    """
    merged = os.environ.copy()
    if env:
        merged.update(env)

    # Force any subprocess we spawn to emit UTF-8 on stdout/stderr, so when
    # we capture-and-decode their output we don't trip over cp1252 mojibake
    # on a default Windows console. (This is also why an em-dash in a
    # generated helper script previously broke with SyntaxError -- mixing
    # cp1252 file writes with UTF-8 source loading.)
    merged.setdefault("PYTHONIOENCODING", "utf-8")
    merged.setdefault("PYTHONUTF8", "1")

    # Don't clobber explicit caller args.
    kwargs.setdefault("capture_output", capture)
    kwargs.setdefault("text", capture)
    if kwargs.get("text") or kwargs.get("encoding") or kwargs.get("errors"):
        # When the caller wants text decoding, force UTF-8 with replacement
        # so a single odd byte doesn't crash the whole installer.
        kwargs.setdefault("encoding", "utf-8")
        kwargs.setdefault("errors", "replace")

    return subprocess.run(
        cmd, check=check, timeout=timeout, env=merged, **kwargs,
    )

def is_admin() -> bool:
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def can_create_symlinks() -> bool:
    """Probe whether this process can create real symlinks on Windows.

    On Windows, ``os.symlink`` needs either Administrator privileges OR the
    user account must have ``SeCreateSymbolicLinkPrivilege`` (granted by
    enabling Developer Mode in Settings → Update & Security → For developers,
    or via secpol.msc).

    Without it, ``huggingface_hub.snapshot_download`` falls back to copying
    a real file into the snapshot dir but ALSO leaves an empty/orphan blob,
    which makes resumed installs redownload (the symptom you saw: WinError
    1314 partway through a 3 GB Florence weights download).

    Returns True iff a probe symlink in ``HF_CACHE`` succeeds.
    """
    if os.name != "nt":
        return True
    HF_CACHE.mkdir(parents=True, exist_ok=True)
    probe_target = HF_CACHE / ".symlink_probe_target"
    probe_link = HF_CACHE / ".symlink_probe_link"
    try:
        probe_target.write_text("probe", encoding="utf-8")
        try:
            probe_link.unlink()
        except FileNotFoundError:
            pass
        try:
            os.symlink(probe_target, probe_link)
        except (OSError, NotImplementedError):
            return False
        return probe_link.exists()
    except Exception:
        return False
    finally:
        for p in (probe_link, probe_target):
            try:
                p.unlink()
            except Exception:
                pass


def _winget_install_path(package_id: str) -> Optional[str]:
    """Ask winget where it put a package (so we can find aria2c.exe even
    when the freshly-installed binary isn't on PATH yet — winget installs
    to %LOCALAPPDATA%\\Microsoft\\WinGet\\Packages\\<id>\\ and PATH won't
    pick it up until the shell restarts).

    Returns the directory containing the package files, or None.
    """
    if os.name != "nt" or not which("winget"):
        return None
    try:
        # `winget list` outputs columns; we just look for the install path
        # via `winget show` is brittle. Easiest reliable trick: glob the
        # standard install root.
        local = os.environ.get("LOCALAPPDATA", "")
        if not local:
            return None
        # Two well-known roots used by winget on Windows 11
        roots = [
            Path(local) / "Microsoft" / "WinGet" / "Packages",
            Path(os.environ.get("PROGRAMFILES", "C:\\Program Files"))
            / "WinGet" / "Packages",
        ]
        # Package directory name pattern includes the id, e.g.
        # "aria2.aria2_Microsoft.Winget.Source_8wekyb3d8bbwe"
        pkg_token = package_id.split(".")[0].lower()
        for root in roots:
            if not root.is_dir():
                continue
            for sub in root.iterdir():
                if sub.is_dir() and pkg_token in sub.name.lower():
                    return str(sub)
    except Exception:
        pass
    return None


def find_aria2c() -> Optional[str]:
    """which('aria2c') with a Windows-specific winget fallback.

    Returns the full path to aria2c.exe if found anywhere (PATH or a
    winget install dir), else None.
    """
    p = which("aria2c")
    if p:
        return p
    if os.name == "nt":
        # winget might have installed it earlier this session; the new
        # binary isn't on PATH but we can probe the install dir.
        for pkg in ("aria2.aria2", "aria2"):
            d = _winget_install_path(pkg)
            if d:
                # Look for aria2c.exe a couple of levels deep
                for cand in Path(d).rglob("aria2c.exe"):
                    return str(cand)
    return None


def cleanup_orphan_partials(prefix_dirs: List[Path]) -> int:
    """Delete .part / .incomplete files that survived a previous failed run.

    Returns the count of files removed. We do this aggressively before a
    fresh download attempt so we never accidentally resume a download that
    started before a symlink-permission failure (which would mean the
    partial is going to the wrong place anyway).
    """
    removed = 0
    for root in prefix_dirs:
        if not root.exists():
            continue
        try:
            for p in list(root.rglob("*.part")) + list(root.rglob("*.incomplete")):
                try:
                    p.unlink()
                    removed += 1
                except Exception:
                    pass
        except Exception:
            pass
    return removed


# ── GPU detection ───────────────────────────────────────────────────────────

class GpuInfo:
    kind: str = "cpu"
    name: str = "CPU only"
    device_str: str = "cpu"
    torch_index: Optional[str] = "https://download.pytorch.org/whl/cpu"
    vram_mb: int = 0


def detect_cuda() -> Optional[GpuInfo]:
    """Detect NVIDIA GPU via nvidia-smi (the canonical Windows path)."""
    smi = which("nvidia-smi")
    if not smi:
        return None
    info = GpuInfo()
    info.kind = "cuda"
    try:
        r = run([smi, "--query-gpu=name,memory.total",
                 "--format=csv,noheader"],
                capture=True, check=False, timeout=15)
        if r.returncode != 0 or not r.stdout.strip():
            return None
        parts = r.stdout.strip().splitlines()[0].split(",")
        info.name = parts[0].strip()
        if len(parts) > 1:
            m = re.search(r"(\d+)", parts[1])
            if m:
                info.vram_mb = int(m.group(1))
        info.device_str = "cuda"
        # Default to CUDA 12.1 wheels — broadly compatible with RTX 20xx+
        info.torch_index = "https://download.pytorch.org/whl/cu121"
        return info
    except Exception:
        return None


def interactive_gpu_select(cuda_info: Optional[GpuInfo]) -> GpuInfo:
    print()
    print("  ╔══════════════════════════════════════════╗")
    print("  ║          DEVICE SELECTION                ║")
    print("  ╚══════════════════════════════════════════╝")
    print()
    options: List[GpuInfo] = []
    if cuda_info:
        print(f"    [1] CUDA  : {cuda_info.name} "
              f"({human(cuda_info.vram_mb * 1024 * 1024)} VRAM)")
        options.append(cuda_info)
    cpu_info = GpuInfo()
    print(f"    [{len(options)+1}] CPU   : CPU only (slow but always works)")
    options.append(cpu_info)
    print()
    default_idx = 1  # CUDA if present, else CPU
    while True:
        try:
            choice = input(f"    Select device [{default_idx}]: ").strip()
        except EOFError:
            choice = ""
        if not choice:
            choice = str(default_idx)
        try:
            idx = int(choice) - 1
            if 0 <= idx < len(options):
                selected = options[idx]
                print(f"    → {selected.name}")
                return selected
        except ValueError:
            pass
        print(f"    Please enter 1-{len(options)}")

# ── download engine ─────────────────────────────────────────────────────────

class DownloadRecord:
    url: str = ""
    dest: str = ""
    started: float = 0.0
    finished: float = 0.0
    size_bytes: int = 0
    sha256: str = ""
    success: bool = False
    error: str = ""

    @property
    def elapsed(self) -> float:
        return (self.finished - self.started) if (self.finished and self.started) else 0.0

    @property
    def speed_mbps(self) -> float:
        if self.elapsed > 0 and self.size_bytes > 0:
            return (self.size_bytes / self.elapsed) / (1024 * 1024)
        return 0.0


class DownloadManager:
    def __init__(self):
        self.records: List[DownloadRecord] = []
        self.aria2_available = bool(which("aria2c"))
        self.curl_available = bool(which("curl"))
        self.total_start: float = 0.0
        self.total_end: float = 0.0

    def install_tool_winget(self, exe: str, winget_id: str) -> bool:
        if which(exe):
            return True
        if not which("winget"):
            return False
        print(f"    Installing {exe} via winget ({winget_id})...")
        try:
            run(["winget", "install", "-e", "--id", winget_id,
                 "--accept-package-agreements", "--accept-source-agreements",
                 "--silent"],
                check=False, timeout=600)
        except Exception as exc:
            print(f"    winget install of {winget_id} failed: {exc}")
            return False
        # winget puts things in PATH after process restart; check via where
        return bool(which(exe))

    def download_file(self, url: str, dest: Path, expected_bytes: int = 0,
                      label: str = "") -> DownloadRecord:
        rec = DownloadRecord()
        rec.url = url
        rec.dest = str(dest)
        rec.started = time.time()
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.parent / f"{dest.name}.part"

        # Resume / cached check
        if dest.exists() and dest.stat().st_size > 0:
            if expected_bytes == 0 or dest.stat().st_size >= expected_bytes * 0.5:
                rec.size_bytes = dest.stat().st_size
                rec.finished = time.time()
                rec.success = True
                rec.sha256 = sha256_file(dest)
                self.records.append(rec)
                return rec

        part.unlink(missing_ok=True)

        methods: List[Tuple[str, Any]] = []
        if self.aria2_available:
            methods.append(("aria2c", self._dl_aria2))
        if self.curl_available:
            methods.append(("curl", self._dl_curl))
        methods.append(("urllib", self._dl_urllib))

        for method_name, method_fn in methods:
            if label:
                print(f"    [{method_name}] {label}", end="", flush=True)
            try:
                method_fn(url, str(part))
                if part.exists() and part.stat().st_size > 0:
                    part.replace(dest)
                    rec.size_bytes = dest.stat().st_size
                    rec.finished = time.time()
                    rec.success = True
                    rec.sha256 = sha256_file(dest)
                    self.records.append(rec)
                    if label:
                        print(f" ✓ {human(rec.size_bytes)} "
                              f"({rec.speed_mbps:.1f} MB/s)")
                    return rec
            except Exception as e:
                rec.error = str(e)[:200]
                part.unlink(missing_ok=True)
                if label:
                    print(f" ✗ {method_name}")
                continue

        rec.finished = time.time()
        rec.success = False
        self.records.append(rec)
        if label:
            print("    ✗ all methods FAILED")
        return rec

    def _dl_aria2(self, url: str, part: str):
        cmd = [
            "aria2c", "--console-log-level=warn",
            f"--dir={Path(part).parent}", f"--out={Path(part).name}",
            "--max-connection-per-server=16", "--split=16",
            "--min-split-size=1M", "--continue=true",
            "--auto-file-renaming=false",
            # falloc not supported on NTFS for all setups; use trunc which
            # is broadly compatible.
            "--file-allocation=trunc",
            "--summary-interval=1",
            url,
        ]
        run(cmd, timeout=7200,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _dl_curl(self, url: str, part: str):
        run(["curl", "-fsSL", "--retry", "5", "--retry-delay", "3",
             "--connect-timeout", "15", "-o", part, url], timeout=7200)

    def _dl_urllib(self, url: str, part: str):
        from urllib.request import urlopen
        with urlopen(url, timeout=300) as r:
            data = r.read()
        Path(part).write_bytes(data)

# ── HF cache helpers ────────────────────────────────────────────────────────

def hf_file_url(model_id: str, filename: str) -> str:
    return f"https://huggingface.co/{model_id}/resolve/main/{filename}"

# ── installer ───────────────────────────────────────────────────────────────

class Installer:
    def __init__(self):
        self.gpu: GpuInfo = GpuInfo()
        self.dl = DownloadManager()
        self.admin = False
        self.install_start = 0.0
        self.install_end = 0.0
        self.log_lines: List[str] = []
        self.errors: List[str] = []
        self.make_shortcut = True
        # CLI may set this to True to force re-prompting the device choice
        self.reconfigure = False
        # v4.1.6: set True by ``_adopt_local_transfer_archive`` when a
        # batchline-transfer-*.7z[*] sitting next to the installer is
        # successfully extracted into the HF cache. Downstream gates:
        #   * install_system_deps  → skip aria2c (nothing to download)
        #   * preflight            → skip aria2c prompt
        #   * run()                → skip download_models / download_extras
        self.from_archive = False

    def log(self, msg: str = ""):
        self.log_lines.append(msg)
        print(msg)

    # ── 0. env ───────────────────────────────────────────────────────
    def detect_environment(self):
        self.log("  ╔══════════════════════════════════════════╗")
        self.log(f"  ║   BATCHLINE INSTALLER v{INSTALLER_VERSION}      ║")
        self.log("  ╚══════════════════════════════════════════╝")
        self.log("")

        if os.name != "nt":
            self.log("  ✗ This installer is Windows-only. "
                     "For Linux, run the .py scripts directly with a "
                     "manual venv and pip install.")
            self.errors.append("non-windows host")

        self.log(f"  Platform: {platform.system()} {platform.release()} "
                 f"({platform.machine()})")
        self.log(f"  Python:   {sys.version.split()[0]}  [{sys.executable}]")
        self.log(f"  Dir:      {SCRIPT_DIR}")

        self.admin = is_admin()
        admin_note = "yes" if self.admin else "no (winget may need elevation)"
        self.log(f"  Admin:    {admin_note}")

        try:
            stat = shutil.disk_usage(str(SCRIPT_DIR))
            free_gb = stat.free / (1024 ** 3)
            self.log(f"  Disk:     {free_gb:.1f} GB free")
            if free_gb < 6:
                self.log("  ⚠ WARNING: ~6 GB free recommended for models")
        except Exception:
            pass
        self.log("")

    # ── 1. device ────────────────────────────────────────────────────
    def select_device(self):
        """Pick a device, or restore the saved choice if one exists.

        The choice is saved to ``venv/batchline_install.json`` after the
        very first install so that subsequent runs (resume after a network
        drop, ``--packages`` re-run, etc) don't re-prompt and — more
        importantly — don't accidentally swap CUDA wheels for CPU wheels.

        Pass ``--reconfigure`` on the CLI to force a fresh interactive pick.
        """
        # ── Restore a saved choice if present and not reconfiguring ──
        if not self.reconfigure:
            saved = self._load_device_choice()
            if saved is not None:
                self.gpu = saved
                src = DEVICE_CHOICE_PATH
                self.log(f"  Restored device choice from {src.name}: "
                         f"{self.gpu.name} (device={self.gpu.device_str})")
                self.log("  (Pass --reconfigure to pick again.)")
                self._apply_device_to_manifest()
                self.log("")
                return

        # ── Otherwise prompt as usual ────────────────────────────────
        cuda = detect_cuda()
        self.gpu = interactive_gpu_select(cuda)
        self.log(f"  Selected: {self.gpu.name} "
                 f"(device={self.gpu.device_str})")
        self._apply_device_to_manifest()
        # Persist so the next run skips the prompt. Best-effort — if the
        # venv dir doesn't exist yet (first run), the dump happens after
        # install_venv() runs; we still try here in case it does exist.
        self._save_device_choice()
        self.log("")

    def _apply_device_to_manifest(self):
        """Update the torch / torchvision wheel index for the chosen device."""
        if self.gpu.kind == "cuda" and self.gpu.torch_index:
            MANIFEST["python_packages"]["torch"]["index"] = self.gpu.torch_index
            MANIFEST["python_packages"]["torchvision"]["index"] = self.gpu.torch_index
        else:
            MANIFEST["python_packages"]["torch"]["index"] = \
                "https://download.pytorch.org/whl/cpu"
            MANIFEST["python_packages"]["torchvision"]["index"] = \
                "https://download.pytorch.org/whl/cpu"

    def _save_device_choice(self):
        """Best-effort persist the GPU choice next to the venv."""
        try:
            DEVICE_CHOICE_PATH.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "kind": self.gpu.kind,
                "name": self.gpu.name,
                "device_str": self.gpu.device_str,
                "torch_index": self.gpu.torch_index,
                "vram_mb": int(self.gpu.vram_mb or 0),
                "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "installer_version": INSTALLER_VERSION,
            }
            DEVICE_CHOICE_PATH.write_text(
                json.dumps(payload, indent=2), encoding="utf-8")
        except Exception as exc:
            self.log(f"  ~ Could not save device choice: {exc}")

    def _load_device_choice(self) -> Optional[GpuInfo]:
        """Return a GpuInfo from the saved JSON, or None if unreadable."""
        if not DEVICE_CHOICE_PATH.exists():
            return None
        try:
            data = json.loads(DEVICE_CHOICE_PATH.read_text(encoding="utf-8"))
        except Exception as exc:
            self.log(f"  ~ Saved device choice is unreadable ({exc}); "
                     "will prompt again.")
            return None
        try:
            g = GpuInfo()
            g.kind = str(data.get("kind", "cpu"))
            g.name = str(data.get("name", "CPU only"))
            g.device_str = str(data.get("device_str", "cpu"))
            g.torch_index = data.get("torch_index")
            g.vram_mb = int(data.get("vram_mb", 0) or 0)
            return g
        except Exception:
            return None

    # ── 2. system tools ──────────────────────────────────────────────
    def install_system_deps(self):
        self.log("  ── System tools ───────────────────────────")
        self.log("")

        # v4.1.6: if a local transfer archive already adopted us into a
        # fully-populated HF cache (set by ``_adopt_local_transfer_archive``
        # earlier in ``run()``), aria2c is by definition unnecessary --
        # there's nothing to download. Only ensure 7-Zip (we already needed
        # it to extract the archive, but verify it's still good in case
        # the user uninstalled it between runs).
        if getattr(self, "from_archive", False):
            self.log("  > Using local transfer archive -- skipping aria2c.")
            if self._ensure_7z():
                self.log("  ✓ 7-Zip verified.")
            else:
                self.log("  ~ 7-Zip is no longer available; transfer-archive "
                         "packaging will be skipped later.")
            self.log("")
            return

        winget_ok = bool(which("winget"))
        if not winget_ok:
            self.log("  ~ winget not found — system-tool install skipped. "
                     "aria2c and 7-Zip are optional (curl/urllib fallback).")

        for exe, wid in MANIFEST["winget_tools"].items():
            # Special-case aria2c: also probe winget install dir (the binary
            # may not be on PATH yet if winget installed it earlier in this
            # same session).
            existing = find_aria2c() if exe == "aria2c" else which(exe)
            if existing:
                self.log(f"  ✓ {exe} found ({existing})")
                if exe == "aria2c":
                    aria2_dir = str(Path(existing).parent)
                    if aria2_dir not in os.environ.get("PATH", ""):
                        os.environ["PATH"] = aria2_dir + os.pathsep + os.environ.get("PATH", "")
                continue
            if winget_ok:
                if self.dl.install_tool_winget(exe, wid):
                    self.log(f"  ✓ {exe} installed via winget")
                else:
                    self.log(f"  ~ {exe} not installed (winget call failed) — "
                             "falling back to curl/urllib for downloads")
            else:
                self.log(f"  ~ {exe} missing; using fallbacks")
        # Refresh PATH-derived flags — use the winget-aware probe for aria2c
        self.dl.aria2_available = bool(find_aria2c())
        self.dl.curl_available = bool(which("curl"))
        self.log("")

    # ── 3. venv + pip ────────────────────────────────────────────────
    def install_venv(self):
        self.log("  ── Python environment ─────────────────────")
        self.log("")
        if not VENV_PY.exists():
            self.log(f"  ⋯ Creating venv at {VENV_DIR}...")
            run([sys.executable, "-m", "venv", str(VENV_DIR)], timeout=180)
            self.log("  ✓ venv created")
        else:
            self.log("  ✓ venv exists")
        self.log("  ⋯ Upgrading pip / setuptools / wheel...")
        run([str(VENV_PY), "-m", "pip", "install", "--upgrade",
             "pip", "setuptools", "wheel"], timeout=300, check=False)
        # Now that the venv definitely exists, persist the device choice
        # so a mid-install crash leaves us in a resumable state.
        if not DEVICE_CHOICE_PATH.exists():
            self._save_device_choice()
        self.log("")

    def install_packages(self):
        self.log("  ── Software components ────────────────────")
        self.log("")
        for name, info in MANIFEST["python_packages"].items():
            imp = info.get("import", name)
            r = run(
                [str(VENV_PY), "-c",
                 f"import {imp}; print(getattr({imp},'__version__','?'))"],
                capture_output=True, text=True, timeout=30, check=False,
            )
            if r.returncode == 0:
                self.log(f"  ✓ {name} {r.stdout.strip()} — {info['desc']}")
                continue
            self.log(f"  ✗ {name} MISSING — {info['desc']}")
            if not info.get("required", False):
                self.log(f"    (optional — skipping)")
                continue

            pip_cmd = [str(VENV_PY), "-m", "pip", "install"]
            if info.get("index"):
                pip_cmd.extend(["--index-url", info["index"]])
                # When using a custom index, still allow PyPI as fallback for
                # transitive deps that aren't on the torch CDN.
                pip_cmd.extend(["--extra-index-url", "https://pypi.org/simple"])
            pip_cmd.append(info["pip"])

            self.log(f"  ⋯ Installing {name}...")
            try:
                proc = subprocess.Popen(
                    pip_cmd, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, bufsize=1,
                )
                last = ""
                assert proc.stdout is not None
                while True:
                    line = proc.stdout.readline()
                    if not line and proc.poll() is not None:
                        break
                    if line:
                        last = line.strip()
                        if any(t in last for t in ("%", "Downloading",
                                                   "Collecting", "Installing")):
                            print(f"\r      {last[:70]:<70}", end="", flush=True)
                print()
                rc = proc.wait(timeout=2400)
                if rc == 0:
                    self.log(f"  ↑ {name} installed")
                else:
                    self.log(f"  ✗ {name} FAILED (exit {rc})  {last[:140]}")
                    if info.get("required", True):
                        self.errors.append(f"pip {name}: exit {rc}")
            except Exception as e:
                self.log(f"  ✗ {name} FAILED: {e}")
                if info.get("required", True):
                    self.errors.append(f"pip {name}: {e}")
        self.log("")

    # ── 4. HF models ─────────────────────────────────────────────────
    def download_models(self):
        self.log("  ── AI models ──────────────────────────────")
        self.log("")
        self.dl.total_start = time.time()

        for name, info in MANIFEST["hf_models"].items():
            mid = info["model_id"]
            files = info["files"]
            total_mb = info.get("total_mb", 0)
            self.log(f"  [{name}] {info['desc']}")
            self.log(f"    {mid}")

            already = self._check_hf_cached(mid, files)
            missing = [f for f in files if f not in already]
            if not missing:
                self.log(f"    ✓ All {len(files)} files cached")
                self.log("")
                continue
            self.log(f"    {len(already)}/{len(files)} cached, "
                     f"{len(missing)} to download (~{total_mb} MB)")

            slug = mid.replace("/", "--")
            model_dl_dir = DOWNLOAD_DIR / slug
            model_dl_dir.mkdir(parents=True, exist_ok=True)

            # Per-file via huggingface_hub.hf_hub_download. Serialized
            # (no token = no parallel downloads — HF will rate-limit
            # anon clients that hammer in parallel, and aria2 already
            # uses 16 connections per single file).
            #
            # Each file is downloaded individually so the user sees
            # "[3/13] tokenizer.json (✓ 5.2 MB, 8.4 MB/s)" progress
            # instead of a silent 5-minute pause.
            failures = self._hf_per_file_download(mid, files, missing, model_dl_dir)
            if failures:
                self.log(f"    ✗ {len(failures)} file(s) failed; will NOT retry "
                         f"the whole model. Re-run installer to resume.")
                for fname in failures:
                    self.errors.append(f"hf_model {name}/{fname}")
                # Do NOT trigger the curl whole-file fallback here. If the
                # symptom is symlink failure (Win32 1314) or rate-limit,
                # restarting the full 3 GB curl download is exactly what
                # the user told us to never do.
            else:
                # Optionally mirror into our own downloads/ dir so the
                # offline-archive path still works.
                self._mirror_snapshot_to_downloads(mid, files, model_dl_dir)
            self.log("")
        self.dl.total_end = time.time()

    def _hf_per_file_download(self, mid: str, all_files: List[str],
                              missing: List[str], dl_dir: Path) -> List[str]:
        """Download each missing file individually with per-file progress.

        Returns the list of files that failed (empty list = full success).
        Uses the venv's huggingface_hub so the user's snapshot_download
        cache layout is identical to what transformers expects later.
        """
        helper = SCRIPT_DIR / "_hf_dl_helper.py"
        # The helper subprocess does ONE file at a time and prints a marker
        # line we can parse. We invoke it in a loop here so progress is
        # visible in real time at the per-file granularity.
        #
        # IMPORTANT: this body MUST be 7-bit ASCII. Path.write_text on
        # Windows defaults to cp1252 which mangles em-dashes (U+2014)
        # into U+FFFD which then makes Python 3.13+ refuse to parse the
        # file with a SyntaxError. We also pass encoding="utf-8" below
        # as belt-and-braces.
        helper.write_text(textwrap.dedent(f"""\
            # AUTO-GENERATED by installer.py - do not edit
            import os, sys, time
            os.environ["HF_HOME"] = r"{HF_CACHE}"
            os.environ["HF_HUB_OFFLINE"] = "0"
            # Quiet the noisy "you should enable symlinks" warning; we
            # already pre-flighted that check ourselves.
            os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
            # Disable hf_transfer which adds another moving part.
            os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
            try:
                from huggingface_hub import hf_hub_download
            except Exception as e:
                print("FAIL:huggingface_hub not installed:" + str(e))
                sys.exit(2)
            mid, fname = sys.argv[1], sys.argv[2]
            t0 = time.time()
            try:
                p = hf_hub_download(
                    repo_id=mid,
                    filename=fname,
                    cache_dir=r"{HF_CACHE}",
                )
                size = os.path.getsize(p)
                dt = max(time.time() - t0, 0.001)
                mbps = (size / dt) / (1024 * 1024)
                print(f"OK:{{size}}:{{mbps:.1f}}:{{p}}")
            except Exception as e:
                print("FAIL:" + str(e)[:500])
                sys.exit(1)
        """), encoding="utf-8")
        failures: List[str] = []
        total_missing = len(missing)
        n_all = len(all_files)

        def _try_helper(fname: str) -> Tuple[bool, str, int, float]:
            """Run the hf_hub_download helper once. Returns
            (success, error_or_path, size, mbps)."""
            try:
                r = run([str(VENV_PY), str(helper), mid, fname],
                        capture=True, timeout=7200, check=False)
            except Exception as e:
                return (False, f"helper crashed: {e}", 0, 0.0)
            stdout = (r.stdout or "").strip().splitlines()
            stderr = (r.stderr or "").strip()
            # Find the LAST OK:/FAIL: line — older code only looked at the
            # very last line, which silently swallowed crashes that printed
            # a traceback after the marker (or nothing at all).
            marker = ""
            for line in reversed(stdout):
                if line.startswith("OK:") or line.startswith("FAIL:"):
                    marker = line
                    break
            if r.returncode == 0 and marker.startswith("OK:"):
                try:
                    _, size_s, mbps_s, path_s = marker.split(":", 3)
                    return (True, path_s, int(size_s), float(mbps_s))
                except Exception:
                    return (True, "", 0, 0.0)
            # Build a useful error message instead of "unknown error"
            if marker.startswith("FAIL:"):
                err = marker[5:]
            elif stderr:
                # Last 2 lines of stderr are usually the actual exception
                err = " | ".join(stderr.splitlines()[-2:])
            elif stdout:
                err = stdout[-1]
            else:
                err = f"helper exited {r.returncode} with no output"
            return (False, err[:300], 0, 0.0)

        try:
            for idx, fname in enumerate(missing, start=1):
                # Show "[3/13] tokenizer.json" — files already cached count
                # in the denominator so the user sees the real position.
                pos = (n_all - total_missing) + idx
                self.log(f"    [{pos}/{n_all}] {fname} …")

                ok, info, size, mbps = _try_helper(fname)

                # One automatic retry on failure — covers transient HF
                # rate-limits, xet redirect hiccups, and the "0-byte
                # partial download left in cache" case.
                if not ok:
                    self.log(f"           ~ retrying ({info[:100]})")
                    self._purge_partial_hf_blob(mid, fname)
                    time.sleep(2.0)
                    ok, info, size, mbps = _try_helper(fname)

                # Last resort: bypass huggingface_hub entirely and pull
                # the file straight from huggingface.co via aria2c/curl,
                # then plant it into the HF cache layout so transformers
                # finds it exactly the same way it would otherwise.
                if not ok:
                    self.log(f"           ~ HF client failed, trying direct URL")
                    direct_ok, direct_size, direct_mbps, direct_err = \
                        self._hf_direct_url_fallback(mid, fname)
                    if direct_ok:
                        self.log(f"           ✓ {human(direct_size)} "
                                 f"({direct_mbps:.1f} MB/s, direct)")
                        continue
                    # Both paths failed — surface the BETTER error message
                    final_err = info if info and "unknown" not in info else direct_err
                    self.log(f"           ✗ {final_err[:240]}")
                    failures.append(fname)
                    continue

                if size > 0:
                    self.log(f"           ✓ {human(size)} ({mbps:.1f} MB/s)")
                else:
                    self.log(f"           ✓ done")
        finally:
            try:
                helper.unlink(missing_ok=True)
            except Exception:
                pass
        return failures

    def _purge_partial_hf_blob(self, mid: str, fname: str) -> None:
        """Remove any 0-byte or .incomplete blob left by a failed
        hf_hub_download so the next attempt starts clean. Best-effort."""
        slug = mid.replace("/", "--")
        blobs_dir = HF_CACHE / "hub" / f"models--{slug}" / "blobs"
        snaps_dir = HF_CACHE / "hub" / f"models--{slug}" / "snapshots"
        for d in (blobs_dir, snaps_dir):
            if not d.is_dir():
                continue
            try:
                for p in d.rglob("*.incomplete"):
                    try: p.unlink()
                    except Exception: pass
                for p in d.rglob("*"):
                    try:
                        if p.is_file() and p.stat().st_size == 0:
                            p.unlink()
                    except Exception:
                        pass
            except Exception:
                pass

    def _hf_direct_url_fallback(self, mid: str, fname: str
                                ) -> Tuple[bool, int, float, str]:
        """Download a HuggingFace file straight from huggingface.co
        using the multi-method DownloadManager (aria2c → curl → urllib),
        then plant it into the HF hub cache layout so transformers and
        huggingface_hub both find it on the next run.

        Returns (success, size_bytes, mbps, error_str).

        Cache layout written:
            HF_HOME/hub/models--<slug>/blobs/<sha256-or-hash>
            HF_HOME/hub/models--<slug>/snapshots/main/<fname>  -> blob
            HF_HOME/hub/models--<slug>/refs/main               (commit hash)
        """
        url = hf_file_url(mid, fname)
        slug = mid.replace("/", "--")
        model_root = HF_CACHE / "hub" / f"models--{slug}"
        blobs_dir = model_root / "blobs"
        snap_dir = model_root / "snapshots" / "main"
        refs_dir = model_root / "refs"
        for d in (blobs_dir, snap_dir, refs_dir):
            d.mkdir(parents=True, exist_ok=True)

        # Download to a temp location first; we name the blob after the
        # file's sha256 once the bytes are on disk.
        tmp_dest = blobs_dir / f"{fname.replace('/', '_')}.tmp"
        rec = self.dl.download_file(url, tmp_dest, label="")
        if not rec.success or not tmp_dest.exists():
            try: tmp_dest.unlink()
            except Exception: pass
            return (False, 0, 0.0, rec.error or "direct download failed")

        # Rename blob to its sha256 (HF cache convention) and point the
        # snapshot symlink/copy at it.
        blob_path = blobs_dir / rec.sha256
        try:
            if blob_path.exists():
                tmp_dest.unlink()
            else:
                tmp_dest.replace(blob_path)
        except Exception as e:
            return (False, 0, 0.0, f"blob rename failed: {e}")

        snap_target = snap_dir / fname
        snap_target.parent.mkdir(parents=True, exist_ok=True)
        try:
            if snap_target.exists() or snap_target.is_symlink():
                snap_target.unlink()
            try:
                # Symlink is what hf_hub_download normally creates; falls
                # back to copy if symlinks aren't permitted on this drive.
                snap_target.symlink_to(blob_path)
            except (OSError, NotImplementedError):
                shutil.copy2(blob_path, snap_target)
        except Exception as e:
            return (False, 0, 0.0, f"snapshot link failed: {e}")

        # refs/main lets huggingface_hub treat this as a resolved commit.
        # "main" as the literal contents is fine — transformers doesn't
        # verify the hash against the remote, only that the snapshot dir
        # named by refs/main exists. Don't clobber a real commit ref.
        try:
            ref_file = refs_dir / "main"
            if not ref_file.exists():
                ref_file.write_text("main", encoding="utf-8")
        except Exception:
            pass

        return (True, rec.size_bytes, rec.speed_mbps, "")

    def _mirror_snapshot_to_downloads(self, mid: str, files: List[str],
                                      dl_dir: Path) -> None:
        """Copy snapshot files into downloads/<slug>/ for the offline-archive
        story. Best-effort; failures here are non-fatal."""
        cached = self._check_hf_cached(mid, files)
        for f, src in cached.items():
            dst = dl_dir / f
            try:
                if dst.exists() and dst.stat().st_size == src.stat().st_size:
                    continue
                shutil.copy2(src, dst)
            except Exception:
                pass

    def _check_hf_cached(self, model_id: str, files: List[str]) -> Dict[str, Path]:
        slug = model_id.replace("/", "--")
        result: Dict[str, Path] = {}
        for base in (HF_CACHE / "hub", HF_CACHE):
            snaps = base / f"models--{slug}" / "snapshots"
            if not snaps.exists():
                continue
            for s in sorted(snaps.iterdir(), reverse=True):
                if not s.is_dir():
                    continue
                for f in files:
                    if f in result:
                        continue
                    p = s / f
                    if p.exists() and p.stat().st_size > 0:
                        result[f] = p
                if result:
                    break
            if result:
                break
        return result

    # ── local transfer-archive detection / adoption ─────────────────
    #
    # Logic (per v4.1.6 brief, "trace why installer.py"):
    #
    # If a `batchline-transfer-<ver>-<YYYYMMDD-HHMMSS>.7z[.NNN]` archive
    # is sitting in the install folder, EVERYTHING the network step
    # would otherwise fetch is already on disk. In that case:
    #   * aria2 is redundant -- skip the choco→aria install chain
    #     entirely (current code installs aria2 unconditionally, which
    #     is the bug you're asking me to trace).
    #   * 7-Zip becomes the critical tool, because we have to extract.
    #   * Models are routed through `_populate_hf_cache_from_dir`
    #     (the "send to location that works atm" path you mentioned)
    #     so transformers finds them on the next launch.

    def _find_local_transfer_archive(self) -> Optional[Path]:
        """Return the newest local transfer archive, or None.

        Matches `batchline-transfer-*.7z` AND `batchline-transfer-*.7z.001`
        (the multi-volume case 7z produces with -v4000m). Wildcard is
        the timestamp portion of `<kind>-<ver>-<YYYYMMDD-HHMMSS>.<ext>`,
        so we pick the most-recent run by name (which sorts == by time
        because of the YYYYMMDD-HHMMSS layout).
        """
        candidates: List[Path] = []
        # Plain single-volume archives
        candidates.extend(SCRIPT_DIR.glob("batchline-transfer-*.7z"))
        # Multi-volume: only the .001 part is the "entry point"; 7z
        # discovers the rest by name.
        candidates.extend(SCRIPT_DIR.glob("batchline-transfer-*.7z.001"))
        if not candidates:
            return None
        # Sort by name descending — timestamp embedding makes this == time
        candidates.sort(key=lambda p: p.name, reverse=True)
        return candidates[0]

    def _adopt_local_transfer_archive(self) -> bool:
        """If a local transfer archive exists, extract it and wire its
        contents into the HF cache so we can skip the network downloads.

        Returns True iff the install can now proceed offline (i.e. the
        archive was found, 7-Zip was available, extraction succeeded,
        and we successfully populated the HF cache from it).

        Caller (``install_system_deps`` / ``run``) uses the True return
        as the signal to SKIP ``_ensure_aria2c`` and the model-download
        phase. False means "no local archive, or extraction failed;
        proceed with the network path".
        """
        archive = self._find_local_transfer_archive()
        if archive is None:
            self.log("  ~ No local transfer archive found "
                     "(batchline-transfer-*.7z). Will download models.")
            return False

        self.log(f"  + Local transfer archive found: {archive.name}")
        self.log("    aria2c will NOT be installed -- nothing to download.")

        sevenzip = self._ensure_7z()
        if not sevenzip:
            self.log("  ✗ Cannot extract transfer archive: 7-Zip unavailable.")
            self.log("    Falling back to network download (aria2 path).")
            return False

        # Extract into a sibling staging dir we can clean up later.
        extract_dir = SCRIPT_DIR / "_transfer_unpack"
        try:
            if extract_dir.exists():
                shutil.rmtree(extract_dir, ignore_errors=True)
            extract_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            self.log(f"  ✗ Could not prepare extract dir: {e}")
            return False

        self.log(f"  ⋯ Extracting {archive.name} to {extract_dir.name}/ ...")
        # 7z x: extract with full paths
        #   -y       assume yes to all prompts (overwrite)
        #   -bsp1    progress to stdout
        #   -o<dir>  output directory
        cmd = [sevenzip, "x", str(archive), "-y", "-bsp1",
               f"-o{extract_dir}"]
        try:
            r = run(cmd, capture=True, timeout=7200, check=False)
        except Exception as e:
            self.log(f"  ✗ 7z extraction crashed: {e}")
            return False
        if r.returncode != 0:
            tail = ((r.stderr or r.stdout or "")
                    .strip().splitlines()[-3:])
            self.log(f"  ✗ 7z exit {r.returncode}:")
            for line in tail:
                self.log(f"      {line[:140]}")
            return False
        self.log("  ✓ Extraction complete; verifying contents...")

        # The archive was made from SCRIPT_DIR (excluding venv/, downloads/,
        # __pycache__/, *.pyc, .locks, *.incomplete, receipt.md), so its
        # top-level should mirror the install folder. Most importantly:
        #   .hf-cache/           ← full HF Hub cache (snapshots + blobs)
        #   model.pt             ← aesthetic scorer weights
        #   batchline_gui.py etc. (already present, harmless overwrite)
        src_hf = extract_dir / ".hf-cache"
        merged_any = False
        if src_hf.is_dir():
            # Direct merge of the .hf-cache tree -- preserves the
            # snapshots/blobs/refs layout exactly as transformers expects.
            try:
                self._merge_tree_preserving(src_hf, HF_CACHE)
                merged_any = True
                self.log(f"  ✓ HF cache merged from archive into {HF_CACHE.name}/")
            except Exception as e:
                self.log(f"  ~ HF cache merge had problems: {e}")

        # Mirror model.pt and any other root-level extras that the
        # manifest's extra_files list points at, but only if missing
        # (don't clobber a user's hand-replaced weights).
        for name, info in MANIFEST.get("extra_files", {}).items():
            dest = Path(info["path"])
            if dest.exists() and dest.stat().st_size > 1000:
                continue
            src = extract_dir / dest.name
            if src.exists():
                try:
                    shutil.copy2(src, dest)
                    self.log(f"  ✓ Adopted {dest.name} from archive "
                             f"({human(dest.stat().st_size)})")
                    merged_any = True
                except Exception as e:
                    self.log(f"  ~ Could not adopt {dest.name}: {e}")

        # Verify: at minimum, every required HF model must now be
        # `_check_hf_cached`-visible. If not, the archive was incomplete
        # and we should fall back to the network path rather than mark
        # success and have transformers crash at GUI launch.
        all_ok = True
        for mname, minfo in MANIFEST["hf_models"].items():
            cached = self._check_hf_cached(minfo["model_id"], minfo["files"])
            missing = [f for f in minfo["files"] if f not in cached]
            if missing:
                all_ok = False
                self.log(f"  ✗ {mname}: archive missing "
                         f"{len(missing)}/{len(minfo['files'])} files "
                         f"(e.g. {missing[0]})")

        # Cleanup the staging dir on success; keep on failure so the
        # user can inspect what was actually inside.
        if all_ok and merged_any:
            try:
                shutil.rmtree(extract_dir, ignore_errors=True)
            except Exception:
                pass
            self.log("  ✓ Transfer archive fully adopted; skipping network step.")
            return True

        self.log(f"  ~ Archive incomplete; staging dir kept at {extract_dir}")
        self.log("    Falling back to network download for missing pieces.")
        return False

    def _merge_tree_preserving(self, src: Path, dst: Path) -> None:
        """Recursively copy src into dst without clobbering existing files
        of the same size (HF blobs are content-addressed so same name +
        same size == same content). Symlinks in src are recreated as
        symlinks where possible, copied otherwise (matches the
        permission-aware behaviour the rest of this file uses).
        """
        dst.mkdir(parents=True, exist_ok=True)
        for entry in src.iterdir():
            target = dst / entry.name
            if entry.is_symlink():
                try:
                    link_to = os.readlink(entry)
                    if target.exists() or target.is_symlink():
                        target.unlink()
                    try:
                        os.symlink(link_to, target)
                    except (OSError, NotImplementedError):
                        if entry.is_file():
                            shutil.copy2(entry, target)
                except Exception:
                    pass
            elif entry.is_dir():
                self._merge_tree_preserving(entry, target)
            elif entry.is_file():
                if (target.exists() and target.is_file() and
                        target.stat().st_size == entry.stat().st_size):
                    continue  # assume identical (HF blob convention)
                try:
                    shutil.copy2(entry, target)
                except Exception:
                    pass

    def _populate_hf_cache_from_dir(self, model_id: str, files: List[str],
                                    src_dir: Path) -> None:
        slug = model_id.replace("/", "--")
        hub_model_dir = HF_CACHE / "hub" / f"models--{slug}"
        blobs_dir = hub_model_dir / "blobs"
        snaps_dir = hub_model_dir / "snapshots"
        blobs_dir.mkdir(parents=True, exist_ok=True)

        commit_parts: List[str] = []
        for f in files:
            src = src_dir / f
            if not src.exists():
                continue
            file_hash = sha256_file(src)
            commit_parts.append(file_hash)
            blob_path = blobs_dir / file_hash
            if not blob_path.exists():
                shutil.copy2(src, blob_path)

        if not commit_parts:
            return
        commit_hash = hashlib.sha256(
            "".join(commit_parts).encode()).hexdigest()[:40]
        snap_dir = snaps_dir / commit_hash
        snap_dir.mkdir(parents=True, exist_ok=True)
        for f in files:
            src = src_dir / f
            if not src.exists():
                continue
            file_hash = sha256_file(src)
            link = snap_dir / f
            if link.exists():
                continue
            # Symlinks on Windows need either admin or Developer Mode.
            # Try symlink, fall back to copy quietly — transformers
            # accepts either layout.
            try:
                link.symlink_to(blobs_dir / file_hash)
            except (OSError, NotImplementedError):
                shutil.copy2(blobs_dir / file_hash, link)
        refs_dir = hub_model_dir / "refs"
        refs_dir.mkdir(parents=True, exist_ok=True)
        (refs_dir / "main").write_text(commit_hash, encoding="utf-8")

    # ── 5. extras ────────────────────────────────────────────────────
    def download_extras(self):
        self.log("  ── Scoring weights ────────────────────────")
        self.log("")
        for name, info in MANIFEST.get("extra_files", {}).items():
            dest = Path(info["path"])
            if dest.exists() and dest.stat().st_size > 1000:
                self.log(f"  ✓ {name} ({human(dest.stat().st_size)}) — "
                         f"{info.get('desc', '')}")
                continue
            self.log(f"  ✗ {name} MISSING — {info.get('desc', '')}")
            self.log(f"  ⋯ Downloading {name} ({info.get('size_mb', 0)} MB)...")
            rec = self.dl.download_file(
                info["url"], dest,
                expected_bytes=info.get("size_mb", 0) * 1024 * 1024,
                label=f"    {name}",
            )
            if rec.success:
                self.log(f"  ↑ {name} ({human(rec.size_bytes)}, "
                         f"SHA-256: {rec.sha256[:16]}...)")
            else:
                self.log(f"  ✗ {name} FAILED: {rec.error}")
                self.errors.append(f"extra {name}: {rec.error}")
        self.log("")

    # ── 6. patches + launchers ───────────────────────────────────────
    def post_install_patches(self):
        self.log("  ── Finishing setup ────────────────────────")
        self.log("")
        self._patch_florence_flash_attn()
        self._remap_hed_weights()
        self._write_launchers()
        if self.make_shortcut:
            self._write_start_menu_shortcut()
        # Canonical (always-current) manifest + a timestamped historical
        # copy. Same `<kind>-<ver>-<ts>.<ext>` convention as the transfer
        # archive, so `dir install_manifest-*.json` lists every install
        # attempt's snapshot in order.
        manifest_blob = json.dumps(MANIFEST, indent=2, default=str)
        MANIFEST_PATH.write_text(manifest_blob, encoding="utf-8")
        ts = time.strftime("%Y%m%d-%H%M%S")
        stamped_manifest = (SCRIPT_DIR /
            f"install_manifest-{INSTALLER_VERSION}-{ts}.json")
        try:
            stamped_manifest.write_text(manifest_blob, encoding="utf-8")
        except Exception:
            pass
        self.log(f"  ✓ {MANIFEST_PATH.name}  (and {stamped_manifest.name})")
        self.log("")

    def _patch_florence_flash_attn(self):
        sentinel = "# PATCHED_BY_INSTALLER_NO_FLASH_ATTN"
        patterns = [
            "from flash_attn.bert_padding import index_first_axis, pad_input, unpad_input",
            "from flash_attn import flash_attn_func, flash_attn_varlen_func",
        ]
        patched = 0
        for base in (HF_CACHE / "hub", HF_CACHE / "transformers",
                     HF_CACHE / "modules"):
            if not base.exists():
                continue
            for py_file in base.rglob("modeling_florence2.py"):
                try:
                    content = py_file.read_text(encoding="utf-8")
                    if sentinel in content:
                        continue
                    out: List[str] = []
                    did = False
                    for line in content.splitlines(keepends=True):
                        s = line.strip()
                        if any(s.startswith(p) or s == p.strip() for p in patterns):
                            indent = len(line) - len(line.lstrip())
                            out.append(" " * indent + "# " + line.lstrip())
                            did = True
                        else:
                            out.append(line)
                    if did:
                        out.append(f"\n{sentinel}\n")
                        py_file.write_text("".join(out), encoding="utf-8")
                        patched += 1
                except Exception:
                    pass
        self.log(f"  ✓ flash_attn patched in {patched} file(s)")

    def _remap_hed_weights(self):
        hed_dir = DOWNLOAD_DIR / "lllyasviel--Annotators"
        old_file = hed_dir / "network-bsds500.pth"
        new_file = hed_dir / "ControlNetHED.pth"
        if new_file.exists() and new_file.stat().st_size > 10000:
            self.log(f"  ✓ HED weights already remapped "
                     f"({human(new_file.stat().st_size)})")
            return
        if not old_file.exists() or old_file.stat().st_size < 10000:
            self.log("  ~ HED weights not present; skipping remap")
            return
        helper = SCRIPT_DIR / "_hed_remap_helper.py"
        helper.write_text(textwrap.dedent(f"""\
            import shutil
            from pathlib import Path
            try:
                import torch
            except Exception as e:
                print("SKIP: torch missing: " + str(e))
                raise SystemExit(0)
            old_file = Path(r"{old_file}")
            new_file = Path(r"{new_file}")
            sd = torch.load(str(old_file), map_location="cpu", weights_only=False)
            if any(k.startswith("block") for k in sd):
                if str(old_file) != str(new_file):
                    shutil.copy2(str(old_file), str(new_file))
                print("SKIP: already in new format")
                raise SystemExit(0)
            remap = {{}}
            for suffix in ("weight", "bias"):
                remap[f"moduleVggOne.0.{{suffix}}"] = f"block1.convs.0.{{suffix}}"
                remap[f"moduleVggOne.2.{{suffix}}"] = f"block1.convs.1.{{suffix}}"
                remap[f"moduleVggTwo.1.{{suffix}}"] = f"block2.convs.0.{{suffix}}"
                remap[f"moduleVggTwo.3.{{suffix}}"] = f"block2.convs.1.{{suffix}}"
                remap[f"moduleVggThr.1.{{suffix}}"] = f"block3.convs.0.{{suffix}}"
                remap[f"moduleVggThr.3.{{suffix}}"] = f"block3.convs.1.{{suffix}}"
                remap[f"moduleVggThr.5.{{suffix}}"] = f"block3.convs.2.{{suffix}}"
                remap[f"moduleVggFou.1.{{suffix}}"] = f"block4.convs.0.{{suffix}}"
                remap[f"moduleVggFou.3.{{suffix}}"] = f"block4.convs.1.{{suffix}}"
                remap[f"moduleVggFou.5.{{suffix}}"] = f"block4.convs.2.{{suffix}}"
                remap[f"moduleVggFiv.1.{{suffix}}"] = f"block5.convs.0.{{suffix}}"
                remap[f"moduleVggFiv.3.{{suffix}}"] = f"block5.convs.1.{{suffix}}"
                remap[f"moduleVggFiv.5.{{suffix}}"] = f"block5.convs.2.{{suffix}}"
                remap[f"moduleScoreOne.{{suffix}}"] = f"block1.projection.{{suffix}}"
                remap[f"moduleScoreTwo.{{suffix}}"] = f"block2.projection.{{suffix}}"
                remap[f"moduleScoreThr.{{suffix}}"] = f"block3.projection.{{suffix}}"
                remap[f"moduleScoreFou.{{suffix}}"] = f"block4.projection.{{suffix}}"
                remap[f"moduleScoreFiv.{{suffix}}"] = f"block5.projection.{{suffix}}"
            new_sd = {{remap[k]: v for k, v in sd.items() if k in remap}}
            new_sd["norm"] = torch.tensor([[[[0.485*255]], [[0.456*255]], [[0.406*255]]]])
            torch.save(new_sd, str(new_file))
            try:
                from controlnet_aux.hed import ControlNetHED_Apache2
                net = ControlNetHED_Apache2()
                missing, _ = net.load_state_dict(new_sd, strict=False)
                if missing:
                    print(f"WARN: {{len(missing)}} missing keys")
                else:
                    print(f"OK: {{len(new_sd)}} keys, verified")
            except Exception as e:
                print(f"OK-but-not-verified: {{len(new_sd)}} keys ({{e}})")
        """), encoding="utf-8")
        try:
            r = run([str(VENV_PY), str(helper)], capture=True,
                    timeout=180, check=False)
            out = (r.stdout or "").strip()
            if "OK:" in out:
                self.log(f"  ✓ HED weights remapped "
                         f"({human(new_file.stat().st_size)})")
            elif "SKIP" in out:
                self.log(f"  ~ HED remap skipped ({out[:80]})")
            else:
                self.log(f"  ~ HED remap: {out[:120]}")
        except Exception as e:
            self.log(f"  ✗ HED remap failed: {e}")
            self.errors.append(f"HED remap: {e}")
        finally:
            try:
                helper.unlink(missing_ok=True)
            except Exception:
                pass

    # ── optional: package install for transfer to another machine ──
    def _offer_package_for_transfer(self) -> None:
        """Offer to bundle a clean install into a 7z archive for moving
        to another machine. Refuses on a partial install (the caller
        in ``_print_final_banner`` already skips us in that case, but
        ``--package`` invokes us directly, so guard here too).

        Skips silently if 7z isn't available and we can't install it.
        Multi-volume split at ~4 GB so the archive fits on FAT32 sticks
        and writable DVDs.

        Excludes ``venv/`` (Python-version-specific, not portable),
        ``downloads/`` (already mirrored into the HF cache), and lock
        files. Includes ``.hf-cache/`` so the destination machine has
        an offline-capable model cache and only needs to rebuild the
        venv with a second installer.bat run.
        """
        # Refuse to package a partial install. Re-encoding errors into
        # a transfer archive just spreads the problem to other machines.
        if self.errors:
            return

        sevenzip = self._ensure_7z()
        if not sevenzip:
            # Quiet skip — most users won't want this and the success
            # banner shouldn't be drowned in package-it-up chatter.
            return

        self.log("")
        self.log("  Copy to another PC?")
        self.log("  -------------------")
        self.log("  This bundles your installed Batchline -- models, settings,")
        self.log("  and shortcuts -- into a single archive you can copy to a")
        self.log("  USB stick or share with another computer.")
        self.log("")
        self.log("  The Python environment is left out (it gets rebuilt on")
        self.log("  the other PC the first time you run installer.bat there),")
        self.log("  which means no second ~5 GB model download.")
        self.log("")
        ans = ""
        try:
            ans = input("  Make a transfer copy now? [y/N]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            ans = ""
        if ans not in ("y", "yes"):
            self.log("  Skipped. You can do this later with:")
            self.log("      installer.bat --package")
            self.log("")
            return

        # Filename convention used by every artefact this installer
        # produces:  <kind>-<version>-<YYYYMMDD-HHMMSS>.<ext>
        # The timestamp position is the "*" in glob terms, so old runs
        # never clobber a new one and the user can do
        #     dir batchline-transfer-*.7z
        # to find every transfer copy they ever made.
        ts = time.strftime("%Y%m%d-%H%M%S")
        out = SCRIPT_DIR / f"batchline-transfer-{INSTALLER_VERSION}-{ts}.7z"
        # 7z arg notes:
        #   -mx=5      moderate compression (weights are already compressed)
        #   -v4000m    split into 4000 MB volumes for FAT32 / dual-layer DVD
        #   -ssw       lock-file safe
        #   -bsp1      progress to stdout so the user sees something
        #   -xr!NAME   recursive exclude
        cmd = [
            sevenzip, "a", "-t7z", "-mx=5", "-mmt=on", "-ssw", "-bsp1",
            "-v4000m",
            "-xr!venv",
            "-xr!downloads",
            "-xr!__pycache__",
            "-xr!*.pyc",
            "-xr!.locks",
            "-xr!*.incomplete",
            "-xr!receipt.md",
            str(out),
            str(SCRIPT_DIR) + os.sep + "*",
        ]
        self.log(f"  ⋯ Creating {out.name} (this can take a while)...")
        try:
            r = run(cmd, capture=True, timeout=7200, check=False)
            if r.returncode == 0:
                # 7z's multi-volume names are out.7z.001, .002, ...
                parts = sorted(SCRIPT_DIR.glob(out.name + ".*"))
                if parts:
                    total = sum(p.stat().st_size for p in parts)
                    self.log(f"  Done. {len(parts)} file(s), "
                             f"{human(total)} in total:")
                    for p in parts:
                        self.log(f"      {p.name}   ({human(p.stat().st_size)})")
                elif out.exists():
                    self.log(f"  Done. {out.name}  "
                             f"({human(out.stat().st_size)})")
                self.log("")
                self.log("  How to use the transfer copy on another PC:")
                self.log("    1. Copy ALL of the files above to the new PC,")
                self.log("       into the same folder.")
                self.log("    2. Right-click the file ending in '.001' and")
                self.log("       choose 'Extract here' (needs 7-Zip installed).")
                self.log("    3. Open the extracted folder and run installer.bat.")
                self.log("       The AI models will already be present, so it")
                self.log("       only has to set up the Python side.")
            else:
                tail = (r.stderr or r.stdout or "").strip().splitlines()[-3:]
                self.log(f"  The transfer copy could not be created "
                         f"(7-Zip exit {r.returncode}):")
                for line in tail:
                    self.log(f"      {line[:120]}")
        except Exception as e:
            self.log(f"  The transfer copy could not be created: {e}")
        self.log("")

    def _ensure_7z(self) -> Optional[str]:
        """Locate, install, and verify 7-Zip. Returns the .exe path or None.

        Resolution order (v4.1.6 — Chocolatey is now the ONLY thing choco
        is used for; aria2c does NOT touch choco anymore):
          1. ``which("7z")`` / common install paths
          2. ``winget install 7zip.7zip``     — no admin needed
          3. ``choco install 7zip``           — uses existing choco; or,
             if admin, bootstraps Chocolatey first then installs 7zip
          4. Verify the located binary actually runs (``7z i``) before
             returning a path. A 7-Zip that's installed-but-broken
             (e.g. missing VC++ runtime, AV quarantine) is worse than
             a missing 7-Zip — caller can fall back to skipping the
             transfer step.
        """
        def _verify(path: str) -> Optional[str]:
            """Run ``7z i`` to confirm the binary works."""
            try:
                r = run([path, "i"], capture=True, timeout=20, check=False)
                if r.returncode == 0 and "7-Zip" in (r.stdout or ""):
                    return path
                tail = ((r.stderr or r.stdout or "")
                        .strip().splitlines()[-1:] or [""])[0]
                self.log(f"  ~ 7-Zip at {path} did not verify "
                         f"(exit {r.returncode}): {tail[:120]}")
            except Exception as e:
                self.log(f"  ~ 7-Zip verify at {path} crashed: {e}")
            return None

        def _located() -> Optional[str]:
            for name in ("7z", "7z.exe"):
                p = which(name)
                if p:
                    return p
            for cand in (
                r"C:\Program Files\7-Zip\7z.exe",
                r"C:\Program Files (x86)\7-Zip\7z.exe",
            ):
                if Path(cand).exists():
                    return cand
            return None

        # 1. Already installed?
        p = _located()
        if p:
            v = _verify(p)
            if v:
                return v
            # fall through and try a reinstall

        # 2. winget (per-user, no admin required on Windows 11)
        if which("winget"):
            self.log("  ⋯ 7-Zip not found; trying winget install 7zip.7zip ...")
            try:
                run(["winget", "install", "-e", "--id", "7zip.7zip",
                     "--accept-package-agreements", "--accept-source-agreements",
                     "--silent"], capture=True, timeout=600, check=False)
            except Exception as e:
                self.log(f"  ~ winget call for 7zip failed: {e}")
            p = _located()
            if p:
                v = _verify(p)
                if v:
                    self.log(f"  ✓ 7-Zip installed and verified: {v}")
                    return v

        # 3. choco — existing install OR bootstrap (admin-only bootstrap)
        if not which("choco") and self.admin:
            self._install_chocolatey()
        if which("choco"):
            self.log("  ⋯ choco install 7zip -y --no-progress ...")
            try:
                r = run(["choco", "install", "7zip", "-y", "--no-progress"],
                        capture=True, timeout=600, check=False)
                if r.returncode != 0:
                    tail = (r.stderr or r.stdout or "").strip().splitlines()[-2:]
                    self.log(f"  ~ choco install 7zip exit {r.returncode}: "
                             f"{' | '.join(tail)[:160]}")
            except Exception as e:
                self.log(f"  ~ choco install 7zip exception: {e}")
            p = _located()
            if p:
                v = _verify(p)
                if v:
                    self.log(f"  ✓ 7-Zip installed and verified: {v}")
                    return v

        # Out of ideas — caller decides whether this is fatal.
        return None

    def _write_launchers(self):
        """Write Batchline.bat (GUI) + Batchline-CLI.bat (orchestrator CLI)."""
        gui_bat = SCRIPT_DIR / "Batchline.bat"
        cli_bat = SCRIPT_DIR / "Batchline-CLI.bat"
        ps1 = SCRIPT_DIR / "Batchline.ps1"

        # Prefer pythonw.exe for the GUI so no console window pops up;
        # fall back to python.exe if pythonw isn't present.
        pyw = "pythonw.exe" if VENV_PYW.exists() else "python.exe"

        gui_bat.write_text(
            "@echo off\r\n"
            "REM Batchline GUI launcher (Windows)\r\n"
            f'cd /d "{SCRIPT_DIR}"\r\n'
            f'start "" "{VENV_DIR}\\Scripts\\{pyw}" "{SCRIPT_DIR}\\batchline_gui.py" %*\r\n',
            encoding="utf-8",
        )
        cli_bat.write_text(
            "@echo off\r\n"
            "REM Batchline CLI launcher (Windows)\r\n"
            f'cd /d "{SCRIPT_DIR}"\r\n'
            f'"{VENV_PY}" "{SCRIPT_DIR}\\orchestrator.py" %*\r\n',
            encoding="utf-8",
        )
        ps1.write_text(
            "# Batchline PowerShell launcher\r\n"
            f"Set-Location -LiteralPath '{SCRIPT_DIR}'\r\n"
            f"& '{VENV_PY}' '{SCRIPT_DIR}\\orchestrator.py' @args\r\n",
            encoding="utf-8",
        )
        self.log(f"  ✓ Launchers: Batchline.bat, Batchline-CLI.bat, Batchline.ps1")

    def _write_start_menu_shortcut(self):
        """Create a Start-Menu .lnk via WScript.Shell (no extra deps)."""
        try:
            start_menu = (Path(os.environ.get("APPDATA", "")) /
                          "Microsoft" / "Windows" / "Start Menu" / "Programs")
            if not start_menu.exists():
                self.log("  ~ Start Menu folder not found; skipping shortcut")
                return
            lnk = start_menu / "Batchline.lnk"
            pyw = "pythonw.exe" if VENV_PYW.exists() else "python.exe"
            target = str(VENV_DIR / "Scripts" / pyw)
            args = f'"{SCRIPT_DIR / "batchline_gui.py"}"'
            workdir = str(SCRIPT_DIR)
            helper = SCRIPT_DIR / "_lnk_helper.ps1"
            helper.write_text(textwrap.dedent(f"""\
                $sh = New-Object -ComObject WScript.Shell
                $lnk = $sh.CreateShortcut('{lnk}')
                $lnk.TargetPath = '{target}'
                $lnk.Arguments = '{args}'
                $lnk.WorkingDirectory = '{workdir}'
                $lnk.IconLocation = '{target},0'
                $lnk.Description = 'Batchline v4 — Concurrent RAW Pipeline'
                $lnk.Save()
            """), encoding="utf-8")
            r = run(["powershell", "-ExecutionPolicy", "Bypass",
                     "-NoProfile", "-File", str(helper)],
                    capture=True, timeout=30, check=False)
            if r.returncode == 0 and lnk.exists():
                self.log(f"  ✓ Start-Menu shortcut: {lnk}")
            else:
                self.log(f"  ~ Start-Menu shortcut failed: "
                         f"{(r.stderr or r.stdout or '').strip()[:120]}")
            try:
                helper.unlink(missing_ok=True)
            except Exception:
                pass
        except Exception as e:
            self.log(f"  ~ Shortcut creation failed: {e}")

    # ── receipt ──────────────────────────────────────────────────────
    def write_receipt(self):
        """Write the human-readable receipt.md, but ONLY on a clean install.

        On a failed/partial install the receipt is misleading -- it would
        list "what got installed" without making the failure the headline.
        The machine-readable install_manifest.json (written separately in
        post_install_patches) is the right artefact for a half-finished
        install: it carries the full manifest so a second installer run
        can reconcile what's missing, and the on-screen error block plus
        the exit code carry the bad news for the user.
        """
        self.install_end = time.time()
        if self.errors:
            # Clean up any stale receipt from an earlier successful run so
            # a user staring at a freshly-failed install doesn't see an
            # out-of-date "all good" file next to the error banner.
            try:
                if RECEIPT_PATH.exists():
                    RECEIPT_PATH.unlink()
                    self.log(f"  ~ Skipped receipt.md (install incomplete; "
                             f"removed stale {RECEIPT_PATH.name}).")
                else:
                    self.log("  ~ Skipped receipt.md (install incomplete).")
            except Exception:
                self.log("  ~ Skipped receipt.md (install incomplete).")
            self.log("    install_manifest.json carries the full state for "
                     "the next run.")
            return
        total_elapsed = self.install_end - self.install_start
        lines: List[str] = []
        a = lines.append
        a(f"# Batchline Installer v{INSTALLER_VERSION} — Receipt")
        a("")
        a("## Summary")
        a(f"- **Version:** {INSTALLER_VERSION}")
        a(f"- **Platform:** {platform.system()} {platform.release()} "
          f"({platform.machine()})")
        a(f"- **Device:** {self.gpu.name} (device={self.gpu.device_str})")
        a(f"- **Directory:** {SCRIPT_DIR}")
        a(f"- **Started:** "
          f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(self.install_start))}")
        a(f"- **Finished:** "
          f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(self.install_end))}")
        a(f"- **Elapsed:** {total_elapsed:.0f}s ({total_elapsed/60:.1f} min)")
        a(f"- **Errors:** {len(self.errors)}")
        a("")
        if self.dl.records:
            a("## Downloads")
            a("| File | Size | Speed | SHA-256 | Status |")
            a("|------|------|-------|----------|--------|")
            total_bytes = 0
            for rec in self.dl.records:
                fname = Path(rec.dest).name
                status = "✓" if rec.success else f"✗ {rec.error[:40]}"
                speed = (f"{rec.speed_mbps:.1f} MB/s"
                         if rec.speed_mbps > 0 else "-")
                sha = (rec.sha256[:16] + "...") if rec.sha256 else "-"
                a(f"| {fname} | {human(rec.size_bytes)} | {speed} | "
                  f"`{sha}` | {status} |")
                if rec.success:
                    total_bytes += rec.size_bytes
            dl_time = (self.dl.total_end - self.dl.total_start
                       if self.dl.total_end > self.dl.total_start else 1)
            avg = (total_bytes / dl_time) / (1024 * 1024) if dl_time > 0 else 0
            a("")
            a(f"**Total downloaded:** {human(total_bytes)}")
            a(f"**Average speed:** {avg:.1f} MB/s")
            a("")
        a("## File Manifest (SHA-256)")
        a("")
        key_files = [
            SCRIPT_DIR / "model.pt",
            SCRIPT_DIR / "orchestrator.py",
            SCRIPT_DIR / "batchline_gui.py",
            SCRIPT_DIR / "local_adapter.py",
            SCRIPT_DIR / "pipeline_types.py",
            SCRIPT_DIR / "flop_eval.py",
            SCRIPT_DIR / "hdd_diagnostics.py",
            SCRIPT_DIR / "local_processor.py",
            SCRIPT_DIR / "ai_process.py",
            SCRIPT_DIR / "installer.py",
            SCRIPT_DIR / "install_manifest.json",
            SCRIPT_DIR / "Batchline.bat",
            SCRIPT_DIR / "Batchline-CLI.bat",
        ]
        for fp in key_files:
            if fp.exists():
                h = sha256_file(fp)
                try:
                    rel = fp.relative_to(SCRIPT_DIR)
                except ValueError:
                    rel = fp.name
                a(f"- `{rel}` — `{h[:32]}...` ({human(fp.stat().st_size)})")
        a("")
        a("## Key Paths")
        a("```")
        a(f"  Workspace:  {SCRIPT_DIR}")
        a(f"  HF cache:   {HF_CACHE}")
        a(f"  Downloads:  {DOWNLOAD_DIR}")
        a(f"  Venv:       {VENV_DIR}")
        a(f"  GUI:        {SCRIPT_DIR}\\Batchline.bat")
        a(f"  CLI:        {SCRIPT_DIR}\\Batchline-CLI.bat /path/to/raws")
        a("```")
        a("")
        if self.errors:
            a("## Errors")
            for e in self.errors:
                a(f"- ✗ {e}")
            a("")
        a("## Offline Operation")
        a("After install, Batchline works without internet:")
        a("```")
        a(f"  set HF_HOME={HF_CACHE}")
        a("  set HF_HUB_OFFLINE=1")
        a("  set TRANSFORMERS_OFFLINE=1")
        a(f'  "{VENV_PY}" "{SCRIPT_DIR}\\batchline_gui.py"')
        a("```")
        receipt_blob = "\n".join(lines)
        RECEIPT_PATH.write_text(receipt_blob, encoding="utf-8")
        # Timestamped historical copy, same convention as the transfer
        # archive and install_manifest: <kind>-<ver>-<ts>.<ext>.
        ts = time.strftime("%Y%m%d-%H%M%S")
        stamped_receipt = (SCRIPT_DIR /
            f"receipt-{INSTALLER_VERSION}-{ts}.md")
        try:
            stamped_receipt.write_text(receipt_blob, encoding="utf-8")
        except Exception:
            pass
        self.log(f"  ✓ {RECEIPT_PATH.name}  (and {stamped_receipt.name})")

    # ── pre-flight ───────────────────────────────────────────────────
    def _install_chocolatey(self) -> bool:
        """Auto-install Chocolatey (admin only). Returns True on success.

        Uses the official Get.Chocolatey.org one-liner via PowerShell.
        Idempotent: if choco is already on PATH, we just return True.

        NOTE (v4.1.6): Chocolatey is now used ONLY to check/install 7-Zip
        during the patching / transfer step. aria2c is handled exclusively
        by winget (or curl/urllib fallback). Two reasons:
          * Chocolatey for aria2 was a Rube-Goldberg fallback inside
            another fallback — winget is shipped with Windows 11 by
            default, choco is not.
          * 7-Zip is the one tool we want even for users who never use
            aria2 (offline patching of HED weights, transfer archives).
        """
        if which("choco"):
            return True
        if not self.admin:
            return False  # never try to install choco without admin
        self.log("  ⋯ Installing Chocolatey (one-time, admin-only)...")
        ps_cmd = (
            "Set-ExecutionPolicy Bypass -Scope Process -Force; "
            "[System.Net.ServicePointManager]::SecurityProtocol = "
            "[System.Net.ServicePointManager]::SecurityProtocol -bor 3072; "
            "iex ((New-Object System.Net.WebClient).DownloadString("
            "'https://community.chocolatey.org/install.ps1'))"
        )
        try:
            r = run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
                     "-Command", ps_cmd],
                    capture=True, timeout=600, check=False)
            if r.returncode == 0 or which("choco"):
                # choco installs to C:\ProgramData\chocolatey\bin which is
                # added to system PATH but won't be visible to THIS process
                # until we add it manually.
                choco_bin = Path(os.environ.get("PROGRAMDATA",
                                                "C:\\ProgramData")) / "chocolatey" / "bin"
                if choco_bin.is_dir():
                    os.environ["PATH"] = str(choco_bin) + os.pathsep + os.environ.get("PATH", "")
                if which("choco"):
                    self.log("  ✓ Chocolatey installed")
                    return True
            tail = (r.stderr or r.stdout or "").strip().splitlines()[-3:]
            self.log(f"  ✗ Chocolatey install failed: {' | '.join(tail)[:160]}")
            return False
        except Exception as exc:
            self.log(f"  ✗ Chocolatey install exception: {exc}")
            return False

    def _install_aria2c_via_choco(self) -> bool:
        """Last-resort aria2c install via Chocolatey.

        Only called when:
          * NO local transfer archive is present (so we really do have
            to hit the network for ~5 GB), AND
          * winget didn't deliver aria2c (winget missing, or its install
            failed silently).

        Choco is heavy (full PowerShell bootstrap if not present, admin
        required) so we keep it strictly behind those two gates.
        """
        if not which("choco"):
            return False
        self.log("  ⋯ choco install aria2 -y --no-progress ...")
        try:
            r = run(["choco", "install", "aria2", "-y", "--no-progress"],
                    capture=True, timeout=600, check=False)
            ok = r.returncode == 0 or bool(find_aria2c())
            if ok:
                self.log("  ✓ aria2c installed via Chocolatey")
                return True
            tail = (r.stderr or r.stdout or "").strip().splitlines()[-2:]
            self.log(f"  ✗ choco install aria2 failed: {' | '.join(tail)[:160]}")
            return False
        except Exception as exc:
            self.log(f"  ✗ choco install aria2 exception: {exc}")
            return False

    def _ensure_aria2c(self) -> bool:
        """Make sure ``aria2c`` is reachable from this process.

        Resolution order (v4.1.6, gated by transfer-archive presence):
          1. ``find_aria2c()``               -- PATH + winget install dir
          2. winget                          -- no admin needed; default Win11
          3. choco (existing)                -- if user already has choco
          4. bootstrap choco then choco aria2 -- admin only; deep fallback

        IMPORTANT: this method is intentionally never called when a local
        transfer archive (``batchline-transfer-*.7z*``) exists -- there's
        nothing to download in that case so aria2 is redundant. The
        caller (``install_system_deps`` / ``preflight``) gates on that.
        """
        def _adopt(path: str) -> None:
            self.dl.aria2_available = True
            d = str(Path(path).parent)
            if d not in os.environ.get("PATH", ""):
                os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")

        existing = find_aria2c()
        if existing:
            self.log(f"  ✓ aria2c found: {existing}")
            _adopt(existing)
            return True

        if which("winget"):
            self.log("  ⋯ winget install aria2.aria2 ...")
            if self.dl.install_tool_winget("aria2c", "aria2.aria2"):
                p = find_aria2c()
                if p:
                    self.log(f"  ✓ aria2c installed via winget: {p}")
                    _adopt(p)
                    return True

        # Choco (existing install) — no admin needed for use, only for
        # bootstrap, so this branch is cheap to try.
        if which("choco"):
            if self._install_aria2c_via_choco():
                p = find_aria2c()
                if p:
                    _adopt(p)
                    return True

        # Bootstrap choco then aria2 — admin only, deep fallback.
        if self.admin and self._install_chocolatey():
            if self._install_aria2c_via_choco():
                p = find_aria2c()
                if p:
                    _adopt(p)
                    return True

        return False

    def preflight(self) -> bool:
        """Hard checks that must pass before we touch ~4 GB of downloads.

        Behaviour:
          * Admin            → silently auto-install missing system deps
                               (winget → choco → install choco → aria2c).
                               Symlinks always work for admin, so just log.
          * Non-admin + good → continue normally if symlink probe passes
                               AND aria2c is available (via PATH/winget).
          * Non-admin + bad  → tell the user exactly what to do and
                               offer a (slow) fallback choice.

        Returns True if the install can proceed, False if the user must
        re-launch (we tell them how).
        """
        self.log("  -- Checking your system -------------------")
        self.log("")

        # ── 1. Admin path: everything auto, no prompts ────────────────
        if self.admin:
            self.log("  > Running as admin -- auto-installing missing system tools.")
            if not self._ensure_aria2c():
                self.log("  ~ aria2c could not be installed; will use curl/urllib"
                         " (slow but works).")
            # 7-Zip is checked/installed/verified via Chocolatey here so
            # the post-install patching step (HED remap + optional
            # transfer-archive packaging) doesn't trip later.
            if not self._ensure_7z():
                self.log("  ~ 7-Zip not available; transfer-archive packaging"
                         " will be skipped.")
            self.log("  + Symlinks: admin can always create them.")
            self.log("")
            return True

        # ── 2. Non-admin path: probe + (maybe) prompt ─────────────────
        # Symlink probe first — this is the hard blocker on Windows.
        if os.name == "nt":
            if not can_create_symlinks():
                self.log("")
                self.log("  xxx  SYMLINK PRIVILEGE MISSING  xxx")
                self.log("")
                self.log("  This Windows account cannot create symbolic links")
                self.log("  (Win32 error 1314 / SeCreateSymbolicLinkPrivilege).")
                self.log("")
                self.log("  huggingface_hub stores models as 'snapshots' that link")
                self.log("  back to blob files. Without symlinks a ~3 GB download")
                self.log("  can succeed for an hour and fail at the very end on a")
                self.log("  tiny config-file link.")
                self.log("")
                self.log("  Fix ONE of the following, then re-run installer.bat:")
                self.log("")
                self.log("    A. RECOMMENDED: right-click installer.bat -> Run as admin")
                self.log("       (admin also auto-installs / verifies 7-Zip via Chocolatey).")
                self.log("    B. Enable Developer Mode (no admin needed at run time):")
                self.log("       Settings > Privacy & security > For developers >")
                self.log("       turn on \"Developer Mode\", reboot, re-run.")
                self.log("")
                self.log("  Aborting BEFORE any large download (so a re-run resumes).")
                removed = cleanup_orphan_partials([DOWNLOAD_DIR, HF_CACHE])
                if removed:
                    self.log(f"  (Cleaned {removed} orphan .part / .incomplete files.)")
                return False
            self.log("  + Symlink test passed (Developer Mode is on).")

        # aria2c — skip entirely if we already adopted a local transfer
        # archive in run(). Nothing to download in that case.
        if getattr(self, "from_archive", False):
            self.log("  + Skipping aria2c check -- local transfer archive in use.")
            self.log("")
            return True

        # aria2c — try winget if present, else prompt
        if find_aria2c():
            existing = find_aria2c()
            self.log(f"  + aria2c found: {existing}")
            self.dl.aria2_available = True
            d = str(Path(existing).parent)
            if d not in os.environ.get("PATH", ""):
                os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
        else:
            # Try winget (often works without admin via UAC)
            if which("winget"):
                self.log("  ⋯ Trying winget install aria2.aria2 ...")
                if self.dl.install_tool_winget("aria2c", "aria2.aria2"):
                    p = find_aria2c()
                    if p:
                        self.log(f"  + aria2c installed: {p}")
                        self.dl.aria2_available = True
                        d = str(Path(p).parent)
                        if d not in os.environ.get("PATH", ""):
                            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")

        if not self.dl.aria2_available:
            # Last resort: prompt the user
            self.log("")
            self.log("  !!! aria2c NOT FOUND !!!")
            self.log("")
            self.log("  Without aria2c downloads use curl/urllib --")
            self.log("  ~5-10x slower for ~4 GB of models, no resume support.")
            self.log("")
            self.log("  Choices:")
            self.log("    1. Abort, install aria2 first (one of):")
            self.log("         winget install aria2.aria2")
            self.log("         (or)  https://github.com/aria2/aria2/releases")
            self.log("       then re-run installer.bat. RECOMMENDED.")
            self.log("    2. Continue with curl/urllib (slow + fragile)")
            self.log("")
            try:
                choice = input("    Choice [1]: ").strip() or "1"
            except EOFError:
                choice = "1"
            if choice != "2":
                self.log("")
                self.log("  Re-run as administrator. Exiting.")
                return False
            self.log("  ~ Proceeding without aria2c. You were warned.")

        self.log("")
        return True

    # ── main ─────────────────────────────────────────────────────────
    def run(self):
        self.install_start = time.time()
        self.detect_environment()
        self.select_device()

        # v4.1.6: BEFORE anything heavy, look for a local transfer archive.
        # If one is present and complete, we skip aria2c install AND the
        # 5 GB model download, going straight to populating the HF cache
        # from disk via `_populate_hf_cache_from_dir`.
        self.log("  ── Local transfer archive ─────────────────")
        self.log("")
        self.from_archive = self._adopt_local_transfer_archive()
        self.log("")

        self.install_system_deps()
        self.install_venv()
        # Pre-flight checks AFTER venv exists (so huggingface_hub install is
        # already done if we need it) but BEFORE we touch ~4 GB of downloads.
        if not self.preflight():
            self.log("  ==============================================")
            self.log("  PRE-FLIGHT FAILED -- install aborted "
                     "(no big downloads attempted).")
            self.log("  ==============================================")
            sys.exit(2)
        self.install_packages()
        if self.from_archive:
            self.log("  ── AI models ──────────────────────────────")
            self.log("  ✓ Already present from local transfer archive.")
            self.log("  ── Scoring weights ────────────────────────")
            self.log("  ✓ Already present from local transfer archive.")
            self.log("")
        else:
            self.download_models()
            self.download_extras()
        self.post_install_patches()
        self.write_receipt()
        self._print_final_banner()

    def _print_final_banner(self) -> None:
        """Final summary banner.

        Language brief: this is Batchline v4 talking to a working
        photographer, not a developer narrating his own installer.
        Keep messages concrete, no version self-references, no jargon
        ('HuggingFace', 'pip', 'subprocess'). Tell the user what
        happened and what to do next, in that order.
        """
        self.log("")
        self.log("  ==============================================")
        if self.errors:
            self.log(f"  Batchline v4 setup finished with "
                     f"{len(self.errors)} problem(s).")
            for e in self.errors:
                self.log(f"    - {e}")
        else:
            self.log("  Batchline v4 setup complete.")
        self.log("  ==============================================")
        self.log("")

        if not self.errors:
            self.log("")
            self.log("  +------------------------------------------+")
            self.log("  |   You're done. To start Batchline now:   |")
            self.log("  |                                          |")
            self.log("  |     Double-click   Batchline.bat         |")
            self.log("  |     (right here in this folder)          |")
            self.log("  |                                          |")
            self.log("  |   Or use the Start Menu shortcut         |")
            self.log("  |   named 'Batchline'.                     |")
            self.log("  +------------------------------------------+")
            self.log("")
            self.log(f"  Folder:        {SCRIPT_DIR}")
            self.log(f"  Setup notes:   {RECEIPT_PATH.name}")
            self.log(f"  (Historical:   receipt-*-*.md, install_manifest-*-*.json)")
            self.log("")
            self.log("  Command-line users:")
            self.log("    Batchline-CLI.bat <folder of RAWs>")
            self.log("")
            # Transfer-archive prompt only on a clean install. A
            # half-finished install would just propagate the same
            # missing-files problem to the next machine.
            self._offer_package_for_transfer()
            return

        # ── Failure mode: tell the user, in their own terms ─────────
        self.log("  What this means")
        self.log("  ---------------")
        pip_failed   = any(e.startswith("pip ")       for e in self.errors)
        hf_failed    = any(e.startswith("hf_model ")  for e in self.errors)
        extra_failed = any(e.startswith("extra ")     for e in self.errors)
        if pip_failed:
            self.log("    - Some core software components are missing.")
        if hf_failed:
            self.log("    - Some AI model files did not download.")
            self.log("      Affected: AI scoring, AI captioning, or AI edge maps.")
        if extra_failed:
            self.log("    - The aesthetic-scoring weights did not download.")
        self.log("")
        self.log("  Batchline v4 will still open, and the basic photo-import")
        self.log("  features (copy, checksum, preview, drive verification)")
        self.log("  work normally. AI features that depend on the missing")
        self.log("  files are turned off until setup finishes successfully.")
        self.log("")
        self.log("  What to do")
        self.log("  ----------")
        self.log("    Run installer.bat again. It will only retry the parts")
        self.log("    that failed, so it is much faster the second time.")
        self.log("    A poor or rate-limited connection is the usual cause;")
        self.log("    a wired connection or different network often fixes it.")
        self.log("")
        # Deliberately NO transfer-archive prompt on a failed install.


# ── CLI ─────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description=f"Batchline Installer v{INSTALLER_VERSION} (Windows)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
          Examples:
            py installer.py                 # full interactive install
            py installer.py --audit         # report only
            py installer.py --models        # HF models + extras only
            py installer.py --packages      # pip packages only
            py installer.py --no-shortcut   # skip Start-Menu shortcut
            py installer.py --reconfigure   # re-ask the CUDA/CPU question
            py installer.py --device cuda   # non-interactive CUDA install
            py installer.py --package       # zip an existing install for transfer
        """),
    )
    p.add_argument("--audit", action="store_true",
                   help="report only, don't install")
    p.add_argument("--models", action="store_true",
                   help="download HF models + extras only")
    p.add_argument("--packages", action="store_true",
                   help="install pip packages only")
    p.add_argument("--no-shortcut", action="store_true",
                   help="skip Start-Menu shortcut creation")
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto",
                   help="force device (default: auto-detect)")
    p.add_argument("--reconfigure", action="store_true",
                   help="ignore the saved venv/batchline_install.json and "
                        "re-prompt the CUDA/CPU question")
    p.add_argument("--package", action="store_true",
                   help="skip install; just package the existing install "
                        "into a 7z transfer archive and exit")
    args = p.parse_args()

    if args.package:
        # Standalone packaging mode — useful after a successful install
        # when the user later decides they want a portable copy.
        #
        # Sanity-check the on-disk install before packaging: refuse if
        # required HF models or model.pt aren't actually present. A user
        # who saw setup fail and then ran `installer.bat --package`
        # should hit this guard, not a 5-minute 7z compress that ships
        # a broken install to another PC.
        inst = Installer()
        inst.detect_environment()
        missing: List[str] = []
        for name, info in MANIFEST["hf_models"].items():
            cached = inst._check_hf_cached(info["model_id"], info["files"])
            if any(f not in cached for f in info["files"]):
                missing.append(f"{name}: {info['desc']}")
        for name, info in MANIFEST.get("extra_files", {}).items():
            if not Path(info["path"]).exists():
                missing.append(f"{name}: {info.get('desc', '')}")
        if missing:
            inst.log("")
            inst.log("  Cannot create a transfer copy: this install is incomplete.")
            inst.log("")
            for m in missing:
                inst.log(f"    - missing  {m}")
            inst.log("")
            inst.log("  Run installer.bat first to finish the setup, then")
            inst.log("  run  installer.bat --package  again.")
            inst.log("")
            sys.exit(1)
        inst._offer_package_for_transfer()
        return

    inst = Installer()
    inst.make_shortcut = not args.no_shortcut
    inst.reconfigure = bool(args.reconfigure)

    if args.audit:
        inst.detect_environment()
        print("  ── Audit ───────────────────────────────────")
        print()
        for name, info in MANIFEST["hf_models"].items():
            cached = inst._check_hf_cached(info["model_id"], info["files"])
            missing = [f for f in info["files"] if f not in cached]
            status = "✓" if not missing else f"✗ {len(missing)} missing"
            print(f"  {status} {name}: {info['desc']}")
            for f in missing:
                print(f"        missing: {f}")
        print()
        for name, info in MANIFEST.get("extra_files", {}).items():
            ok = Path(info["path"]).exists()
            print(f"  {'✓' if ok else '✗'} {name}: {info.get('desc', '')}")
        print()
        return

    def _apply_cli_device(force: bool) -> None:
        """Apply --device CLI override, or use saved choice if not forced."""
        if args.device != "auto":
            # Explicit CLI override — replace saved choice and persist.
            inst.gpu = GpuInfo()
            inst.gpu.kind = args.device
            inst.gpu.device_str = "cuda" if args.device == "cuda" else "cpu"
            inst.gpu.name = args.device.upper()
            if args.device == "cuda":
                inst.gpu.torch_index = "https://download.pytorch.org/whl/cu121"
            inst._apply_device_to_manifest()
            inst._save_device_choice()
            return
        # No CLI override → respect saved choice unless --reconfigure
        inst.select_device()

    if args.models:
        inst.install_start = time.time()
        inst.detect_environment()
        _apply_cli_device(force=False)
        inst.install_venv()
        inst.log("  ── Local transfer archive ─────────────────")
        inst.log("")
        inst.from_archive = inst._adopt_local_transfer_archive()
        inst.log("")
        if inst.from_archive:
            inst.log("  ── AI models / scoring weights ────────────")
            inst.log("  ✓ Already present from local transfer archive.")
            inst.log("")
        else:
            inst.download_models()
            inst.download_extras()
        inst.post_install_patches()
        inst.write_receipt()
        inst._print_final_banner()
        return

    if args.packages:
        inst.install_start = time.time()
        inst.detect_environment()
        _apply_cli_device(force=False)
        inst.install_system_deps()
        inst.install_venv()
        inst.install_packages()
        inst._print_final_banner()
        return

    # Full install. Honour --device cuda/cpu (skips the prompt) by
    # short-circuiting select_device() to the saved-choice path.
    if args.device != "auto":
        inst.install_start = time.time()
        inst.detect_environment()
        _apply_cli_device(force=False)
        # Same gate as Installer.run() — transfer-archive presence
        # decides whether aria2c is needed at all.
        inst.log("  ── Local transfer archive ─────────────────")
        inst.log("")
        inst.from_archive = inst._adopt_local_transfer_archive()
        inst.log("")
        inst.install_system_deps()
        inst.install_venv()
        if not inst.preflight():
            inst.log("  ==============================================")
            inst.log("  PRE-FLIGHT FAILED -- install aborted "
                     "(no big downloads attempted).")
            inst.log("  ==============================================")
            sys.exit(2)
        inst.install_packages()
        if inst.from_archive:
            inst.log("  ── AI models / scoring weights ────────────")
            inst.log("  ✓ Already present from local transfer archive.")
            inst.log("")
        else:
            inst.download_models()
            inst.download_extras()
        inst.post_install_patches()
        inst.write_receipt()
        inst._print_final_banner()
        return

    inst.run()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n  Interrupted.")
        sys.exit(130)
    except Exception as e:
        print(f"\n\n  FATAL: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
