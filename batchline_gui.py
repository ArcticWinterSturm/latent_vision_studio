#!/usr/bin/env python3
# =============================================================================
# batchline_gui.py — Batchline v4 Concurrent GUI (Linux-native)
# Part of the Batchline project
#
# Copyright (C) 2026  Batchline Contributors
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# =============================================================================
"""
batchline_gui.py — Tkinter graphical front-end for Batchline v4

Threading model
---------------
Main thread   : Tk event loop (widgets, canvas, log drain)
Worker thread : ConcurrentPipeline (producer + GPU worker + optional CPU)
I/O monitor   : LiveIOMonitor (drive telemetry polling)

All widget mutations happen on the main thread via root.after(0, ...).
Log lines are pushed through queue.Queue; _drain_log() polls every 100 ms.
"""
from __future__ import annotations

import os
import queue
import shutil
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

SCRIPT_DIR = Path(__file__).resolve().parent

# ════════════════════════════════════════════════════════════════════════════
# Graceful imports — warn if a sibling is missing
# ════════════════════════════════════════════════════════════════════════════
_HAVE_ORCHESTRATOR = False
_ORCH_ERR = ""
try:
    from orchestrator import run_batchline, BatchlineScheduler  # noqa: F401
    _HAVE_ORCHESTRATOR = True
except Exception as exc:
    _ORCH_ERR = str(exc)

_HAVE_LOCAL = False
_LOCAL_ERR = ""
try:
    from local_processor import (
        LocalProcessorEngine, ProcessorDB, SessionSummary,
        DEFAULT_DB_PATH, DEFAULT_PREVIEW_ROOT, MODEL_PT_PATH,
        DEFAULT_HASH_ALGO, DEFAULT_VERIFY_RATIO, HesitancyCleaner,
        DEFAULT_HESITANCY_PATH,
    )
    _HAVE_LOCAL = True
except Exception as exc:
    _LOCAL_ERR = str(exc)
    DEFAULT_DB_PATH = SCRIPT_DIR / "ingest.db"
    DEFAULT_PREVIEW_ROOT = SCRIPT_DIR / "previews"
    MODEL_PT_PATH = SCRIPT_DIR / "model.pt"
    DEFAULT_HASH_ALGO = "sha256"
    DEFAULT_VERIFY_RATIO = 0.15
    DEFAULT_HESITANCY_PATH = SCRIPT_DIR.parent / "hesitancy.txt"

_HAVE_AI = False
_AI_ERR = ""
try:
    from ai_process import (
        AIProcessorEngine, AIConfig, _pick_device,
        DEFAULT_SCORE_BATCH, DEFAULT_CAPTION_BATCH, DEFAULT_EDGE_BATCH,
    )
    _HAVE_AI = True
except Exception as exc:
    _AI_ERR = str(exc)
    DEFAULT_SCORE_BATCH = 32
    DEFAULT_CAPTION_BATCH = 8
    DEFAULT_EDGE_BATCH = 16
    def _pick_device(requested: str) -> str:
        return "cpu"

try:
    from hdd_diagnostics import DriveMonitor
    _HAVE_DIAG = True
except Exception:
    DriveMonitor = None  # type: ignore[assignment]
    _HAVE_DIAG = False

# ════════════════════════════════════════════════════════════════════════════
# VENV DETECTION
# ════════════════════════════════════════════════════════════════════════════
import sys as _sys
_VENV_DIR = SCRIPT_DIR / "venv"
# Windows: venv\Scripts\python.exe   Linux/macOS: venv/bin/python3
_VENV_PYTHON_CANDIDATES = (
    _VENV_DIR / "Scripts" / "python.exe",
    _VENV_DIR / "Scripts" / "pythonw.exe",
    _VENV_DIR / "bin" / "python3",
    _VENV_DIR / "bin" / "python",
)
_VENV_PYTHON = next((p for p in _VENV_PYTHON_CANDIDATES if p.exists()),
                    _VENV_PYTHON_CANDIDATES[0])
_IN_VENV = (
    hasattr(_sys, "real_prefix")
    or (hasattr(_sys, "base_prefix") and _sys.base_prefix != _sys.prefix)
)


def _bl_this_python_has_cuda() -> bool:
    """True if the CURRENT interpreter's torch sees CUDA.

    Used to decide whether the 'running in base Python' venv nag is
    appropriate. When launched via Batchline-CUDA.bat we are deliberately
    running the SYSTEM Python (not the venv) precisely because it has the
    CUDA torch — in that case the nag is wrong and must be suppressed.
    """
    try:
        import torch  # noqa: F401
        return bool(torch.cuda.is_available())
    except Exception:
        return False


# Only nag about the venv when BOTH: we're not in the venv AND this Python
# can't actually do GPU work. If this interpreter already has CUDA torch
# (the Batchline-CUDA.bat path), staying out of the venv is intentional.
if (not _IN_VENV
        and any(p.exists() for p in _VENV_PYTHON_CANDIDATES)
        and not _bl_this_python_has_cuda()):
    print()
    print("=" * 60)
    print("  WARNING: Running in base Python, but a venv was detected.")
    print(f"  Venv:  {_VENV_DIR}")
    print(f"  Python: {_sys.executable}")
    print()
    print("  AI dependencies (torch, transformers, etc.) are installed")
    print("  in the venv, NOT in the base Python environment.")
    print()
    if os.name == "nt":
        print("  To fix, activate the venv and restart:")
        print(f"    {_VENV_DIR}\\Scripts\\activate.bat")
        print(f"    python batchline_gui.py")
    else:
        print("  To fix, activate the venv and restart:")
        print(f"    source {_VENV_DIR}/bin/activate")
        print(f"    python3 batchline_gui.py")
    print("=" * 60)
    print()

# ════════════════════════════════════════════════════════════════════════════
# SYSTEM-CUDA ESCAPE PROBE  (Windows-focused, harmless elsewhere)
#
# Our installer ships CPU-only torch in the venv because:
#   * we can't ship CUDA wheels for every user's GPU / driver combo
#   * the venv has to install in <2 minutes on a stock Win11 box
#
# But users with an NVIDIA card often ALREADY have system Python set
# up with a CUDA-enabled torch (ComfyUI / A1111 / Auto1111 installers
# do this routinely). When that's true, the right answer is to relaunch
# Batchline under the system Python so it can use the GPU — running
# Florence-2 + CLIP on CPU is genuinely unusable for any non-trivial
# session (the user's 492-file run took 534.9s on CPU just for scoring).
#
# This probe runs once at import:
#   1. Ask the current (venv) Python: does YOUR torch see CUDA?  (If
#      yes, do nothing — we're already optimal.)
#   2. If no, find candidate system Pythons (py launcher, PATH python,
#      common install dirs).
#   3. For each candidate, run a 3-second subprocess that imports torch
#      and reports torch.cuda.is_available(). First match wins.
#   4. If any candidate has CUDA torch, set a module-global so the GUI
#      can surface a one-line yellow banner: "[cuda] system Python at
#      X has CUDA — run: X batchline_gui.py".
#
# We intentionally do NOT auto-relaunch. The user might have reasons
# to stay in the venv (deterministic deps, etc). They opt in by
# running the suggested command, or by double-clicking the
# Batchline-CUDA.bat that gets written next to the script the first
# time a CUDA system Python is detected.
# ════════════════════════════════════════════════════════════════════════════

_SYSTEM_CUDA_PYTHON: Optional[str] = None
_SYSTEM_CUDA_INFO: str = ""


def _bl_win_flags() -> Dict[str, Any]:
    """CREATE_NO_WINDOW so probe subprocesses don't flash CMD windows."""
    if os.name != "nt":
        return {}
    return {"creationflags": 0x08000000}


def _bl_torch_has_cuda_in_this_process() -> bool:
    try:
        import torch  # noqa: F401
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _bl_probe_python_for_cuda(py_exe: str) -> Tuple[bool, str]:
    """Run `py_exe -c '<probe>'` to see if its torch has CUDA. Returns
    (has_cuda, info_string). info_string is empty on failure."""
    probe_src = (
        "import sys\n"
        "try:\n"
        "  import torch\n"
        "  ok = torch.cuda.is_available()\n"
        "  name = torch.cuda.get_device_name(0) if ok else ''\n"
        "  ver = getattr(torch.version, 'cuda', '') or ''\n"
        "  print('CUDA:%s|%s|%s' % (str(ok), ver, name))\n"
        "except Exception as e:\n"
        "  print('CUDA:False||no-torch:' + type(e).__name__)\n"
    )
    try:
        import subprocess as _sp
        r = _sp.run(
            [py_exe, "-c", probe_src],
            capture_output=True, text=True, timeout=8,
            **_bl_win_flags(),
        )
        out = (r.stdout or "").strip().splitlines()
        for line in out:
            if line.startswith("CUDA:"):
                _, _, payload = line.partition("CUDA:")
                ok_s, ver, name = (payload.split("|", 2) + ["", ""])[:3]
                ok = ok_s.strip().lower() == "true"
                return (ok, f"CUDA {ver or '?'}  {name}".strip())
    except Exception:
        pass
    return (False, "")


def _bl_candidate_system_pythons() -> List[str]:
    """Find plausible non-venv Python interpreters to probe.

    Windows: try the `py` launcher (`py -3`) and common install paths.
    POSIX:   the user's PATH `python3` / `python` (skipped if it IS the
             venv interpreter — the venv detection above handles that
             case separately).
    """
    cands: List[str] = []
    if os.name == "nt":
        # py launcher resolves to whatever's registered as latest.
        if shutil.which("py"):
            cands.append("py")
        # Plain python.exe on PATH (often the system one for users
        # who installed Python before our venv).
        sys_py = shutil.which("python")
        if sys_py and Path(sys_py).resolve() != Path(_sys.executable).resolve():
            cands.append(sys_py)
        # Common stock-install locations
        for d in (r"C:\Python314", r"C:\Python313", r"C:\Python312",
                  r"C:\Python311", r"C:\Python310"):
            exe = Path(d) / "python.exe"
            if exe.exists():
                cands.append(str(exe))
        # User-local installs
        local_appdata = os.environ.get("LOCALAPPDATA", "")
        if local_appdata:
            base = Path(local_appdata) / "Programs" / "Python"
            if base.exists():
                for sub in base.iterdir():
                    exe = sub / "python.exe"
                    if exe.exists():
                        cands.append(str(exe))
    else:
        for name in ("python3", "python"):
            p = shutil.which(name)
            if p and Path(p).resolve() != Path(_sys.executable).resolve():
                cands.append(p)
    # De-dupe while preserving order
    seen = set()
    uniq: List[str] = []
    for c in cands:
        try:
            key = str(Path(c).resolve())
        except Exception:
            key = c
        if key not in seen:
            seen.add(key)
            uniq.append(c)
    return uniq


def _bl_detect_system_cuda() -> None:
    """Populate _SYSTEM_CUDA_PYTHON if a non-venv Python with CUDA torch
    exists. Called once at module import."""
    global _SYSTEM_CUDA_PYTHON, _SYSTEM_CUDA_INFO
    # If our own torch already has CUDA, no escape needed.
    if _bl_torch_has_cuda_in_this_process():
        return
    for cand in _bl_candidate_system_pythons():
        ok, info = _bl_probe_python_for_cuda(cand)
        if ok:
            _SYSTEM_CUDA_PYTHON = cand
            _SYSTEM_CUDA_INFO = info
            return


def _write_cuda_launcher() -> Optional[Path]:
    """Write a robust Batchline-CUDA.bat next to the script.

    Called lazily when the GUI displays the CUDA banner, NOT at import.
    The .bat includes existence checks and a CPU fallback so the user
    doesn't end up with a broken double-click launcher if the system
    Python is later moved, uninstalled, or loses its CUDA torch.
    """
    if not _SYSTEM_CUDA_PYTHON or os.name != "nt":
        return None

    bat = SCRIPT_DIR / "Batchline-CUDA.bat"
    system_py = _SYSTEM_CUDA_PYTHON

    content = (
        "@echo off\r\n"
        "setlocal EnableExtensions\r\n"
        "title Batchline v4 -- CUDA Mode\r\n"
        'cd /d "%~dp0"\r\n'
        "\r\n"
        "REM Verify system Python exists\r\n"
        f'if not exist "{system_py}" (\r\n'
        "    echo CUDA Python not found.\r\n"
        "    echo Falling back to CPU mode...\r\n"
        "    call Batchline.bat\r\n"
        "    exit /b\r\n"
        ")\r\n"
        "\r\n"
        'if not exist "batchline_gui.py" (\r\n'
        "    echo batchline_gui.py not found.\r\n"
        "    pause\r\n"
        "    exit /b 1\r\n"
        ")\r\n"
        "\r\n"
        f'"{system_py}" batchline_gui.py %*\r\n'
        "if %ERRORLEVEL% neq 0 (\r\n"
        "    echo CUDA launch failed (exit code %ERRORLEVEL%).\r\n"
        "    echo Falling back to CPU mode...\r\n"
        "    pause\r\n"
        "    call Batchline.bat\r\n"
        ")\r\n"
        "exit /b %ERRORLEVEL%\r\n"
    )

    try:
        bat.write_text(content, encoding="utf-8")
        return bat
    except Exception:
        return None


try:
    _bl_detect_system_cuda()
except Exception:
    # Probing must never block GUI startup — silently give up.
    pass


# ════════════════════════════════════════════════════════════════════════════
# THEME & CONSTANTS
# ════════════════════════════════════════════════════════════════════════════
SIBLINGS = ["orchestrator.py", "local_adapter.py", "local_processor.py",
            "ai_process.py", "flop_eval.py", "hdd_diagnostics.py"]
SIBLINGS_OPTIONAL = ["hesitancy_parser.py"]

C: Dict[str, str] = {
    "bg":      "#1e1e1e",
    "panel":   "#252526",
    "border":  "#3e3e42",
    "fg":      "#d4d4d4",
    "fg_dim":  "#888888",
    "accent":  "#569cd6",
    "ok":      "#4ec9b0",
    "ok_alt":  "#85e3b2",
    "err":     "#f44747",
    "warn":    "#dcdcaa",
    "pending": "#444444",
    "entry":   "#3c3c3c",
    "gpu":     "#c586c0",
    "cpu":     "#ce9178",
    "queue":   "#9cdcfe",
    "ingest":  "#7fc7ff",   # light blue — ingest progress
    "score":   "#2f7fd6",   # blue — scorer progress (chases ingest)
}

PHASE_ALL = ["scan", "ingest", "captioning", "scoring", "edge_maps"]
PHASE_LABELS = {
    "scan": "Scan", "ingest": "Ingest",
    "captioning": "GPU · Caption", "scoring": "CPU · Score", "edge_maps": "HED",
}
# Short progress-bar phase names (user-facing). edge_maps → HED everywhere.
PHASE_BAR_NAME = {
    "scan": "scan", "ingest": "ingest", "captioning": "captioning",
    "scoring": "scoring", "edge_maps": "HED",
}

_DOT_R = 8
_DOT_SPACING = 96


# ════════════════════════════════════════════════════════════════════════════
# SESSION PICKER (session picker, legacy — merged from processor_gui)
# ════════════════════════════════════════════════════════════════════════════
class SessionPickerDialog(tk.Toplevel):
    def __init__(self, parent: tk.Tk, sessions: List[dict]) -> None:
        super().__init__(parent)
        self.title("Resume Session — Batchline v4")
        self.configure(bg=C["bg"])
        self.minsize(720, 280)
        self.resizable(True, True)
        self.grab_set()
        self.transient(parent)
        self.result: Optional[int] = None
        self._build(sessions)
        self.update_idletasks()
        x = parent.winfo_rootx() + 40
        y = parent.winfo_rooty() + 40
        self.geometry(f"+{x}+{y}")
        self.bind("<Escape>", lambda _: self.destroy())

    def _build(self, sessions: List[dict]) -> None:
        tk.Label(self,
                 text=f"  {len(sessions)} session(s) with pending work:",
                 bg=C["bg"], fg=C["fg_dim"], font=("Sans", 9),
                 anchor="w", padx=4, pady=6).pack(fill="x")

        tf = tk.Frame(self, bg=C["bg"])
        tf.pack(fill="both", expand=True, padx=8, pady=(0, 4))

        cols = ("id", "name", "source", "files", "prev", "pending", "ai", "status")
        hdrs = ("#", "Name", "Source", "Files", "Prev", "Pending AI", "AI", "Status")
        widths = (36, 140, 220, 48, 48, 78, 70, 72)

        self._tree = ttk.Treeview(tf, columns=cols, show="headings",
                                   selectmode="browse")
        for col, hdr, w in zip(cols, hdrs, widths):
            self._tree.heading(col, text=hdr, anchor="w")
            self._tree.column(col, width=w, minwidth=w, stretch=(col == "source"))

        sb = ttk.Scrollbar(tf, orient="vertical", command=self._tree.yview)
        self._tree.configure(yscrollcommand=sb.set)
        self._tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        for s in sessions:
            src = s.get("source", "")
            if len(src) > 38:
                src = "…" + src[-35:]
            p = s.get("previews", 0)
            sc = s.get("scored", 0)
            cap = s.get("captioned", 0)
            edg = s.get("edge_mapped", 0)
            pending = (p - sc) + (p - cap) + (p - edg)
            self._tree.insert("", "end", values=(
                s.get("session_id", ""), s.get("name", ""), src,
                s.get("files", 0), p, pending,
                s.get("ai_status", "—"), s.get("status", "")))

        self._tree.bind("<Double-1>", lambda _: self._on_resume())

        children = self._tree.get_children()
        if children:
            self._tree.selection_set(children[0])
            self._tree.focus(children[0])
            if len(children) == 1:
                self._tree.after(100, self._on_resume)

        bf = tk.Frame(self, bg=C["bg"])
        bf.pack(fill="x", padx=8, pady=8)
        self._btn(bf, "↩  Resume Selected", self._on_resume,
                  C["accent"], "white").pack(side="left", padx=(0, 6))
        self._btn(bf, "+  Start Fresh", self._on_fresh,
                  C["panel"], C["fg"]).pack(side="left")
        self._btn(bf, "Close", self.destroy,
                  C["panel"], C["fg_dim"]).pack(side="right")

    def _btn(self, parent, text, cmd, bg, fg):
        return tk.Button(parent, text=text, command=cmd, bg=bg, fg=fg,
                         relief="flat", padx=10, pady=4,
                         activebackground=C["border"],
                         activeforeground=C["fg"])

    def _selected_sid(self) -> Optional[int]:
        sel = self._tree.selection()
        if not sel:
            return None
        return int(self._tree.item(sel[0])["values"][0])

    def _on_resume(self) -> None:
        sid = self._selected_sid()
        if sid is None:
            messagebox.showwarning("No selection", "Select a session.",
                                   parent=self)
            return
        self.result = sid
        self.destroy()

    def _on_fresh(self) -> None:
        self.result = -1
        self.destroy()


# ════════════════════════════════════════════════════════════════════════════
# ENGINE HOLDER
# ════════════════════════════════════════════════════════════════════════════
class _EngineHolder:
    def __init__(self) -> None:
        self._engine: Optional[Any] = None
        self._lock = threading.Lock()

    def set(self, engine: Any) -> None:
        with self._lock:
            self._engine = engine

    def clear(self) -> None:
        with self._lock:
            self._engine = None

    def pause(self) -> None:
        with self._lock:
            if self._engine is not None:
                self._engine.pause()

    def resume(self) -> None:
        with self._lock:
            if self._engine is not None:
                self._engine.resume()

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._engine.is_paused if self._engine else False


# ════════════════════════════════════════════════════════════════════════════
# SMALL WIDGET TOOLKIT  (v4.1.8 QoL)
# ════════════════════════════════════════════════════════════════════════════
class Tooltip:
    """Lightweight hover tooltip for any Tk widget.

    `text` may be a string OR a zero-arg callable returning a string, so
    the tooltip can show live values (e.g. a phase's start/finish time).
    """

    def __init__(self, widget: tk.Widget, text) -> None:
        self.widget = widget
        self.text = text
        self._tip: Optional[tk.Toplevel] = None
        widget.bind("<Enter>", self._show, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def _resolve(self) -> str:
        try:
            return self.text() if callable(self.text) else str(self.text)
        except Exception:
            return ""

    def _show(self, _e=None) -> None:
        if self._tip is not None:
            return
        msg = self._resolve()
        if not msg:
            return
        x = self.widget.winfo_rootx() + 12
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
        self._tip = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")
        tk.Label(tw, text=msg, bg="#2d2d30", fg="#d4d4d4",
                 font=("Sans", 8), justify="left",
                 highlightbackground="#3e3e42", highlightthickness=1,
                 padx=8, pady=5).pack()

    def _hide(self, _e=None) -> None:
        if self._tip is not None:
            try:
                self._tip.destroy()
            except Exception:
                pass
            self._tip = None


class ToggleSwitch(tk.Canvas):
    """Apple-style sliding on/off switch backed by a tk.BooleanVar.

    Two labelled positions (off_text / on_text) so it can express a
    binary CHOICE (e.g. eager ↔ sdpa) as well as plain on/off.
    `on_var` is a StringVar set to off_value / on_value.
    """

    def __init__(self, parent, variable: tk.StringVar,
                 off_value: str, on_value: str,
                 off_text: str = "", on_text: str = "",
                 width: int = 88, height: int = 24,
                 command: Optional[Callable[[], None]] = None) -> None:
        super().__init__(parent, width=width, height=height,
                         bg=C["bg"], highlightthickness=0, cursor="hand2")
        self._var = variable
        self._off_value = off_value
        self._on_value = on_value
        self._off_text = off_text or off_value
        self._on_text = on_text or on_value
        # NOTE: tkinter.BaseWidget reserves self._w and self._h for the
        # widget's internal Tk pathname. Do NOT shadow them — use distinct
        # names or every later Tk call (e.g. self.delete) breaks with
        # "invalid command name <int>".
        self._sw = width
        self._sh = height
        self._command = command
        self._enabled = True
        self.bind("<Button-1>", self._on_click)
        self._draw()

    def _is_on(self) -> bool:
        return self._var.get() == self._on_value

    def _on_click(self, _e=None) -> None:
        if not self._enabled:
            return
        self._var.set(self._off_value if self._is_on() else self._on_value)
        self._draw()
        if self._command:
            try:
                self._command()
            except Exception:
                pass

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled
        self.configure(cursor="hand2" if enabled else "arrow")
        self._draw()

    def _draw(self) -> None:
        self.delete("all")
        on = self._is_on()
        h = self._sh
        r = h / 2
        track = (C["accent"] if on else C["border"])
        if not self._enabled:
            track = C["panel"]
        # Rounded track (two arcs + a rectangle).
        self.create_oval(0, 0, h, h, fill=track, outline="")
        self.create_oval(self._sw - h, 0, self._sw, h, fill=track, outline="")
        self.create_rectangle(r, 0, self._sw - r, h, fill=track, outline="")
        # Label inside the track, on the empty side.
        txt = self._on_text if on else self._off_text
        if on:
            self.create_text(r + 4, h / 2, text=txt, anchor="w",
                             fill="#ffffff", font=("Sans", 8, "bold"))
        else:
            self.create_text(self._sw - r - 4, h / 2, text=txt, anchor="e",
                             fill=C["fg"], font=("Sans", 8, "bold"))
        # Knob.
        knob_x = (self._sw - h) if on else 0
        kb = 3
        self.create_oval(knob_x + kb, kb, knob_x + h - kb, h - kb,
                         fill="#ffffff" if self._enabled else "#777777",
                         outline="")


class DualProgressBar(tk.Canvas):
    """Bidirectional progress bar that encodes pipeline topology.

    Two independent fills over the SAME roster:
      • LEFT  fill (blue)   → GPU phase (captioning) advancing left→right
      • RIGHT fill (yellow) → CPU phase (edge maps) advancing right→left

    They are NOT synced; they advance at their own throughput and meet
    somewhere off-centre. The meeting point is itself a live diagnostic:
    a green seam near the RIGHT means HED is outrunning Florence; near
    the LEFT means Florence is the bottleneck (the expected case).

    For non-concurrent stages, call set_single(frac) and only the blue
    left fill is used (classic progress bar).
    """

    def __init__(self, parent, height: int = 16) -> None:
        super().__init__(parent, height=height, bg=C["panel"],
                         highlightthickness=0, bd=0)
        self._bh = height
        self._left = 0.0          # 0..1  GPU / captioning
        self._right = 0.0         # 0..1  CPU / edge maps
        self._dual = False        # True when both fills are live
        self._mode = "single"     # "single" | "dual" | "chase"
        self._left_label = ""
        self._right_label = ""
        # chase mode (ingest light-blue behind, scorer blue catching up)
        self._back = 0.0          # ingest fraction (light blue)
        self._front = 0.0         # scorer fraction (blue, chases back)
        self._chase_label = ""
        self.bind("<Configure>", lambda _e: self._draw())

    # ── public API ────────────────────────────────────────────────────
    def set_single(self, frac: float, label: str = "") -> None:
        self._mode = "single"
        self._dual = False
        self._left = max(0.0, min(1.0, frac))
        self._right = 0.0
        self._left_label = label
        self._draw()

    def set_dual(self, left_frac: float, right_frac: float,
                 left_label: str = "", right_label: str = "") -> None:
        self._mode = "dual"
        self._dual = True
        self._left = max(0.0, min(1.0, left_frac))
        self._right = max(0.0, min(1.0, right_frac))
        self._left_label = left_label
        self._right_label = right_label
        self._draw()

    def set_chase(self, back_frac: float, front_frac: float,
                  label: str = "") -> None:
        """Ingest∥Scorer view: `back` (light blue) is ingest, `front`
        (blue) is the scorer chasing it. Both fill left→right; the scorer
        starts later (~20%) and races up to the ingest head. Both → 100%."""
        self._mode = "chase"
        self._dual = False
        self._back = max(0.0, min(1.0, back_frac))
        self._front = max(0.0, min(1.0, front_frac))
        self._chase_label = label
        self._draw()

    def reset(self) -> None:
        self._mode = "single"
        self._dual = False
        self._left = self._right = 0.0
        self._back = self._front = 0.0
        self._left_label = self._right_label = self._chase_label = ""
        self._draw()

    # ── rendering ─────────────────────────────────────────────────────
    def _draw(self) -> None:
        self.delete("all")
        w = self.winfo_width() or self.winfo_reqwidth() or 600
        h = self._bh
        # Trough.
        self.create_rectangle(0, 0, w, h, fill=C["panel"], outline="")

        if self._mode == "chase":
            # Light-blue ingest fill behind, blue scorer fill on top.
            back_px = int(w * self._back)
            front_px = int(w * self._front)
            if back_px > 0:
                self.create_rectangle(0, 0, back_px, h,
                                      fill=C["ingest"], outline="")
            if front_px > 0:
                self.create_rectangle(0, 0, front_px, h,
                                      fill=C["score"], outline="")
            if self._chase_label:
                self.create_text(w / 2, h / 2, text=self._chase_label,
                                 fill="#ffffff", font=("Sans", 7, "bold"))
            return

        left_px = int(w * self._left)
        if self._dual:
            right_px = int(w * self._right)
            # Blue from left.
            if left_px > 0:
                self.create_rectangle(0, 0, left_px, h,
                                      fill=C["gpu"], outline="")
            # Yellow from right.
            if right_px > 0:
                self.create_rectangle(w - right_px, 0, w, h,
                                      fill=C["warn"], outline="")
            # Green seam where they meet / overlap boundary.
            seam = None
            if left_px + right_px >= w:
                # They've met (or overlapped) — seam at the left edge.
                seam = left_px
            elif left_px > 0 or right_px > 0:
                # Gap between them: mark the leading edges with thin seams.
                pass
            if seam is not None:
                sx = max(2, min(w - 2, seam))
                self.create_rectangle(sx - 2, 0, sx + 2, h,
                                      fill=C["ok"], outline="")
            # Tiny % captions at each end.
            if self._left_label:
                self.create_text(4, h / 2, anchor="w", text=self._left_label,
                                 fill="#ffffff", font=("Sans", 7, "bold"))
            if self._right_label:
                self.create_text(w - 4, h / 2, anchor="e",
                                 text=self._right_label,
                                 fill="#000000", font=("Sans", 7, "bold"))
        else:
            if left_px > 0:
                self.create_rectangle(0, 0, left_px, h,
                                      fill=C["accent"], outline="")
            if self._left_label:
                self.create_text(w / 2, h / 2, text=self._left_label,
                                 fill=C["fg"], font=("Sans", 7, "bold"))


# ════════════════════════════════════════════════════════════════════════════
# MAIN WINDOW
# ════════════════════════════════════════════════════════════════════════════
class BatchlineGUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("Batchline v4 — Concurrent RAW Pipeline")
        root.configure(bg=C["bg"])
        root.minsize(960, 680)

        self._source_var = tk.StringVar()
        self._status_var = tk.StringVar(value="Ready.")
        self._elapsed_var = tk.StringVar(value="")
        self._device_var = tk.StringVar(value="auto")
        self._attn_var = tk.StringVar(value="eager")
        self._skip_score = tk.BooleanVar(value=False)
        self._skip_caption = tk.BooleanVar(value=False)
        self._skip_edge = tk.BooleanVar(value=False)
        self._batch_mode = tk.BooleanVar(value=True)
        self._eject_when_done = tk.BooleanVar(value=False)
        self._force_fp32_var = tk.BooleanVar(value=False)
        self._creativity_var = tk.IntVar(value=1)
        self._last_logged_creativity = 1

        # ── QoL state (v4.1.8) ────────────────────────────────────────
        # Human-readable stage shown in the status bar instead of a
        # permanent "Calibrating hardware…".  Updated from log heuristics.
        self._stage_var = tk.StringVar(value="Ready.")
        # Ordered checkpoint log: list of (label, monotonic_ts, wall_str).
        # Drives the unfolding clock popover.
        self._checkpoints: List[Tuple[str, float, str]] = []
        self._checkpoint_seen: set = set()      # de-dupe stage names
        self._clock_popover: Optional[tk.Toplevel] = None
        # Per-phase start/end monotonic timestamps for dot hover tooltips.
        self._phase_started: Dict[str, float] = {}
        self._phase_ended: Dict[str, float] = {}
        self._scheduled_ai_order: List[str] = ["scoring", "captioning", "edge_maps"]
        # ETA bookkeeping (best-effort, deliberately rough).
        self._eta_total: int = 0
        self._eta_done: int = 0
        self._eta_phase: str = ""

        # Scorer log mode, toggled by clicking the green "scoring" ball.
        #   "^" = compact per-batch averages/deltas (default)
        #   "v" = verbose, every image's scores as they arrive
        # Affects NEW batches only; already-printed lines are untouched.
        self._score_log_mode = tk.StringVar(value="^")
        self._score_arrow_id: Optional[int] = None  # canvas text overlay
        # Caption-log toggle on the captioning ball: "^" = show cleaned
        # caption heads (with green diff) in the log; "·" = show nothing.
        self._caption_log_mode = tk.StringVar(value="^")
        self._caption_arrow_id: Optional[int] = None
        self._hidden_skip: set = set()              # phases whose skip tick is hidden

        self._log_queue: queue.Queue = queue.Queue()
        self._cancel = threading.Event()
        self._holder = _EngineHolder()
        self._running = False
        self._resume_sid: Optional[int] = None
        self._last_session_id: Optional[int] = None
        # Latched True once Florence-2 has begun loading in this app session.
        # The attn/FP32/device settings only take effect at model load, so once
        # the model is engaged (and after the run completes, while it may still
        # be resident) the hardware controls are locked. Editable only before
        # Florence has ever loaded.
        self._florence_engaged = False
        self._drive_monitor: Optional[Any] = None
        self._timer_running = False
        self._start_time = 0.0
        self._sd_mode_active = False
        self._hdd_dest_path: Optional[str] = None
        self._hdd_dest_monitor: Optional[Any] = None

        # Phase tracking
        self._phase_counts: Dict[str, int] = {p: 0 for p in PHASE_ALL}
        self._phase_totals: Dict[str, int] = {p: 0 for p in PHASE_ALL}
        self._dots: Dict[str, int] = {}
        self._dot_labels: Dict[str, int] = {}
        self._dot_canvas: Optional[tk.Canvas] = None
        self._dot_phase_by_id: Dict[int, str] = {}
        self._queue_lbl: Optional[tk.Label] = None
        self._phase_order_lbl: Optional[tk.Label] = None

        self._apply_style()
        self._update_ai_creativity()
        self._build_ui()
        self._drain_log()
        self._bind_keys()
        root.after(150, self._startup_check)
        root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ── style ──────────────────────────────────────────────────────────────
    def _apply_style(self) -> None:
        s = ttk.Style()
        try:
            s.theme_use("clam")
        except Exception:
            pass
        s.configure(".", background=C["bg"], foreground=C["fg"],
                    fieldbackground=C["entry"], borderwidth=0)
        s.configure("TFrame", background=C["bg"])
        s.configure("TLabel", background=C["bg"], foreground=C["fg"])
        s.configure("TCheckbutton", background=C["bg"], foreground=C["fg"])
        s.configure("TCombobox", fieldbackground=C["entry"],
                    background=C["entry"], foreground=C["fg"],
                    selectbackground=C["accent"])
        s.map("TCombobox", fieldbackground=[("disabled", C["panel"])],
              foreground=[("disabled", C["fg_dim"])])
        s.configure("TProgressbar", troughcolor=C["panel"],
                    background=C["accent"], borderwidth=0, relief="flat")
        s.configure("Treeview", background=C["panel"], foreground=C["fg"],
                    fieldbackground=C["panel"], rowheight=22)
        s.configure("Treeview.Heading", background=C["border"],
                    foreground=C["fg"], relief="flat")
        s.map("Treeview", background=[("selected", C["accent"])],
              foreground=[("selected", "#ffffff")])

    def _bind_keys(self) -> None:
        self.root.bind("<F5>", lambda _: self._start_run())
        self.root.bind("<F6>", lambda _: self._pause_resume())
        self.root.bind("<Escape>", lambda _: self._cancel_run())
        self.root.bind("<Control-o>", lambda _: self._pick_source())
        self.root.bind("<Control-l>", lambda _: self._export_log())

    # ── UI construction ────────────────────────────────────────────────────
    def _build_ui(self) -> None:
        self._build_header()
        self._build_drive_panel()
        self._build_source_row()
        self._build_controls_row()
        self._build_phase_strip()

        self._pbar = DualProgressBar(self.root, height=16)
        self._pbar.pack(fill="x", padx=8, pady=(2, 0))

        self._pbar_lbl = ttk.Label(self.root, text="",
                                    foreground=C["fg_dim"], font=("Sans", 8))
        self._pbar_lbl.pack(anchor="w", padx=8)

        # Persistent CUDA-escape banner (only shown when valid: a system
        # Python with CUDA torch exists but THIS run is on CPU). Stays
        # pinned above the log so it can't scroll away.
        self._cuda_banner = tk.Frame(self.root, bg=C["panel"],
                                     highlightbackground=C["warn"],
                                     highlightthickness=1)
        self._cuda_banner_lbl = tk.Label(
            self._cuda_banner, text="", bg=C["panel"], fg=C["warn"],
            font=("Sans", 8), justify="left", anchor="w", padx=10, pady=6)
        self._cuda_banner_lbl.pack(fill="x", side="left")
        # Not packed yet — _show_cuda_banner() reveals it when appropriate.

        self._build_log()

        tk.Frame(self.root, height=1, bg=C["border"]).pack(fill="x")
        sf = tk.Frame(self.root, bg=C["bg"])
        sf.pack(fill="x", padx=8, pady=2)
        self._statusbar_frame = sf
        ttk.Label(sf, textvariable=self._status_var,
                  foreground=C["fg_dim"], font=("Sans", 8)).pack(side="left")

        # Clickable clock — click to unfold a small elapsed/stage popover.
        self._clock_lbl = tk.Label(
            sf, textvariable=self._elapsed_var,
            bg=C["bg"], fg=C["accent"], font=("Monospace", 9),
            cursor="hand2")
        self._clock_lbl.pack(side="right")
        self._clock_lbl.bind("<Button-1>", lambda _e: self._toggle_clock_popover())

    def _build_header(self) -> None:
        h = tk.Frame(self.root, bg=C["panel"])
        h.pack(fill="x")
        tk.Label(h, text="Batchline v4 — Concurrent RAW Pipeline",
                 bg=C["panel"], fg=C["fg"], font=("Sans", 11, "bold"),
                 padx=12, pady=6).pack(side="left")

        sibling_mapping = {
            "orchestrator.py": "Orchestrator",
            "local_adapter.py": "Local Adapter",
            "local_processor.py": "Local Processor",
            "ai_process.py": "AI Process",
            "flop_eval.py": "Flop Eval",
            "hdd_diagnostics.py": "HDD Diagnostics",
            "hesitancy_parser.py": "Hesitancy Parser"
        }

        for name in SIBLINGS:
            if name == "local_processor.py":
                exists = (SCRIPT_DIR / "local_processor.py").exists() or (SCRIPT_DIR / "processor.py").exists()
            else:
                exists = (SCRIPT_DIR / name).exists()
            display_name = sibling_mapping.get(name, name)

            if exists:
                if name in ("flop_eval.py", "hdd_diagnostics.py"):
                    color = C.get("ok_alt", "#85e3b2")
                else:
                    color = C["ok"]
            else:
                color = C["err"]

            tk.Label(h, text=f"{'✓' if exists else '✗'} {display_name}",
                     bg=C["panel"], fg=color,
                     font=("Monospace", 8), padx=6).pack(side="left")

        for name in SIBLINGS_OPTIONAL:
            exists = (SCRIPT_DIR / name).exists()
            display_name = sibling_mapping.get(name, name)
            tk.Label(h, text=f"{'✓' if exists else '·'} {display_name}",
                     bg=C["panel"], fg=C["warn"] if exists else C["fg_dim"],
                     font=("Monospace", 8), padx=6).pack(side="left")

        if _HAVE_DIAG:
            # Live drive-health indicator. Green = healthy, red = a drive
            # failure/health alert has fired. Click jumps to the newest log
            # line so the alert detail is in view.
            self._diag_dot = tk.Label(
                h, text="⬤ diag", bg=C["panel"], fg=C["ok"],
                font=("Monospace", 8), padx=6, cursor="hand2")
            self._diag_dot.pack(side="right")
            self._diag_dot.bind("<Button-1>", lambda _e: self._jump_log_to_end())
            Tooltip(self._diag_dot,
                    "Drive health: green = OK, red = alert. Click to jump to "
                    "the latest log line.")

    # ── drive detection panel ──────────────────────────────────────────────
    def _build_drive_panel(self) -> None:
        outer = tk.Frame(self.root, bg=C["bg"])
        outer.pack(fill="x", padx=8, pady=(4, 2))

        header = tk.Frame(outer, bg=C["bg"])
        header.pack(fill="x")
        tk.Label(header, text="Drives", bg=C["bg"], fg=C["fg_dim"],
                 font=("Sans", 8)).pack(side="left")

        self._rescan_btn = tk.Button(
            header, text="⟳ Rescan", command=self._rescan_drives,
            bg=C["panel"], fg=C["fg_dim"], relief="flat",
            padx=6, pady=1, font=("Sans", 7),
            activebackground=C["border"], activeforeground=C["fg"])
        self._rescan_btn.pack(side="right")

        # Benchmark the source drive (read-throughput sample) on demand.
        self._bench_btn = tk.Button(
            header, text="⚡ Benchmark", command=self._run_benchmark,
            bg=C["panel"], fg=C["fg_dim"], relief="flat",
            padx=6, pady=1, font=("Sans", 7),
            activebackground=C["border"], activeforeground=C["fg"])
        self._bench_btn.pack(side="right", padx=(0, 6))

        self._drive_panel = tk.Frame(outer, bg=C["panel"],
                                      highlightbackground=C["border"],
                                      highlightthickness=1)
        self._drive_panel.pack(fill="x", pady=(2, 0))

        self._no_drives_lbl = tk.Label(
            self._drive_panel,
            text="  No removable drives detected — insert SD card or connect drive",
            bg=C["panel"], fg=C["fg_dim"], font=("Sans", 8),
            anchor="w", padx=8, pady=6)
        self._no_drives_lbl.pack(fill="x")

    def _rescan_drives(self) -> None:
        self._log_append("[scan] Rescanning drives…", tag="dim")
        self.root.after(50, self._do_drive_scan)

    def _show_health_alert(self, text: str) -> None:
        """Drive failure: log it (always) and flip the header diag dot red so
        the alert is visible even if the log has scrolled past it."""
        # Drop in the log (red) so it is persistent and copyable.
        self._log_append("  ⚠ [DRIVE FAILURE] " + text, tag="err")
        dot = getattr(self, "_diag_dot", None)
        if dot is not None:
            try:
                dot.configure(fg=C["err"])
            except Exception:
                pass

    def _run_benchmark(self) -> None:
        """Run a one-shot read-throughput benchmark on the source drive."""
        if self._running:
            self._log_append("[bench] Can't benchmark during a run.",
                             tag="warn")
            return
        source = self._source_var.get().strip()
        if not source or not os.path.isdir(source):
            self._log_append("[bench] Set a valid Source folder first.",
                             tag="warn")
            return
        if not _HAVE_DIAG or DriveMonitor is None:
            self._log_append("[bench] hdd_diagnostics not available.",
                             tag="warn")
            return
        self._bench_btn.configure(state="disabled")
        self._log_append(f"[bench] Benchmarking {source} …", tag="dim")

        def _work() -> None:
            try:
                mon = DriveMonitor(log=self._on_log)
                try:
                    mon._drive_info = mon.classify_drive(source)
                except Exception:
                    pass
                mon.benchmark(source)
            except Exception as exc:
                self._on_log(f"[bench] error: {exc}", tag="err")
            finally:
                self.root.after(0, lambda: self._bench_btn.configure(
                    state="normal"))

        threading.Thread(target=_work, name="bl-benchmark",
                         daemon=True).start()

    def _do_drive_scan(self) -> None:
        drives = self._scan_external_drives()
        self._populate_drives(drives)
        if drives:
            labels = [d["label"] for d in drives]
            self._log_append(
                f"[scan] Found {len(drives)} drive(s): {', '.join(labels)}",
                tag="ok")
        else:
            self._log_append("[scan] No removable drives found", tag="dim")

    def _scan_external_drives(self) -> list:
        if not _HAVE_DIAG or DriveMonitor is None:
            return []
        if os.name == "nt":
            # Windows: enumerate drive letters and ask DriveMonitor to
            # classify each one. hdd_diagnostics.DriveMonitor was designed
            # for Linux /sys/block; on Windows it will return a best-effort
            # DriveInfo with most fields blank, which is fine for showing
            # the user a list. Real eject + SMART aren't supported here.
            return self._scan_windows_drives()
        drives = []
        mounts: list = []
        for base in ("/media", "/run/media"):
            if not os.path.isdir(base):
                continue
            try:
                for user_dir in os.listdir(base):
                    user_path = os.path.join(base, user_dir)
                    if not os.path.isdir(user_path):
                        continue
                    try:
                        for name in os.listdir(user_path):
                            mp = os.path.join(user_path, name)
                            if os.path.isdir(mp):
                                mounts.append((mp, name))
                    except PermissionError:
                        continue
            except PermissionError:
                continue

        if not mounts:
            return []

        root_dev = ""
        try:
            out = subprocess.check_output(
                ["findmnt", "-n", "-o", "SOURCE", "/"],
                text=True, timeout=3).strip()
            import re as _re
            m = _re.match(r"(/dev/(?:sd|hd|vd|nvme\d+n)\w+?)\d*$", out)
            if m:
                root_dev = m.group(1)
        except Exception:
            pass

        mon = DriveMonitor(log=lambda *a: None)
        seen_parents: dict = {}

        for mp, label in mounts:
            try:
                if not os.path.isdir(mp):
                    continue
                try:
                    os.stat(mp)
                except OSError:
                    continue
                info = mon.classify_drive(mp)
                if not info.device_path or not os.path.exists(info.device_path):
                    continue
                if root_dev and info.parent_device == root_dev:
                    continue
                if not info.is_sd_card and not info.is_removable:
                    if info.drive_type in ("SSD", "NVMe"):
                        continue
                    if info.rotational is False:
                        continue
                parent = info.parent_device
                if parent in seen_parents:
                    existing = seen_parents[parent]
                    if (len(label) < len(existing["label"])
                            and not label.startswith(("e", "c", "0", "1"))):
                        drives.remove(existing)
                    else:
                        continue
                emoji = "📷" if info.is_sd_card else "💽" if info.drive_type == "HDD" else "💾"
                cap_gb = (round(info.capacity_bytes / (1024**3), 1)
                          if info.capacity_bytes else 0)
                entry = {
                    "mount": mp, "label": label, "emoji": emoji,
                    "type": info.drive_type or "USB",
                    "size_gb": cap_gb, "fs": info.filesystem or "?",
                    "model": info.model_name or "",
                    "is_sd": info.is_sd_card,
                    "info": info, "monitor": mon,
                }
                drives.append(entry)
                seen_parents[parent] = entry
            except Exception:
                pass

        drives.sort(key=lambda d: (not d["is_sd"], d["label"]))
        return drives

    def _scan_windows_drives(self) -> list:
        """Best-effort Windows drive enumeration.

        Walks A:..Z:, skips the system drive (usually C:), and probes each
        remaining drive with DriveMonitor.classify_drive(). On stock Windows
        most of DriveInfo's Linux-specific fields (parent_device, /sys
        rotational, smart) will be blank — that's expected; the GUI only
        needs the mount-point and a label to be useful.
        """
        import string
        drives = []
        sys_drive = (os.environ.get("SystemDrive", "C:") or "C:").rstrip("\\/").upper()
        try:
            mon = DriveMonitor(log=lambda *a, **kw: None)
        except Exception as exc:
            self._log_append(f"[scan] DriveMonitor init failed: {exc}",
                             tag="warn")
            return []
        for letter in string.ascii_uppercase:
            mp = f"{letter}:\\"
            if not os.path.isdir(mp):
                continue
            if f"{letter}:" == sys_drive:
                continue
            try:
                info = mon.classify_drive(mp)
            except Exception:
                # Make a minimal info-like object so we still render the drive
                class _Stub:
                    parent_device = ""
                    drive_type = "USB"
                    is_sd_card = False
                    is_removable = True
                    filesystem = ""
                    model_name = ""
                    capacity_bytes = 0
                    rotational = None
                    mount_point = mp
                info = _Stub()
            try:
                cap_bytes = int(getattr(info, "capacity_bytes", 0) or 0)
            except Exception:
                cap_bytes = 0
            try:
                # Fallback to shutil for capacity if classify_drive didn't fill it
                if cap_bytes == 0:
                    import shutil as _sh
                    cap_bytes = _sh.disk_usage(mp).total
            except Exception:
                pass
            dtype = getattr(info, "drive_type", None) or "USB"
            is_sd = bool(getattr(info, "is_sd_card", False))
            emoji = "📷" if is_sd else "💽" if dtype == "HDD" else "💾"
            drives.append({
                "mount": mp,
                "label": f"{letter}:",
                "emoji": emoji,
                "type": dtype,
                "size_gb": round(cap_bytes / (1024 ** 3), 1) if cap_bytes else 0,
                "fs": getattr(info, "filesystem", "") or "?",
                "model": getattr(info, "model_name", "") or "",
                "is_sd": is_sd,
                "info": info,
                "monitor": mon,
            })
        drives.sort(key=lambda d: (not d["is_sd"], d["label"]))
        return drives

    def _populate_drives(self, drives: list) -> None:
        for widget in self._drive_panel.winfo_children():
            widget.destroy()
        if not drives:
            self._no_drives_lbl = tk.Label(
                self._drive_panel,
                text="  No removable drives detected — insert SD card or connect drive",
                bg=C["panel"], fg=C["fg_dim"], font=("Sans", 8),
                anchor="w", padx=8, pady=6)
            self._no_drives_lbl.pack(fill="x")
            return

        for drv in drives:
            row = tk.Frame(self._drive_panel, bg=C["panel"])
            row.pack(fill="x", padx=4, pady=2)
            emoji_fg = C["warn"] if drv["is_sd"] else C["fg_dim"]
            tk.Label(row, text=drv["emoji"], bg=C["panel"], fg=emoji_fg,
                     font=("Sans", 12)).pack(side="left", padx=(4, 2))
            display_label = drv["label"]
            if len(display_label) > 24:
                display_label = display_label[:21] + "…"
            tk.Label(row, text=display_label, bg=C["panel"], fg=C["fg"],
                     font=("Sans", 9, "bold")).pack(side="left")
            detail = f" ({drv['type']} · {drv['size_gb']:.0f}GB · {drv['fs']})"
            tk.Label(row, text=detail, bg=C["panel"], fg=C["fg_dim"],
                     font=("Sans", 8)).pack(side="left")
            if drv["model"]:
                model_short = drv["model"][:28]
                tk.Label(row, text=f"  [{model_short}]",
                         bg=C["panel"], fg=C["fg_dim"],
                         font=("Sans", 7)).pack(side="left", padx=(4, 0))
            _info = drv["info"]
            _mon = drv["monitor"]
            # Eject is disabled while a run is in flight — ejecting a drive
            # mid-ingest would pull files out from under the producer.
            tk.Button(
                row, text="Eject", font=("Sans", 8),
                command=lambda i=_info, m=_mon: self._eject_drive(i, m),
                bg=C["panel"], fg=C["err"], relief="flat",
                padx=4, pady=0,
                activebackground=C["border"], activeforeground=C["err"],
                state=("disabled" if self._running else "normal"),
            ).pack(side="right", padx=(2, 4))

    def _eject_drive(self, info, monitor) -> None:
        if self._running:
            self._log_append(
                "[eject] Refused — a run is in progress. Ejecting now would "
                "corrupt the ingest. Stop the run first.", tag="warn")
            return
        dev = info.parent_device
        if not dev:
            self._log_append("[eject] No device to eject", tag="warn")
            return
        label = info.model_name or dev
        if not messagebox.askyesno(
                "Eject Drive",
                f"Eject {label} ({dev})?\n\n"
                "Make sure no files are being accessed.",
                parent=self.root):
            return
        self._log_append(f"[eject] Ejecting {dev}…", tag="dim")
        monitor._drive_info = info
        ok = monitor.eject_drive()
        if ok:
            self._log_append(f"[eject] ✓ {label} ejected safely", tag="ok")
            src = self._source_var.get()
            if src and src.startswith(info.mount_point):
                self._source_var.set("")
                self._drive_lbl.configure(text="")
                self._drive_monitor = None
            # Only rescan on success — the drive is gone, so refresh the panel
            # to drop it.
            self.root.after(500, self._do_drive_scan)
        else:
            # Eject failed → the drive is still mounted and still in the panel.
            # Don't rescan: re-listing it reads like a phantom re-discovery and
            # adds nothing. Leave the existing row in place.
            self._log_append(
                f"[eject] ✗ Failed to eject {dev} — still mounted/in use. "
                "Close any open files and try again.", tag="err")

    def _build_source_row(self) -> None:
        f = tk.Frame(self.root, bg=C["bg"])
        f.pack(fill="x", padx=8, pady=(6, 2))
        ttk.Label(f, text="Source:").pack(side="left")
        self._source_entry = tk.Entry(
            f, textvariable=self._source_var, bg=C["entry"], fg=C["fg"],
            insertbackground=C["fg"], relief="flat", bd=4, width=55)
        self._source_entry.pack(side="left", padx=(4, 2), fill="x",
                                 expand=True)
        self._browse_btn = tk.Button(
            f, text="Browse…", command=self._pick_source, bg=C["panel"],
            fg=C["fg"], relief="flat", padx=8, pady=2,
            activebackground=C["border"], activeforeground=C["fg"])
        self._browse_btn.pack(side="left")
        self._drive_lbl = ttk.Label(f, text="", foreground=C["fg_dim"],
                                     font=("Sans", 8))
        self._drive_lbl.pack(side="left", padx=(10, 0))

    def _build_controls_row(self) -> None:
        f = tk.Frame(self.root, bg=C["bg"])
        f.pack(fill="x", padx=8, pady=(0, 4))

        def _btn(text, cmd, bg, fg, **kw):
            return tk.Button(f, text=text, command=cmd, bg=bg, fg=fg,
                             relief="flat", padx=10, pady=4,
                             activebackground=C["border"],
                             activeforeground=C["fg"], **kw)

        self._start_btn = _btn("▶  Start (F5)", self._start_run,
                               bg=C["ok"], fg="#000000",
                               font=("Sans", 9, "bold"))
        self._start_btn.pack(side="left", padx=(0, 4))

        self._pause_btn = _btn("⏸  Pause (F6)", self._pause_resume,
                               bg=C["panel"], fg=C["fg"])
        self._pause_btn.pack(side="left", padx=(0, 4))
        self._pause_btn.configure(state="disabled")

        self._cancel_btn = _btn("✕  Cancel", self._cancel_run,
                                bg=C["panel"], fg=C["err"])
        self._cancel_btn.pack(side="left", padx=(0, 16))
        self._cancel_btn.configure(state="disabled")

        # Hardware settings pop-open button
        self._hw_btn = tk.Button(
            f, text="⚙ Hardware", command=self._toggle_hardware_popover,
            bg=C["panel"], fg=C["fg"], relief="flat", padx=8, pady=3,
            activebackground=C["border"], activeforeground=C["fg"], cursor="hand2"
        )
        self._hw_btn.pack(side="left", padx=(0, 10))
        Tooltip(self._hw_btn, "Hardware settings (Device, Attention implementation, FP32).")

        # Creativity Settings (Mask icon) pop-open button
        self._creativity_btn = tk.Button(
            f, text="🎭 Creativity", command=self._toggle_creativity_popover,
            bg=C["panel"], fg=C["fg"], relief="flat", padx=8, pady=3,
            activebackground=C["border"], activeforeground=C["fg"], cursor="hand2"
        )
        self._creativity_btn.pack(side="left", padx=(0, 14))
        Tooltip(self._creativity_btn, "Dynamic AI captioning style / temperature presets.")

        self._skip_lbl = ttk.Label(f, text="Skip:")
        self._skip_lbl.pack(side="left", padx=(0, 2))
        # Keep references so a finished phase's tick can be hidden — no
        # point offering to skip a phase that's already complete.
        self._skip_cbs: Dict[str, Any] = {}
        self._skip_cbs["scoring"] = ttk.Checkbutton(
            f, text="Score", variable=self._skip_score)
        self._skip_cbs["scoring"].pack(side="left")
        self._skip_cbs["captioning"] = ttk.Checkbutton(
            f, text="Caption", variable=self._skip_caption)
        self._skip_cbs["captioning"].pack(side="left")
        self._skip_cbs["edge_maps"] = ttk.Checkbutton(
            f, text="HED", variable=self._skip_edge)
        self._skip_cbs["edge_maps"].pack(side="left")

        # Concurrent batch → small squarish 🔥 button. Hover explains it
        # in plain English (no jargon). Lit = on, dim = off.
        self._fire_btn = tk.Button(
            f, text="🔥", command=self._toggle_fire,
            relief="flat", bd=0, padx=8, pady=2,
            font=("Sans", 12),
            activebackground=C["border"], cursor="hand2")
        self._fire_btn.pack(side="left", padx=(16, 0))
        self._refresh_fire_btn()
        Tooltip(self._fire_btn, self._fire_tooltip_text)

        # Eject-when-done → clickable icon button.
        #   OFF: 🖴 (drive stays mounted)   ON: ⏏ (auto-eject when finished)
        self._eject_btn = tk.Button(
            f, command=self._toggle_eject,
            relief="flat", bd=0, padx=8, pady=2,
            font=("Sans", 12),
            activebackground=C["border"], cursor="hand2")
        self._eject_btn.pack(side="right", padx=(8, 0))
        self._refresh_eject_btn()
        Tooltip(self._eject_btn, self._eject_tooltip_text)

        if not _HAVE_AI:
            ttk.Label(f, text="  ⚠ ai_process unavailable",
                      foreground=C["warn"]).pack(side="left", padx=8)

    # ── fire (concurrent batch) button ─────────────────────────────────
    def _toggle_fire(self) -> None:
        self._batch_mode.set(not self._batch_mode.get())
        self._refresh_fire_btn()

    def _refresh_fire_btn(self) -> None:
        on = self._batch_mode.get()
        self._fire_btn.configure(
            bg=C["panel"] if not on else "#3a2a18",
            fg="#ff6a00" if on else C["fg_dim"])

    def _fire_tooltip_text(self) -> str:
        if self._batch_mode.get():
            return ("Turbo mode: ON 🔥\n"
                    "Ingest, scoring, captioning and edge maps all run\n"
                    "at the same time across CPU + GPU — much faster.\n"
                    "Click to switch to the slower one-step-at-a-time mode.")
        return ("Turbo mode: OFF\n"
                "Runs one step after another (ingest, then AI).\n"
                "Click to turn ON: everything overlaps and finishes\n"
                "in far less wall-clock time.")

    # ── eject-when-done button ─────────────────────────────────────────
    def _toggle_eject(self) -> None:
        self._eject_when_done.set(not self._eject_when_done.get())
        self._refresh_eject_btn()

    def _refresh_eject_btn(self) -> None:
        on = self._eject_when_done.get()
        self._eject_btn.configure(
            text="⏏" if on else "🖴",
            bg="#18301f" if on else C["panel"],
            fg=C["ok"] if on else C["fg_dim"])

    def _eject_tooltip_text(self) -> str:
        if self._eject_when_done.get():
            return ("Auto-eject: ON ⏏\n"
                    "The source drive is safely ejected when the run\n"
                    "finishes. Click to leave the drive mounted instead.")
        return ("Auto-eject: OFF 🖴\n"
                "The drive stays mounted after the run.\n"
                "Click to safely eject it automatically when done.")

    def _build_phase_strip(self) -> None:
        f = tk.Frame(self.root, bg=C["bg"])
        f.pack(fill="x", padx=8, pady=(0, 2))

        ttk.Label(f, text="Phases:", foreground=C["fg_dim"],
                  font=("Sans", 8)).pack(anchor="w")

        # Queue / concurrency info row
        info = tk.Frame(f, bg=C["bg"])
        info.pack(fill="x", pady=(0, 2))
        self._phase_order_lbl = tk.Label(
            info, text="", bg=C["bg"], fg=C["queue"],
            font=("Sans", 8))
        self._phase_order_lbl.pack(side="left", padx=(0, 12))
        self._queue_lbl = tk.Label(
            info, text="Queue: 0", bg=C["bg"], fg=C["queue"],
            font=("Monospace", 8))
        self._queue_lbl.pack(side="right")

        n = len(PHASE_ALL)
        canvas_w = _DOT_SPACING * n + 20
        canvas_h = 48
        c = tk.Canvas(f, width=canvas_w, height=canvas_h,
                      bg=C["bg"], highlightthickness=0)
        c.pack(anchor="w")
        self._dot_canvas = c

        for i, phase in enumerate(PHASE_ALL):
            x = 16 + i * _DOT_SPACING
            col = C["gpu"] if "caption" in phase else C["cpu"] if phase == "scoring" else C["accent"]
            oid = c.create_oval(x - _DOT_R, 12 - _DOT_R,
                                x + _DOT_R, 12 + _DOT_R,
                                fill=C["pending"], outline="")
            self._dots[phase] = oid
            self._dot_phase_by_id[oid] = phase
            tid = c.create_text(x, 30, text=PHASE_LABELS[phase],
                                fill=C["fg_dim"], font=("Sans", 7))
            self._dot_labels[phase] = tid

        # Hover over a dot → tooltip with absolute start/finish times.
        self._dot_tip: Optional[tk.Toplevel] = None
        c.bind("<Motion>", self._on_dot_motion)
        c.bind("<Leave>", lambda _e: self._hide_dot_tip())
        c.bind("<Button-1>", self._on_dot_click)

        # Draw the ^/v arrow overlay on the scoring ball (clickable toggle).
        if "scoring" in self._dots:
            sc = c.coords(self._dots["scoring"])
            cx = (sc[0] + sc[2]) / 2
            cy = (sc[1] + sc[3]) / 2
            self._score_arrow_id = c.create_text(
                cx, cy, text=self._score_log_mode.get(),
                fill="#000000", font=("Sans", 9, "bold"))
            self._dot_phase_by_id[self._score_arrow_id] = "scoring"

        # Same toggle on the captioning ball: ^ = show caption heads.
        self._ensure_caption_arrow()

    def _on_dot_motion(self, e) -> None:
        c = self._dot_canvas
        if c is None:
            return
        hit = c.find_overlapping(e.x - 1, e.y - 1, e.x + 1, e.y + 1)
        phase = None
        for item in hit:
            if item in self._dot_phase_by_id:
                phase = self._dot_phase_by_id[item]
                break
        if phase is None:
            self._hide_dot_tip()
            return
        self._show_dot_tip(e, self._dot_hover_text(phase))

    def _on_dot_click(self, e) -> None:
        """Click the scoring ball to flip score-log mode (^/v), or the
        captioning ball to flip caption-log mode (^/·)."""
        c = self._dot_canvas
        if c is None:
            return
        hit = c.find_overlapping(e.x - 1, e.y - 1, e.x + 1, e.y + 1)
        for item in hit:
            ph = self._dot_phase_by_id.get(item)
            if ph == "scoring":
                self._toggle_score_mode()
                return
            if ph == "captioning":
                self._toggle_caption_mode()
                return

    def _toggle_score_mode(self) -> None:
        new = "v" if self._score_log_mode.get() == "^" else "^"
        self._score_log_mode.set(new)
        if (self._dot_canvas is not None
                and self._score_arrow_id is not None):
            self._dot_canvas.itemconfigure(self._score_arrow_id, text=new)
        # Tiny log breadcrumb so the user sees the switch took effect.
        human = ("compact per-batch averages/deltas"
                 if new == "^" else "verbose per-image scores")
        self._log_append(f"  [score] log mode → {new}  ({human}); "
                         f"applies to new batches", tag="dim")
        self._hide_dot_tip()

    def _toggle_caption_mode(self) -> None:
        # "^" = show cleaned-caption heads in the log; "·" = show nothing.
        new = "·" if self._caption_log_mode.get() == "^" else "^"
        self._caption_log_mode.set(new)
        if (self._dot_canvas is not None
                and self._caption_arrow_id is not None):
            self._dot_canvas.itemconfigure(self._caption_arrow_id, text=new)
        human = ("show cleaned caption heads (green = cleaner edits)"
                 if new == "^" else "no caption lines")
        self._log_append(f"  [caption] log mode → {new}  ({human}); "
                         f"applies to new captions", tag="dim")
        self._hide_dot_tip()

    def _ensure_caption_arrow(self) -> None:
        """(Re)create the ^/· overlay on the captioning ball if missing."""
        c = self._dot_canvas
        if c is None or "captioning" not in self._dots:
            return
        if self._caption_arrow_id is not None:
            return
        cc = c.coords(self._dots["captioning"])
        if len(cc) == 4:
            cx = (cc[0] + cc[2]) / 2
            cy = (cc[1] + cc[3]) / 2
            # "^"/"·" — caption mode getter the engine reads is "^" or "".
            txt = self._caption_log_mode.get()
            self._caption_arrow_id = c.create_text(
                cx, cy, text=txt, fill="#000000", font=("Sans", 9, "bold"))
            self._dot_phase_by_id[self._caption_arrow_id] = "captioning"

    def _dot_hover_text(self, phase: str) -> str:
        label = PHASE_LABELS.get(phase, phase)
        if phase == "scoring":
            mode = self._score_log_mode.get()
            mode_h = ("^ compact batch avg/delta" if mode == "^"
                      else "v verbose per-image")
            label = f"{label}   [click: {mode_h}]"
        state = self._dot_state(phase)
        started = self._phase_started.get(phase)
        ended = self._phase_ended.get(phase)
        lines = [label]
        if state == "pending":
            lines.append("not started yet")
        else:
            base = self._start_time or 0.0
            if started is not None and base:
                rel = int(started - base)
                lines.append(f"started   +{rel // 60:02d}:{rel % 60:02d}")
            if ended is not None and base:
                rel = int(ended - base)
                lines.append(f"finished  +{rel // 60:02d}:{rel % 60:02d}  ✓")
                if started is not None:
                    dur = int(ended - started)
                    lines.append(f"took      {dur // 60:02d}:{dur % 60:02d}")
            elif state == "active":
                lines.append("running…")
            done = self._phase_counts.get(phase, 0)
            tot = self._phase_totals.get(phase, 0)
            if tot:
                lines.append(f"{done}/{tot} items")
        return "\n".join(lines)

    def _show_dot_tip(self, e, text: str) -> None:
        if not text:
            self._hide_dot_tip()
            return
        if self._dot_tip is not None:
            try:
                self._dot_tip.destroy()
            except Exception:
                pass
        x = self._dot_canvas.winfo_rootx() + e.x + 12
        y = self._dot_canvas.winfo_rooty() + e.y + 16
        self._dot_tip = tw = tk.Toplevel(self.root)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")
        tk.Label(tw, text=text, bg="#2d2d30", fg="#d4d4d4",
                 font=("Sans", 8), justify="left",
                 highlightbackground="#3e3e42", highlightthickness=1,
                 padx=8, pady=5).pack()

    def _hide_dot_tip(self) -> None:
        if self._dot_tip is not None:
            try:
                self._dot_tip.destroy()
            except Exception:
                pass
            self._dot_tip = None

    def _animate_dot_swap(self, frame: int = 0) -> None:
        c = self._dot_canvas
        if c is None:
            return
        cap_phase = "captioning"
        score_phase = "scoring"
        if cap_phase not in self._dots or score_phase not in self._dots:
            return
        FRAMES = 8
        if frame == 0:
            s_coords = c.coords(self._dots[score_phase])
            c_coords = c.coords(self._dots[cap_phase])
            self._swap_score_x = (s_coords[0] + s_coords[2]) / 2
            self._swap_cap_x = (c_coords[0] + c_coords[2]) / 2
            self._swap_dx = self._swap_cap_x - self._swap_score_x
        if frame < FRAMES:
            t = (frame + 1) / FRAMES
            dx_s = self._swap_dx * t
            dx_c = -self._swap_dx * t
            sx = self._swap_score_x + dx_s
            cx = self._swap_cap_x + dx_c
            c.coords(self._dots[score_phase],
                     sx - _DOT_R, 12 - _DOT_R, sx + _DOT_R, 12 + _DOT_R)
            c.coords(self._dots[cap_phase],
                     cx - _DOT_R, 12 - _DOT_R, cx + _DOT_R, 12 + _DOT_R)
            if score_phase in self._dot_labels:
                c.coords(self._dot_labels[score_phase], sx, 30)
            if cap_phase in self._dot_labels:
                c.coords(self._dot_labels[cap_phase], cx, 30)
            c.itemconfig(self._dots[score_phase], fill="#e0a030")
            c.itemconfig(self._dots[cap_phase], fill="#5090e0")
            self._reposition_score_arrow()
            self.root.after(50, lambda: self._animate_dot_swap(frame + 1))
        else:
            c.itemconfig(self._dots[score_phase], fill="#e0a030")
            c.itemconfig(self._dots[cap_phase], fill="#5090e0")

    def _build_log(self) -> None:
        f = tk.Frame(self.root, bg=C["bg"])
        f.pack(fill="both", expand=True, padx=8, pady=(2, 4))
        self._log_frame = f
        lh = tk.Frame(f, bg=C["bg"])
        lh.pack(fill="x")
        ttk.Label(lh, text="Log  (Ctrl+A, Ctrl+C to copy)",
                  foreground=C["fg_dim"], font=("Sans", 8)).pack(side="left")
        self._log_text = tk.Text(f, bg=C["panel"], fg=C["fg"],
                                  font=("Monospace", 9), relief="flat",
                                  state="disabled", wrap="none")
        # Auto-scroll follow state. While True the log pins to the newest line;
        # the moment the user scrolls up we stop yanking the view back and
        # surface a flashing "jump to end" indicator instead. Set BEFORE the
        # yscrollcommand is wired so an early Tk layout callback can't hit an
        # unset attribute.
        self._log_follow = True
        self._log_indicator_flash_on = False

        sb_y = ttk.Scrollbar(f, orient="vertical",
                              command=self._log_text.yview)
        sb_x = ttk.Scrollbar(f, orient="horizontal",
                              command=self._log_text.xview)
        self._log_text.configure(
            yscrollcommand=lambda first, last: self._on_log_yscroll(
                first, last, sb_y.set),
            xscrollcommand=sb_x.set)
        sb_y.pack(side="right", fill="y")
        sb_x.pack(side="bottom", fill="x")
        self._log_text.pack(fill="both", expand=True)

        self._log_indicator = tk.Label(
            f, text="●  New output — click to follow",
            bg=C["panel"], fg="#3fd05a", cursor="hand2",
            font=("Sans", 8, "bold"), padx=8, pady=2)
        self._log_indicator.bind(
            "<Button-1>", lambda _e: self._jump_log_to_end())
        # Not placed yet — shown only when the user scrolls away from bottom.
        self._log_text.tag_configure("err", foreground=C["err"])
        self._log_text.tag_configure("warn", foreground=C["warn"])
        self._log_text.tag_configure("ok", foreground=C["ok"])
        self._log_text.tag_configure("dim", foreground=C["fg_dim"])
        self._log_text.tag_configure("gpu", foreground=C["gpu"])
        self._log_text.tag_configure("cpu", foreground=C["cpu"])
        self._log_text.tag_configure("queue", foreground=C["queue"])
        # Bright green used by the caption-cleaner diagnostic to mark the
        # exact characters the regex removed/changed.
        self._log_text.tag_configure("green", foreground="#3fd05a")

    # ── log auto-scroll follow / jump-to-end indicator ──────────────────────
    def _on_log_yscroll(self, first: str, last: str, sb_set) -> None:
        """Scrollbar set callback. Drives follow state purely from view
        position: at the bottom → follow + hide indicator; scrolled up →
        pause follow + show the flashing 'jump to end' chip."""
        sb_set(first, last)
        try:
            at_bottom = float(last) >= 0.999
        except (TypeError, ValueError):
            at_bottom = True
        if at_bottom:
            if not self._log_follow:
                self._log_follow = True
                self._hide_log_indicator()
        else:
            if self._log_follow:
                self._log_follow = False
                self._show_log_indicator()

    def _log_autoscroll(self) -> None:
        """see('end') only while following, so a user reading history isn't
        snapped back to the bottom on every new line."""
        if self._log_follow:
            self._log_text.see("end")

    def _jump_log_to_end(self) -> None:
        self._log_follow = True
        self._log_text.see("end")
        self._hide_log_indicator()

    def _show_log_indicator(self) -> None:
        try:
            self._log_indicator.place(relx=1.0, rely=1.0, anchor="se",
                                      x=-20, y=-4)
        except Exception:
            return
        if not self._log_indicator_flash_on:
            self._log_indicator_flash_on = True
            self._flash_log_indicator()

    def _hide_log_indicator(self) -> None:
        self._log_indicator_flash_on = False
        try:
            self._log_indicator.place_forget()
        except Exception:
            pass

    def _flash_log_indicator(self) -> None:
        if not self._log_indicator_flash_on or self._log_follow:
            return
        cur = self._log_indicator.cget("fg")
        # Toggle between bright and muted green for a translucent-style pulse.
        self._log_indicator.configure(
            fg="#1f6b2e" if cur == "#3fd05a" else "#3fd05a")
        self.root.after(550, self._flash_log_indicator)

    # ── startup ────────────────────────────────────────────────────────────
    def _startup_check(self) -> None:
        # Hard stop: if the core ingest module can't even import, the
        # GUI literally has nothing to drive. Tell the user plainly.
        if not _HAVE_LOCAL:
            messagebox.showerror(
                "LVS Ingest cannot start",
                "The core ingest module (local_processor.py) is missing "
                "or failed to import:\n\n"
                f"{_LOCAL_ERR}\n\n"
                "All Batchline scripts must live in the same folder. "
                "Re-run installer.bat to repair the install.")
            self.root.quit()
            return

        # Soft warnings: concurrent mode and AI phases each have their
        # own import paths. Either can be missing without blocking the
        # rest of the app.
        if not _HAVE_ORCHESTRATOR:
            self._log_append(
                f"[WARN] orchestrator.py not importable:\n"
                f"       {_ORCH_ERR}\n"
                f"       Concurrent batch mode will be disabled.", tag="warn")

        if not _HAVE_AI:
            self._log_append(
                f"[WARN] ai_process.py not importable — AI phases disabled.\n"
                f"       {_AI_ERR}\n", tag="warn")

        # Runtime weights check — modules can import fine but the model
        # files (Florence-2, CLIP, HED, aesthetic-scorer model.pt) may
        # still be missing from a failed/partial installer run. Surface
        # that BEFORE the user kicks off an ingest and crashes mid-AI.
        self._report_degraded_mode()
        self._report_system_cuda_escape()

        self._log_append(f"  SCRIPT_DIR : {SCRIPT_DIR}", tag="dim")
        self._log_append(f"  Database   : {DEFAULT_DB_PATH}", tag="dim")
        m_ok = "✓" if MODEL_PT_PATH.exists() else "✗"
        self._log_append(f"  model.pt   : {m_ok}", tag="dim")
        self._log_append(f"  Previews   : {DEFAULT_PREVIEW_ROOT}", tag="dim")
        self._log_append(
            f"  HDD diag   : {'loaded' if _HAVE_DIAG else 'not present'}",
            tag="dim")

        if _HAVE_DIAG:
            self.root.after(200, self._do_drive_scan)

        # Only inspect an EXISTING database. Opening ProcessorDB creates the
        # file on disk, so probing it on every app launch would spawn an empty
        # ingest.db before the user has started anything. The DB should be
        # created lazily by the engine when a run actually begins.
        sessions = []
        try:
            if Path(DEFAULT_DB_PATH).exists():
                db = ProcessorDB(DEFAULT_DB_PATH)
                sessions = db.sessions_with_pending_work()
                db.close()
        except Exception:
            sessions = []

        if sessions:
            self.root.after(50, lambda: self._offer_resume(sessions))

    def _report_degraded_mode(self) -> None:
        """Detect missing AI weights and warn the user up-front rather
        than letting an ingest crash mid-AI. Modules being importable
        only means the Python side is wired correctly — the model files
        (Florence-2, CLIP, HED, model.pt) live on disk in HF_HOME and
        can be absent if the installer didn't finish downloading them.
        """
        missing: List[str] = []
        # Aesthetic scorer weights (small file, separate from HF)
        if not MODEL_PT_PATH.exists():
            missing.append("model.pt (aesthetic scorer)")

        # HF-cached models. ai_process knows where they live; reuse its
        # _hf_cached helper so the GUI and the AI engine agree on what
        # "installed" means.
        if _HAVE_AI:
            try:
                from ai_process import _hf_cached
                from local_processor import (
                    FLORENCE_MODEL_ID, CLIP_MODEL_ID, HED_MODEL_ID,
                )
                for label, mid in (
                    ("Florence-2 captioning", FLORENCE_MODEL_ID),
                    ("CLIP scoring", CLIP_MODEL_ID),
                    ("HED edge detection", HED_MODEL_ID),
                ):
                    if not _hf_cached(mid):
                        missing.append(f"{label} ({mid})")
            except Exception as exc:
                # If we can't even probe, fall back to a generic note —
                # don't pretend everything is fine.
                self._log_append(
                    f"[WARN] Could not verify AI weights on disk: {exc}",
                    tag="warn")
                return

        if not missing:
            self._log_append("  AI weights : ✓ all present", tag="dim")
            return

        # Surface a clear, non-modal banner. Ingest still works; we just
        # disable the AI-dependent checkboxes so the user can't kick off
        # something that will crash three minutes in.
        self._log_append("", tag="warn")
        self._log_append(
            "  ──────────────────────────────────────────────────",
            tag="warn")
        self._log_append(
            "  LIMITED FUNCTIONALITY -- some AI weights are missing",
            tag="warn")
        self._log_append(
            "  ──────────────────────────────────────────────────",
            tag="warn")
        for m in missing:
            self._log_append(f"    · {m}", tag="warn")
        self._log_append("", tag="warn")
        self._log_append(
            "  LVS Ingest will run, but the AI phases that depend on",
            tag="warn")
        self._log_append(
            "  the items above are DISABLED. Hashing, preview extraction,",
            tag="warn")
        self._log_append(
            "  drive verification, and session DB writes all work normally.",
            tag="warn")
        self._log_append(
            "  Re-run installer.bat to finish downloading the weights.",
            tag="warn")
        self._log_append("", tag="warn")

        # Disable the AI-related checkboxes if they exist so users don't
        # tick them and then watch an ingest crash. Variable names match
        # what the rest of the GUI uses; guard against absence either way.
        for attr in ("_score_var", "_caption_var", "_edge_var",
                     "_ai_enabled_var"):
            v = getattr(self, attr, None)
            if v is not None:
                try:
                    v.set(False)
                except Exception:
                    pass

    def _report_system_cuda_escape(self) -> None:
        """Tell the user, on startup, if a non-venv Python with CUDA torch
        was detected — and how to use it.

        The venv installer ships CPU-only torch (so a single .bat install
        works on every machine). If the user already has a system Python
        with CUDA torch (very common — ComfyUI / A1111 set this up), we
        want them to know they can run Batchline ~10-50× faster by
        switching to it for AI phases.
        """
        # Suppress entirely when THIS process already has CUDA torch — that
        # means we were launched via Batchline-CUDA.bat (or otherwise on a
        # GPU Python) and the message would be wrong.
        if _bl_torch_has_cuda_in_this_process():
            return
        if _SYSTEM_CUDA_PYTHON is None:
            # No CUDA Python found anywhere — nothing to offer.
            return

        # Write the .bat lazily — first time the banner is shown.
        bat_path = _write_cuda_launcher()
        run_hint = ("Batchline-CUDA.bat" if os.name == "nt"
                    else f"{_SYSTEM_CUDA_PYTHON} batchline_gui.py")

        # Persistent pinned banner (stays visible above the log; won't
        # scroll away). This is the valid case: a GPU Python exists but
        # this run is on CPU.
        msg = (
            "⚡ GPU ACCELERATION AVAILABLE — this run is on CPU.\n"
            f"    Detected: {_SYSTEM_CUDA_INFO}\n"
            f"    For ~10–50× faster AI, close and run:  {run_hint}"
        )
        if bat_path:
            msg += f"\n    Launcher written: {bat_path.name}"
        self._show_cuda_banner(msg)

        # Also drop a one-line note in the log for the record.
        self._log_append(
            f"  ⚡ GPU available via {run_hint} — run continues on CPU.",
            tag="warn")

    def _show_cuda_banner(self, text: str) -> None:
        """Reveal the persistent CUDA-escape banner.

        The banner frame is created in _build_ui() BEFORE the log frame,
        so a plain pack() drops it into its natural slot just above the
        log and it stays there for the session (never scrolls away).
        """
        if getattr(self, "_cuda_banner", None) is None:
            return
        self._cuda_banner_lbl.configure(text=text)
        lf = getattr(self, "_log_frame", None)
        if lf is not None:
            self._cuda_banner.pack(fill="x", padx=8, pady=(2, 0), before=lf)
        else:
            self._cuda_banner.pack(fill="x", padx=8, pady=(2, 0))

    def _offer_resume(self, sessions: List[dict]) -> None:
        dlg = SessionPickerDialog(self.root, sessions)
        self.root.wait_window(dlg)
        if dlg.result is None:
            return
        if dlg.result == -1:
            self._resume_sid = None
            return
        sid = dlg.result
        try:
            db = ProcessorDB(DEFAULT_DB_PATH)
            info = db.get_session_resume_info(sid)
            db.close()
        except Exception as exc:
            messagebox.showerror("Resume error", str(exc))
            return
        self._resume_sid = sid
        src = info.get("source_folder", "")
        self._source_var.set(src)
        self._update_drive_label(src)
        n_miss = info.get("missing_count", 0)
        miss_note = f", {n_miss} previews missing on disk" if n_miss else ""
        self._status_var.set(
            f"Session {sid} · {info.get('session_name', '')} · "
            f"{info.get('unscored', 0)} unscored, "
            f"{info.get('uncaptioned', 0)} uncaptioned, "
            f"{info.get('unmapped', 0)} unmapped{miss_note}")
        if n_miss:
            try:
                db = ProcessorDB(DEFAULT_DB_PATH)
                fixed = db.fixup_missing_preview_paths(sid)
                db.close()
                if fixed:
                    self._log_append(
                        f"[INFO] Re-linked {fixed} missing preview paths.",
                        tag="ok")
            except Exception:
                pass

    # ── source picker ──────────────────────────────────────────────────────
    def _pick_source(self) -> None:
        folder = filedialog.askdirectory(
            title="Select RAW source folder",
            initialdir=self._source_var.get() or str(Path.home()),
            mustexist=True)
        if not folder:
            return
        self._source_var.set(folder)
        self._resume_sid = None
        self._update_drive_label(folder)

    def _update_drive_label(self, path: str) -> None:
        if not _HAVE_DIAG or DriveMonitor is None or not path:
            self._drive_monitor = None
            self._drive_lbl.configure(text="")
            self._sd_mode_active = False
            self._hdd_dest_path = None
            self._hdd_dest_monitor = None
            return
        try:
            mon = DriveMonitor(log=self._on_log)
            info = mon.classify_drive(path)
            self._drive_monitor = mon
            self._drive_lbl.configure(
                text=f"  {info.drive_type} · {info.model_name or '?'}")
            if info.is_sd_card:
                if not getattr(self, '_sd_mode_active', False):
                    self._sd_mode_active = True
                    self._hdd_dest_path = None
                    self._hdd_dest_monitor = None
                    drives = self._scan_external_drives()
                    for drv in drives:
                        if not drv["is_sd"] and drv["mount"] != info.mount_point:
                            self._hdd_dest_path = drv["mount"]
                            self._hdd_dest_monitor = drv["monitor"]
                            self._log_append(
                                f"[Batchline] SD-mode HDD destination: "
                                f"{drv['label']} ({drv['mount']})", tag="ok")
                            break
                    if not self._hdd_dest_path:
                        self._log_append(
                            "[Batchline] SD mode: no HDD found "
                            "(previews only)", tag="dim")
                    self._log_append(
                        "[Batchline] SD mode ON: caption-first, HED last",
                        tag="ok")
                    self._animate_dot_swap()
            else:
                self._sd_mode_active = False
                self._hdd_dest_path = None
                self._hdd_dest_monitor = None
        except Exception as exc:
            self._drive_monitor = None
            self._drive_lbl.configure(text="")
            self._sd_mode_active = False
            self._hdd_dest_path = None
            self._hdd_dest_monitor = None
            self._log_append(
                f"[WARN] DriveMonitor init failed: {exc}", tag="warn")

    # ── start / pause / cancel ─────────────────────────────────────────────
    def _start_run(self) -> None:
        if self._running:
            return
        source = self._source_var.get().strip()
        if not source and self._resume_sid is None:
            messagebox.showwarning("No source", "Select a source folder.")
            return
        if source and self._drive_monitor is None:
            self._update_drive_label(source)
        if self._resume_sid is None and source and not Path(source).is_dir():
            messagebox.showerror("Not found", f"Folder not found:\n{source}")
            return

        device = _pick_device(self._device_var.get())
        self._cancel.clear()
        self._running = True
        # Reset QoL run-state.
        self._checkpoints = []
        self._checkpoint_seen = set()
        self._phase_started = {}
        self._phase_ended = {}
        self._eta_total = self._eta_done = 0
        self._eta_phase = ""
        self._restore_skip_ticks()      # re-show any ticks hidden last run
        self._ensure_score_arrow()      # recreate ^/v overlay if removed
        self._ensure_caption_arrow()    # recreate ^/· overlay if removed
        self._reset_dots()
        self._log_clear()
        self._auto_eject_done = False
        self._eject_btn.configure(
            command=self._toggle_eject,
            state="normal"
        )
        self._refresh_eject_btn()
        self._set_controls(running=True)
        self._start_timer()
        self._set_stage("Calibrating hardware")

        use_batch = self._batch_mode.get() and _HAVE_ORCHESTRATOR
        self._batch_active = use_batch  # remembered by _set_controls()
        if use_batch:
            # Stage already set to "Calibrating hardware" above; the live
            # log heuristics will advance it as the pipeline progresses.
            self.root.update_idletasks()

        threading.Thread(
            target=self._worker,
            args=(source, self._resume_sid, device, use_batch),
            daemon=True, name="pipeline-worker").start()

    def _pause_resume(self) -> None:
        if self._holder.is_paused:
            self._holder.resume()
            self._pause_btn.configure(text="⏸  Pause (F6)")
            self._status_var.set("Running…")
        else:
            self._holder.pause()
            self._pause_btn.configure(text="▶  Resume (F6)")
            # "VRAM" is wrong on CPU runs (which is almost everyone right
            # now since CUDA-in-venv isn't supported yet). Be honest about
            # where the model actually lives.
            dev = (self._device_var.get() or "auto").lower()
            where = "VRAM" if dev == "cuda" else "memory"
            self._status_var.set(f"⏸ Paused — model stays in {where}.")

    def _cancel_run(self) -> None:
        if not self._running:
            return
        self._cancel.set()
        self._holder.resume()
        self._status_var.set("Cancelling…")

    # ── worker thread ──────────────────────────────────────────────────────
    def _worker(self, source_folder: str, resume_sid: Optional[int],
                device: str, use_batch: bool) -> None:
        if use_batch:
            self._run_concurrent(source_folder, resume_sid, device)
        else:
            self._run_sequential(source_folder, resume_sid, device)

    def _run_concurrent(self, source_folder: str, resume_sid: Optional[int],
                        device: str) -> None:
        try:
            from orchestrator import run_batchline

            def _on_depth(depth: int) -> None:
                self.root.after(0, self._set_queue_depth, depth)

            def _on_scheduler(sched: Any) -> None:
                order_list = list(sched.config.phase_order)
                order_str = " → ".join(order_list)
                # Honest device labels: captioning only runs on the GPU when
                # one was actually picked. On a CPU-only run the static
                # "GPU · Caption" label was a lie.
                self.root.after(
                    0, self._apply_device_labels,
                    str(getattr(sched.config, "device", "cpu")))
                # Push both the label and the dot reorder to the main
                # thread. Without the reorder the dots were a lie —
                # always rendered in PHASE_ALL order even when the
                # scheduler chose a different sequence (e.g. swap
                # captioning ↔ scoring for SD-mode / weak GPU).
                self.root.after(0, self._set_phase_order_label, order_str)
                self.root.after(0, self._reorder_phase_dots, order_list)

            result = run_batchline(
                source_folder=source_folder,
                session_id=resume_sid,
                session_name="batchline_gui",
                device=device,
                db_path=DEFAULT_DB_PATH,
                preview_root=DEFAULT_PREVIEW_ROOT,
                log=self._on_log,
                progress=self._on_progress,
                cancel=self._cancel,
                skip={
                    "scoring": self._skip_score.get(),
                    "captioning": self._skip_caption.get(),
                    "edge_maps": self._skip_edge.get(),
                },
                monitor=self._drive_monitor,
                hdd_dest=Path(self._hdd_dest_path) if self._hdd_dest_path else None,
                hdd_monitor=self._hdd_dest_monitor,
                sd_mode=self._sd_mode_active,
                on_queue_depth=_on_depth,
                on_scheduler=_on_scheduler,
                attn_implementation=self._attn_var.get(),
                force_fp32=self._force_fp32_var.get(),
                score_log_mode_getter=self._score_log_mode.get,
                # Engine wants "^" or "" — map our "·" off-state to "".
                caption_log_mode_getter=(
                    lambda: "^" if self._caption_log_mode.get() == "^" else ""),
                on_pipeline_created=self._holder.set,
            )
            status = (result or {}).get("status", "completed")
            ingest_summary = (result or {}).get("ingest")
            try:
                self._last_session_id = getattr(
                    ingest_summary, "session_id", None)
            except Exception:
                self._last_session_id = None
            ai = (result or {}).get("ai") or {}
            ai_err = ai.get("error") if isinstance(ai, dict) else None
            # Per-phase outcome dict from ConcurrentAIEngine (v4.1.6+).
            # Maps phase -> "ok" / "skipped" / "failed" / "cancelled".
            # Used by _on_finish to colour individual dots honestly
            # instead of marking everything green at end-of-run.
            phase_status = (ai.get("phase_status")
                            if isinstance(ai, dict) else None) or {}
            phase_errors = (ai.get("phase_errors")
                            if isinstance(ai, dict) else None) or {}
            if status == "cancelled":
                self._finish(cancelled=True, phase_status=phase_status)
            elif ai_err:
                self._on_log(f"[batchline] AI error: {ai_err}", tag="err")
                self._finish(cancelled=False, error=ai_err,
                             phase_status=phase_status)
            else:
                # Even on overall "completed" some phases may have failed
                # individually (e.g. Florence captioner couldn't load but
                # scoring + edge worked). Log a one-line summary so the
                # user understands the green-but-not-all-green dot state.
                failed = [p for p, s in phase_status.items() if s == "failed"]
                if failed:
                    for p in failed:
                        err = phase_errors.get(p, "")
                        self._on_log(
                            f"[batchline] Phase '{p}' failed: {err}",
                            tag="err")
                self._finish(cancelled=False, error=None,
                             phase_status=phase_status)
        except Exception as exc:
            self._on_log(f"[batchline] fatal: {exc}", tag="err")
            self._finish(cancelled=False, error=str(exc))
        finally:
            self._holder.clear()

    # Cross-thread setters used by orchestrator callbacks
    def _set_queue_depth(self, depth: int) -> None:
        if self._queue_lbl is not None:
            self._queue_lbl.configure(text=f"Queue: {depth}")

    def _set_phase_order_label(self, order: str) -> None:
        if self._phase_order_lbl is not None:
            self._phase_order_lbl.configure(text=f"Order: {order}")

    def _apply_device_labels(self, device: str) -> None:
        """Relabel device-bearing dots to match the device the scheduler
        actually chose. Captioning is GPU only when a real GPU was picked;
        on a CPU run it must say CPU, not the static 'GPU · Caption'."""
        gpu = str(device).lower() not in ("cpu", "", "none")
        cap_label = ("GPU · Caption" if gpu else "CPU · Caption")
        c = getattr(self, "_dot_canvas", None)
        lbl_id = getattr(self, "_dot_labels", {}).get("captioning")
        if c is not None and lbl_id is not None:
            try:
                c.itemconfigure(lbl_id, text=cap_label)
            except Exception:
                pass

    def _reorder_phase_dots(self, ai_order: List[str]) -> None:
        """Reorder the canvas dots so the AI phases appear in the order
        the scheduler actually chose.

        The first two phases (``scan``, ``ingest``) stay pinned on the
        left — they're not "AI" phases and their order never changes.
        The trailing dots (the entries in ``ai_order``) get repositioned
        and re-labelled. Dot colours stay tied to phase identity (GPU /
        CPU / accent) so the user can still tell what each dot represents.
        """
        self._scheduled_ai_order = list(ai_order)
        if not hasattr(self, "_dot_canvas") or self._dot_canvas is None:
            return
        c = self._dot_canvas
        # Fixed leading phases — these never reorder.
        head = [p for p in ("scan", "ingest") if p in self._dots]
        ai = [p for p in ai_order if p in self._dots and p not in head]
        # Anything we know about but the scheduler didn't list (e.g. a
        # skipped phase) goes at the tail so the user still sees it.
        tail = [p for p in PHASE_ALL if p not in head + ai]
        new_order = head + ai + tail

        for i, phase in enumerate(new_order):
            x = 16 + i * _DOT_SPACING
            dot_id = self._dots.get(phase)
            lbl_id = self._dot_labels.get(phase)
            if dot_id is None or lbl_id is None:
                continue
            # Reposition without recreating — preserves current colour/state.
            cur = c.coords(dot_id)
            if len(cur) == 4:
                y0 = cur[1]
                y1 = cur[3]
                c.coords(dot_id, x - _DOT_R, y0, x + _DOT_R, y1)
            c.coords(lbl_id, x, 30)
        self._reposition_score_arrow()

    def _reposition_score_arrow(self) -> None:
        """Keep the ^/v and ^/· arrows centred on their balls after moves."""
        c = self._dot_canvas
        if c is None:
            return
        for arrow_id, phase in ((self._score_arrow_id, "scoring"),
                                (self._caption_arrow_id, "captioning")):
            if arrow_id is None or phase not in self._dots:
                continue
            sc = c.coords(self._dots[phase])
            if len(sc) == 4:
                cx = (sc[0] + sc[2]) / 2
                cy = (sc[1] + sc[3]) / 2
                c.coords(arrow_id, cx, cy)
                c.tag_raise(arrow_id)

    def _run_sequential(self, source_folder: str, resume_sid: Optional[int],
                        device: str) -> None:
        # Legacy sequential path (session picker, legacy)
        session_id: Optional[int] = resume_sid
        if not source_folder and resume_sid is not None:
            try:
                _db = ProcessorDB(DEFAULT_DB_PATH)
                _sess = _db.get_session(resume_sid)
                _db.close()
                source_folder = (_sess or {}).get("source_folder", "")
            except Exception as exc:
                self._on_log(f"Could not load session source: {exc}", tag="err")
                self._finish(error=str(exc))
                return

        # Caption cleaning moved to ai_process.py (via hesitancy_parser.py).
        # The ingest engine no longer needs a cleaner instance, but the
        # kwarg is still accepted for back-compat (it's ignored).
        hesitancy = None

        if _HAVE_LOCAL:
            engine = LocalProcessorEngine(
                db_path=DEFAULT_DB_PATH,
                preview_root=DEFAULT_PREVIEW_ROOT,
                checksum_algo=DEFAULT_HASH_ALGO,
                verification_ratio=DEFAULT_VERIFY_RATIO,
                log=self._on_log,
                progress=self._on_progress,
                cancel=self._cancel,
                confirm=self._confirm_callback,
                monitor=self._drive_monitor,
                hesitancy_cleaner=hesitancy,
                hdd_dest=Path(self._hdd_dest_path) if self._hdd_dest_path else None,
                hdd_monitor=self._hdd_dest_monitor,
                sd_mode=self._sd_mode_active,
            )
            self._holder.set(engine)
            try:
                result: Any = engine.run(
                    source_folder=source_folder,
                    session_id=resume_sid)
                session_id = result.session_id
                self._last_session_id = session_id
                if result.status == "interrupted":
                    self._finish(cancelled=True)
                    return
                elif result.status != "completed":
                    self._on_log(
                        f"Local phase ended: {result.status} -- "
                        f"session {session_id}", tag="warn")
                else:
                    self._on_log(
                        f"Local complete -- session {session_id} - "
                        f"{result.file_count} files - "
                        f"{result.preview_count} previews - "
                        f"{result.elapsed_s}s", tag="ok")
            except InterruptedError:
                self._on_log("Local phase cancelled -- resumable.")
                self._finish(cancelled=True)
                return
            except Exception as exc:
                self._on_log(f"Local phase error: {exc}", tag="err")
                self._finish(error=str(exc))
                return
            finally:
                self._holder.clear()
                if self._cancel.is_set():
                    self._finish(cancelled=True)

        if self._eject_when_done.get() and _HAVE_DIAG:
            self._on_log("")
            self._on_log("[eject] Auto-ejecting external drives...", tag="dim")
            self._do_auto_eject()

        if _HAVE_AI and session_id is not None:
            cfg = AIConfig(
                skip_scoring=self._skip_score.get(),
                skip_captioning=self._skip_caption.get(),
                skip_edge_maps=self._skip_edge.get(),
                score_batch_size=DEFAULT_SCORE_BATCH,
                caption_batch_size=DEFAULT_CAPTION_BATCH,
                edge_batch_size=DEFAULT_EDGE_BATCH,
                device=device,
                model_path=MODEL_PT_PATH,
                db_path=DEFAULT_DB_PATH,
                caption_first=self._sd_mode_active,
                hesitancy_cleaner=hesitancy,
                force_fp32=self._force_fp32_var.get(),
            )
            ai_engine = AIProcessorEngine(
                config=cfg, log=self._on_log,
                progress=self._on_progress, cancel=self._cancel)
            self._holder.set(ai_engine)
            try:
                ai_r = ai_engine.run(session_id)
                if ai_r.get("status") == "completed":
                    self._on_log(
                        f"✓ AI complete — scored={ai_r.get('scored', 0)} · "
                        f"captioned={ai_r.get('captioned', 0)} · "
                        f"edge={ai_r.get('edge_mapped', 0)} · "
                        f"device={ai_r.get('device', '?')} · "
                        f"{ai_r.get('elapsed_s', 0)}s", tag="ok")
                elif ai_r.get("status") == "interrupted":
                    self._finish(cancelled=True)
                    return
            except InterruptedError:
                self._on_log("✋ AI phase cancelled — resumable.")
                self._finish(cancelled=True)
                return
            except Exception as exc:
                self._on_log(f"✗ AI phase error: {exc}", tag="err")
                self._finish(error=str(exc))
                return
            finally:
                self._holder.clear()

        self._finish()

    def _do_auto_eject(self) -> None:
        self._auto_eject_done = True
        if not _HAVE_DIAG or DriveMonitor is None:
            self._on_log("[eject] DriveMonitor not available", tag="warn")
            return

        mon = DriveMonitor(log=self._on_log)
        
        # 1. Identify source drive
        src_path = self._source_var.get().strip()
        src_info = None
        if src_path:
            try:
                src_info = mon.classify_drive(src_path)
            except Exception:
                pass
                
        # 2. Identify destination drive
        dest_info = None
        if getattr(self, "_hdd_dest_path", None):
            try:
                dest_info = mon.classify_drive(self._hdd_dest_path)
            except Exception:
                pass

        # We want to eject both SD (source) and HDD (destination)
        targets = []
        if src_info and src_info.mount_point:
            targets.append((src_info, "SD / Source"))
        if dest_info and dest_info.mount_point and (not src_info or dest_info.mount_point != src_info.mount_point):
            targets.append((dest_info, "HDD / Destination"))

        if not targets:
            self._on_log("[eject] No external drives to auto-eject", tag="dim")
            return

        ejected = 0
        failed: list = []
        for info, label_type in targets:
            label = getattr(info, "model_name", None) or info.mount_point or label_type
            self._on_log(f"  [eject] Auto-ejecting {label_type} ({label})...")
            mon._drive_info = info
            ok = mon.eject_drive()
            if ok:
                self._on_log(f"  ✓ {label} ejected safely", tag="ok")
                ejected += 1
            else:
                self._on_log(
                    f"  ✗ {label} still in use — the OS hasn't released the "
                    "drive yet; will retry shortly.", tag="warn")
                failed.append((info, label_type))

        self._drive_monitor = None

        if failed:
            # Windows commonly keeps file handles open for a beat after a run
            # ends. Rather than declaring failure immediately, retry the
            # stragglers once after a short, non-blocking delay.
            self.root.after(
                1500, lambda: self._retry_auto_eject(mon, failed,
                                                      ejected, len(targets)))
        else:
            self._on_log(
                f"[eject] {ejected}/{len(targets)} drive(s) auto-ejected",
                tag="ok")
            # Something left → refresh the panel to drop the ejected drive.
            if ejected:
                self.root.after(800, self._do_drive_scan)

    def _retry_auto_eject(self, mon, failed: list,
                          already: int, total: int) -> None:
        ejected = already
        still_failed = False
        for info, label_type in failed:
            label = getattr(info, "model_name", None) or info.mount_point or label_type
            mon._drive_info = info
            if mon.eject_drive():
                self._on_log(f"  ✓ {label} ejected safely (retry)", tag="ok")
                ejected += 1
            else:
                still_failed = True
                self._on_log(
                    f"  ✗ Could not eject {label} — it is still mounted/in "
                    "use. Eject it manually once activity stops.", tag="err")
        self._on_log(
            f"[eject] {ejected}/{total} drive(s) auto-ejected",
            tag="ok" if ejected == total else "warn")
        # Only rescan if at least one drive actually left — a still-mounted
        # drive doesn't need re-listing (that read like phantom re-discovery).
        if ejected > already and not still_failed:
            self.root.after(800, self._do_drive_scan)

    def _manual_eject_hdd(self) -> None:
        if not _HAVE_DIAG or DriveMonitor is None:
            self._on_log("[eject] DriveMonitor not available", tag="warn")
            self._eject_btn.configure(text="Eject HDD ✗")
            return
            
        # Target only the write drive (HDD)
        dest_path = getattr(self, "_hdd_dest_path", None)
        if not dest_path:
            drives = self._scan_external_drives()
            hdd_drives = [d for d in drives if not d["is_sd"]]
            if hdd_drives:
                dest_path = hdd_drives[0]["mount"]
            else:
                self._on_log("[eject] No write/HDD drive registered to eject", tag="warn")
                self._eject_btn.configure(text="Eject HDD ✗")
                return

        mon = DriveMonitor(log=self._on_log)
        try:
            info = mon.classify_drive(dest_path)
        except Exception as exc:
            self._on_log(f"[eject] Failed to classify HDD drive: {exc}", tag="err")
            self._eject_btn.configure(text="Eject HDD ✗")
            return

        if not info.mount_point:
            self._on_log("[eject] HDD drive mount point not resolved", tag="warn")
            self._eject_btn.configure(text="Eject HDD ✗")
            return

        label = getattr(info, "model_name", None) or info.mount_point
        self._on_log(f"  [eject] Manually ejecting write drive {label}...")
        mon._drive_info = info
        ok = mon.eject_drive()
        if ok:
            self._on_log(f"  ✓ {label} ejected safely", tag="ok")
            self._eject_btn.configure(state="disabled", text="Ejected ✓", bg=C["panel"], fg=C["fg_dim"])
        else:
            self._on_log(f"  ✗ Failed to eject {label} — may still be in use", tag="err")
            self._eject_btn.configure(text="Eject HDD ✗")

    def _finish(self, cancelled: bool = False,
                error: Optional[str] = None,
                phase_status: Optional[Dict[str, str]] = None) -> None:
        self.root.after(0, self._on_finish, cancelled, error,
                        phase_status or {})

    def _on_finish(self, cancelled: bool, error: Optional[str],
                   phase_status: Dict[str, str]) -> None:
        """Wrap up the run.

        Dot painting rules (v4.1.6+):
          * If we have per-phase status from the orchestrator
            (``phase_status``), use it as the source of truth — colour
            each AI dot green (ok), grey (skipped), or red (failed).
            The headline "Pipeline complete ✓" is shown only if NO
            phase failed; otherwise the status bar reports the failures.
          * Without per-phase status (legacy sequential mode), fall back
            to the old behaviour.
        """
        self._running = False
        self._stop_timer()
        self._set_controls(running=False)

        self._eta_total = self._eta_done = 0

        # Auto-eject if enabled and not already done mid-run (sequential mode)
        if self._eject_when_done.get() and not getattr(self, "_auto_eject_done", False):
            self._do_auto_eject()

        # Convert toggle button to Eject HDD button
        self._eject_btn.configure(
            text="Eject HDD",
            command=self._manual_eject_hdd,
            bg=C["panel"],
            fg=C["fg"]
        )
        Tooltip(self._eject_btn, "Attempt manual eject of the read/write destination HDD drive.\nUpdates label to ✗ on failure or disables on success.")
        self._refresh_clock_popover()

        # Always honour phase_status when present, regardless of overall
        # cancelled/error/ok — the user wants honest dots either way.
        if phase_status:
            for phase, st in phase_status.items():
                if phase not in self._dots:
                    continue
                if st == "ok":
                    self._set_dot(phase, "done")
                elif st == "failed":
                    self._set_dot(phase, "error")
                elif st == "skipped":
                    self._set_dot(phase, "skip")  # grey (distinct from pending)
                elif st == "cancelled":
                    if self._dot_state(phase) == "active":
                        self._set_dot(phase, "error")
            # Mark ingest/scan green if AI ran at all (the producer must
            # have succeeded for AI to start).
            for fixed in ("scan", "ingest"):
                if (self._dot_state(fixed) in ("active", "pending")
                        and any(phase_status.values())):
                    self._set_dot(fixed, "done")
        else:
            # Legacy path — no per-phase outcome reported.
            if cancelled:
                pass  # leave dots as they were
            elif error:
                for phase in PHASE_ALL:
                    if self._dot_state(phase) == "active":
                        self._set_dot(phase, "error")
            else:
                for phase in PHASE_ALL:
                    self._set_dot(phase, "done")

        # Status bar text
        if cancelled:
            self._status_var.set("Cancelled — session is resumable.")
        elif error:
            self._status_var.set(f"Error: {error}")
        else:
            failed = [p for p, s in (phase_status or {}).items()
                      if s == "failed"]
            if failed:
                self._status_var.set(
                    f"Pipeline finished with {len(failed)} failed phase(s): "
                    f"{', '.join(failed)}")
            else:
                self._status_var.set("Pipeline complete ✓")
                self.root.title("Batchline v4 — Done ✓")
                # Land the bar exactly on 100%. Per-phase totals are moving
                # estimates (processed + queue depth) during the run, so the
                # live bar can freeze at ~99%; on a clean finish every phase
                # is provably done, so fill it.
                try:
                    self._pbar.set_single(1.0, "Complete ✓")
                    self._pbar_lbl.configure(text="Pipeline complete ✓")
                except Exception:
                    pass

        # Honest end-of-run accounting from the DB: how many previews were
        # ingested vs actually scored/captioned/edge-mapped. This is the only
        # place that reports "incomplete" when ingest outran the AI phases
        # (e.g. on cancel) instead of a misleading "complete ✓".
        self._report_session_summary()

    def _report_session_summary(self) -> None:
        """Log real per-phase counts for the session that just ran and flag it
        complete vs incomplete based on what actually landed in the DB."""
        sid = self._last_session_id
        if sid is None:
            sid = self._resume_sid
        try:
            if not Path(DEFAULT_DB_PATH).exists():
                return
            db = ProcessorDB(DEFAULT_DB_PATH)
            try:
                if sid is None:
                    row = db.conn.execute(
                        "SELECT MAX(session_id) FROM sessions").fetchone()
                    sid = row[0] if row and row[0] is not None else None
                if sid is None:
                    return
                info = db.get_session_resume_info(sid)
            finally:
                db.close()
        except Exception as exc:
            self._log_append(
                f"[report] Could not read session summary: {exc}", tag="warn")
            return

        present   = info.get("present", 0)
        scored    = info.get("scored", 0)
        captioned = info.get("captioned", 0)
        edge      = info.get("edge_mapped", 0)
        missing   = info.get("missing_count", 0)
        name      = info.get("session_name", "")

        self._log_append(
            f"[report] Session {sid} ({name}): {present} previews ingested",
            tag="ok")
        self._log_append(
            f"[report]   scored {scored}/{present}  ·  "
            f"captioned {captioned}/{present}  ·  "
            f"edge maps {edge}/{present}"
            + (f"  ·  {missing} preview(s) missing on disk" if missing else ""),
            tag="dim")

        # A phase the user deliberately skipped shouldn't count as "incomplete".
        skipped_score   = self._skip_score.get()
        skipped_caption = self._skip_caption.get()
        skipped_edge    = self._skip_edge.get()
        incomplete = missing > 0
        if not skipped_score and scored < present:
            incomplete = True
        if not skipped_caption and captioned < present:
            incomplete = True
        if not skipped_edge and edge < present:
            incomplete = True

        if incomplete:
            self._log_append(
                "[report] ⚠ Session INCOMPLETE — more previews ingested than "
                "processed. Resume this session to finish the remaining work.",
                tag="warn")
        else:
            self._log_append(
                "[report] ✓ Session complete — every ingested preview was "
                "processed.", tag="ok")

    # ── progress / log ─────────────────────────────────────────────────────
    def _on_progress(self, phase: str, done: int, total: int,
                     filename: str) -> None:
        self.root.after(0, self._update_progress, phase, done, total,
                        filename)

    def _update_progress(self, phase: str, done: int, total: int,
                         filename: str) -> None:
        self._phase_counts[phase] = done
        self._phase_totals[phase] = total
        # Per-phase start/finish stamps for the dot hover tooltips.
        if phase not in self._phase_started and done > 0:
            self._phase_started[phase] = time.monotonic()
        if total > 0 and done >= total and phase not in self._phase_ended:
            self._phase_ended[phase] = time.monotonic()
            # A finished phase no longer needs a Skip tick offered.
            self._hide_skip_tick(phase)
            # Scorer/captioner done → their ball toggles are pointless now.
            if phase == "scoring":
                self._hide_score_arrow()
            elif phase == "captioning":
                self._hide_caption_arrow()
        # ETA bookkeeping: track the most active AI phase.
        if phase in ("captioning", "scoring", "edge_maps") and total > 0:
            self._eta_phase = phase
            self._eta_done = done
            self._eta_total = total
            self._refresh_clock_popover()
        if phase in self._dots:
            self._set_dot(phase, "done" if done >= total else "active")
        pct = int(done / max(total, 1) * 100)
        short = Path(filename).name if filename else ""
        self._update_dual_bar(phase, done, total, short, pct)
        # Queue depth is reported by the orchestrator via on_queue_depth →
        # _set_queue_depth.  Do NOT overwrite it from progress events; the
        # earlier `min(done, total)` proxy was always wrong (it tracked
        # files-extracted-so-far, not items waiting in the GPU queue).

    # The concurrent pair: GPU captioning fills from the LEFT (blue), CPU
    # edge maps fills from the RIGHT (yellow). When both are live we show
    # both fills so the meeting seam reveals which side is the bottleneck.
    def _frac(self, phase: str) -> float:
        tot = self._phase_totals.get(phase, 0)
        if tot <= 0:
            return 0.0
        return min(1.0, self._phase_counts.get(phase, 0) / tot)

    def _phase_live(self, phase: str) -> bool:
        """A phase counts as 'live' once it has reported any progress and
        isn't finished — i.e. it should contribute to the dual bar."""
        tot = self._phase_totals.get(phase, 0)
        done = self._phase_counts.get(phase, 0)
        return tot > 0 and done > 0 and done < tot

    def _phase_done(self, phase: str) -> bool:
        tot = self._phase_totals.get(phase, 0)
        return tot > 0 and self._phase_counts.get(phase, 0) >= tot

    def _hide_skip_tick(self, phase: str) -> None:
        """Hide a phase's Skip checkbox once that phase has completed."""
        cbs = getattr(self, "_skip_cbs", None)
        if not cbs:
            return
        cb = cbs.get(phase)
        if cb is not None:
            try:
                cb.pack_forget()
            except Exception:
                pass
        self._hidden_skip.add(phase)
        # If every tick is hidden, drop the "Skip:" label too.
        if (len(self._hidden_skip) >= len(cbs)
                and getattr(self, "_skip_lbl", None) is not None):
            try:
                self._skip_lbl.pack_forget()
            except Exception:
                pass

    def _restore_skip_ticks(self) -> None:
        """Re-show all Skip checkboxes in order (start of a new run)."""
        cbs = getattr(self, "_skip_cbs", None)
        if not cbs:
            return
        anchor = self._fire_btn  # skip group sits just left of the 🔥 button
        if getattr(self, "_skip_lbl", None) is not None:
            self._skip_lbl.pack_forget()
            self._skip_lbl.pack(side="left", padx=(0, 2), before=anchor)
        for phase in ("scoring", "captioning", "edge_maps"):
            cb = cbs.get(phase)
            if cb is not None:
                cb.pack_forget()
                cb.pack(side="left", before=anchor)
        self._hidden_skip = set()

    def _ensure_score_arrow(self) -> None:
        """(Re)create the ^/v overlay on the scoring ball if it's missing."""
        c = self._dot_canvas
        if c is None or "scoring" not in self._dots:
            return
        if self._score_arrow_id is not None:
            return
        sc = c.coords(self._dots["scoring"])
        if len(sc) == 4:
            cx = (sc[0] + sc[2]) / 2
            cy = (sc[1] + sc[3]) / 2
            self._score_arrow_id = c.create_text(
                cx, cy, text=self._score_log_mode.get(),
                fill="#000000", font=("Sans", 9, "bold"))
            self._dot_phase_by_id[self._score_arrow_id] = "scoring"

    def _hide_score_arrow(self) -> None:
        """Remove the ^/v overlay from the scoring ball (scorer is done —
        switching log verbosity has no effect on new batches anymore)."""
        if (self._dot_canvas is not None
                and self._score_arrow_id is not None):
            try:
                self._dot_canvas.delete(self._score_arrow_id)
            except Exception:
                pass
            self._dot_phase_by_id.pop(self._score_arrow_id, None)
            self._score_arrow_id = None

    def _hide_caption_arrow(self) -> None:
        """Remove the ^/· overlay from the captioning ball (done)."""
        if (self._dot_canvas is not None
                and self._caption_arrow_id is not None):
            try:
                self._dot_canvas.delete(self._caption_arrow_id)
            except Exception:
                pass
            self._dot_phase_by_id.pop(self._caption_arrow_id, None)
            self._caption_arrow_id = None

    def _update_dual_bar(self, phase: str, done: int, total: int,
                         short: str, pct: int) -> None:
        # Dual layout applies only to the concurrent pair (captioning ∥
        # edge_maps) and only while at least one of the two is still
        # running. The moment both finish — or any OTHER phase reports —
        # we fall back to the classic single bar.
        cap_started = self._phase_totals.get("captioning", 0) > 0
        edge_started = self._phase_totals.get("edge_maps", 0) > 0
        pair_active = (cap_started and edge_started
                       and not (self._phase_done("captioning")
                                and self._phase_done("edge_maps")))
        reporting_pair = phase in ("captioning", "edge_maps")

        # INGEST ∥ FIRST_AI_PHASE chase view: ingest = light blue (back), first_ai_phase =
        # blue (front) chasing it. First AI phase streams during ingest, starting
        # ~20% once the batch threshold is met, then races up to ingest.
        # Both fill left→right and reach 100% together. No jumping, no dual.
        sched_order = getattr(self, "_scheduled_ai_order", ["scoring", "captioning", "edge_maps"])
        first_ai_phase = sched_order[0] if len(sched_order) > 0 else "scoring"
        second_ai_phase = sched_order[1] if len(sched_order) > 1 else "captioning"

        if (phase in ("ingest", first_ai_phase)
                and not pair_active
                and not self._phase_done(second_ai_phase)):
            ing_tot = self._phase_totals.get("ingest", 0)
            ing_done = self._phase_counts.get("ingest", 0)
            ai_tot = self._phase_totals.get(first_ai_phase, 0)
            ai_done = self._phase_counts.get(first_ai_phase, 0)
            # Use the larger known total as the common denominator so both
            # fractions share one scale and converge at 100%.
            denom = max(ing_tot, ai_tot, 1)
            back = ing_done / denom
            front = ai_done / denom
            
            # Use short/clean user-facing name for first AI phase
            first_ai_name = PHASE_BAR_NAME.get(first_ai_phase, first_ai_phase)
            
            self._pbar.set_chase(
                back, front,
                f"ingest {int(back*100)}%  ·  {first_ai_name} {int(front*100)}%")
            self._pbar_lbl.configure(
                text=f"ingest {ing_done}/{ing_tot or '?'}  ∥  "
                     f"{first_ai_name} {ai_done}/{ai_tot or '?'}  "
                     f"(light=ingest, blue={first_ai_name})")
            return

        if pair_active and reporting_pair:
            lf = self._frac("captioning")
            rf = self._frac("edge_maps")
            ll = f"GPU cap {int(lf*100)}%"
            rl = f"HED {int(rf*100)}%"
            self._pbar.set_dual(lf, rf, ll, rl)
            # Headline label shows the meeting/lead diagnostic.
            gap = lf - (1.0 - rf)
            if lf + rf >= 1.0:
                diag = "met"
            elif gap > 0:
                diag = "Florence ahead"
            else:
                diag = "HED ahead"
            self._pbar_lbl.configure(
                text=f"captioning {int(lf*100)}%  ∥  HED "
                     f"{int(rf*100)}%   ({diag})")
            self.root.title(
                f"Batchline v4 — caption {int(lf*100)}% ∥ HED "
                f"{int(rf*100)}%")
        else:
            name = PHASE_BAR_NAME.get(phase, phase)
            self._pbar.set_single(done / max(total, 1),
                                  f"{name} {pct}%")
            self._pbar_lbl.configure(text=f"{name}  {done}/{total}  {short}")
            self.root.title(f"Batchline v4 — {name} {pct}%")

    def _on_log(self, msg: str, tag: str = "") -> None:
        self._log_queue.put((msg, tag))

    def _drain_log(self) -> None:
        try:
            while True:
                msg, tag = self._log_queue.get_nowait()
                self._log_append(msg, tag=tag)
                if self._running:
                    self._detect_stage(msg)
                self._detect_drive_health(msg)
                self._detect_florence_engaged(msg)
        except queue.Empty:
            pass
        self.root.after(100, self._drain_log)

    def _hw_locked(self) -> bool:
        """Device is locked for the whole run: it's read once at Start and
        baked into the run_batchline() call, so changing it mid-run would
        silently do nothing — lock it to avoid that false affordance."""
        return self._running

    def _hw_locked_florence(self) -> bool:
        """Attn/FP32 only bake in once Florence-2's model object is actually
        constructed (`_detect_florence_engaged`). Scanning, metadata reads,
        and ingest all happen first — often for a long time on a slow SD
        card — and none of that touches Florence, so these stay editable
        until the model load genuinely starts. Locking them on `_running`
        instead (the old bug) froze the whole Hardware popover the instant
        Start was clicked, hours before Florence loaded."""
        return self._florence_engaged

    def _detect_florence_engaged(self, msg: str) -> None:
        if self._florence_engaged:
            return
        low = msg.lower()
        if "[captioner] loading" in low or "[captioner] ready" in low:
            self._florence_engaged = True
            # If the popover happens to be open, lock its controls live.
            for attr in ("_attn_toggle", "_fp32_toggle"):
                tog = getattr(self, attr, None)
                if tog is not None:
                    try:
                        tog.set_enabled(False)
                    except Exception:
                        pass
            cb = getattr(self, "_device_cb", None)
            if cb is not None:
                try:
                    cb.configure(state="disabled")
                except Exception:
                    pass

    def _detect_drive_health(self, msg: str) -> None:
        """The DriveMonitor reports SMART/health problems only through the log
        callback (it sets ``health_alert`` on itself but nothing reads it).
        Catch its failure markers here and flip the header diag dot red so a
        problem is visible even after the line scrolls away."""
        low = msg.lower()
        is_alert = (
            ("[health]" in low and ("⚠" in msg or "concern" in low
                                    or "unhealthy" in low or "warning" in low))
            or "drive fail" in low
            or "smart degraded" in low
        )
        if not is_alert:
            return
        dot = getattr(self, "_diag_dot", None)
        if dot is not None:
            try:
                dot.configure(fg=C["err"])
            except Exception:
                pass

    # ── stage detection + checkpoints ──────────────────────────────────
    # Map a substring found in a log line → (stage label, is_checkpoint).
    # First match wins; order matters (most specific first).
    _STAGE_RULES = [
        ("Streaming phase 'scoring' complete", "Florence-2 (captioning)"),
        ("[captioner] Ready",                  "Florence-2 (captioning)"),
        ("[captioner] Loading",                "Loading Florence-2…"),
        ("Concurrent roster phases",           "Florence-2 ∥ Edge maps"),
        ("[edge] Loading",                     "Florence-2 ∥ Edge maps"),
        ("Streaming phase 'scoring'",          "Ingest + Scoring"),
        ("[scorer] Loading",                   "Ingest + Scoring"),
        ("READY for batch mode",               "Batching started"),
        ("first preview extracted OK",         "Ingesting"),
        ("Ingesting    :",                     "Ingesting"),
        ("RAW files",                          "Scanning source"),
        ("Calibrat",                           "Calibrating hardware"),
    ]
    # Stages that should be pinned as a timeline checkpoint (with ETA where
    # it makes sense).  Mapped to a friendly checkpoint label.
    _CHECKPOINT_LABELS = {
        "Batching started":            "Batching started",
        "Ingest + Scoring":            "Scoring started",
        "Florence-2 (captioning)":     "Florence-2 started",
        "Florence-2 ∥ Edge maps":      "Edge maps started",
    }

    def _detect_stage(self, msg: str) -> None:
        for needle, stage in self._STAGE_RULES:
            if needle in msg:
                if stage != self._stage_var.get():
                    self._set_stage(stage)
                break

    def _set_stage(self, stage: str) -> None:
        self._stage_var.set(stage)
        self._status_var.set(stage + "…")
        self._refresh_clock_popover()

    # Sentinels the caption-cleaner diagnostic wraps around removed/changed
    # characters so the GUI can render exactly those spans green inline.
    GREEN_OPEN = "\x01"
    GREEN_CLOSE = "\x02"

    def _log_append(self, msg: str, tag: str = "") -> None:
        # Inline green spans (caption-cleaner diagnostic).
        if self.GREEN_OPEN in msg:
            self._log_append_green_spans(msg, base_tag=tag or "dim")
            return
        if not tag:
            low = msg.lower()
            if "error" in low or "✗" in low:
                tag = "err"
            elif "warn" in low or "⚠" in low:
                tag = "warn"
            elif "✓" in low or "complete" in low:
                tag = "ok"
            elif msg.startswith("  ") or msg.startswith("["):
                tag = "dim"
        self._log_text.configure(state="normal")
        self._log_text.insert(
            "end", msg if msg.endswith("\n") else msg + "\n",
            tag if tag else ())
        self._log_autoscroll()
        self._log_text.configure(state="disabled")

    def _log_append_green_spans(self, msg: str, base_tag: str = "dim") -> None:
        """Render a line where text wrapped in GREEN_OPEN…GREEN_CLOSE is
        coloured green, the rest in `base_tag`. Markers are stripped."""
        self._log_text.configure(state="normal")
        i = 0
        in_green = False
        buf = ""
        for ch in msg:
            if ch == self.GREEN_OPEN:
                if buf:
                    self._log_text.insert("end", buf, base_tag)
                    buf = ""
                in_green = True
            elif ch == self.GREEN_CLOSE:
                if buf:
                    self._log_text.insert("end", buf, "green")
                    buf = ""
                in_green = False
            else:
                buf += ch
        if buf:
            self._log_text.insert("end", buf, "green" if in_green else base_tag)
        self._log_text.insert("end", "\n")
        self._log_autoscroll()
        self._log_text.configure(state="disabled")

    def _log_clear(self) -> None:
        self._log_text.configure(state="normal")
        self._log_text.delete("1.0", "end")
        self._log_text.configure(state="disabled")

    # ── confirm callback (cross-thread dialog) ─────────────────────────────
    def _confirm_callback(self, message: str,
                          default_yes: bool = True) -> bool:
        result = [default_yes]
        event = threading.Event()
        def _ask() -> None:
            result[0] = messagebox.askyesno("Confirm", message,
                                             parent=self.root)
            event.set()
        self.root.after(0, _ask)
        event.wait(timeout=120)
        return result[0]

    # ── timer ──────────────────────────────────────────────────────────────
    def _start_timer(self) -> None:
        self._start_time = time.monotonic()
        self._timer_running = True
        self._tick_timer()

    def _tick_timer(self) -> None:
        if not self._timer_running:
            return
        elapsed = time.monotonic() - self._start_time
        h, rem = divmod(int(elapsed), 3600)
        m, s = divmod(rem, 60)
        self._elapsed_var.set(f"⏱ {h:02d}:{m:02d}:{s:02d}")
        self.root.after(1000, self._tick_timer)

    def _stop_timer(self) -> None:
        self._timer_running = False

    # ── hardware & creativity settings popovers (v4.1.9) ─────────────────
    def _toggle_hardware_popover(self) -> None:
        if hasattr(self, "_hw_popover") and self._hw_popover is not None and self._hw_popover.winfo_exists():
            self._hw_popover.destroy()
            self._hw_popover = None
            return
        if hasattr(self, "_creativity_popover") and self._creativity_popover is not None and self._creativity_popover.winfo_exists():
            self._creativity_popover.destroy()
            self._creativity_popover = None
        self._build_hardware_popover()

    def _build_hardware_popover(self) -> None:
        pop = tk.Toplevel(self.root)
        pop.wm_overrideredirect(True)
        pop.configure(bg=C["border"])
        self._hw_popover = pop
        
        self.root.update_idletasks()
        btn = self._hw_btn
        x = btn.winfo_rootx()
        y = btn.winfo_rooty() - 130
        pop.wm_geometry(f"+{max(x, self.root.winfo_rootx() + 8)}+{y}")

        inner = tk.Frame(pop, bg=C["panel"])
        inner.pack(padx=1, pady=1, fill="both")
        
        # Device
        row1 = tk.Frame(inner, bg=C["panel"])
        row1.pack(fill="x", padx=12, pady=(10, 4))
        tk.Label(row1, text="Device: ", bg=C["panel"], fg=C["fg"], font=("Sans", 8, "bold"), width=8, anchor="w").pack(side="left")
        _locked = self._hw_locked()
        self._device_cb = ttk.Combobox(row1, textvariable=self._device_var,
                                        values=["auto", "cuda", "hip", "cpu"],
                                        width=8, state="disabled" if _locked else "readonly")
        self._device_cb.pack(side="left")
        
        # Attn
        row2 = tk.Frame(inner, bg=C["panel"])
        row2.pack(fill="x", padx=12, pady=4)
        tk.Label(row2, text="Attn:   ", bg=C["panel"], fg=C["fg"], font=("Sans", 8, "bold"), width=8, anchor="w").pack(side="left")
        self._attn_toggle = ToggleSwitch(
            row2, variable=self._attn_var,
            off_value="eager", on_value="sdpa",
            off_text="eager", on_text="sdpa", width=84)
        self._attn_toggle.pack(side="left")
        _locked_florence = self._hw_locked_florence()
        if _locked_florence:
            self._attn_toggle.set_enabled(False)
        Tooltip(self._attn_toggle,
                "Attention kernel for Florence-2.\n"
                "eager  = most compatible (default)\n"
                "sdpa   = faster on modern NVIDIA GPUs")
                
        # FP32
        row3 = tk.Frame(inner, bg=C["panel"])
        row3.pack(fill="x", padx=12, pady=(4, 10))
        tk.Label(row3, text="FP32:   ", bg=C["panel"], fg=C["fg"], font=("Sans", 8, "bold"), width=8, anchor="w").pack(side="left")
        self._fp32_toggle = ToggleSwitch(
            row3, variable=self._force_fp32_var,
            off_value=False, on_value=True,
            off_text="auto", on_text="FP32", width=80)
        self._fp32_toggle.pack(side="left")
        if _locked_florence:
            self._fp32_toggle.set_enabled(False)
        Tooltip(self._fp32_toggle,
                "Florence-2 precision.\n"
                "auto = fp16 on modern CUDA, fp32 on Pascal/CPU\n"
                "FP32 = force float32 on all CUDA GPUs (slower but safer)\n"
                "Locked once Florence-2 has loaded (these bake in at load).")
                
        pop.bind("<FocusOut>", lambda _e: self._toggle_hardware_popover())
        pop.after(50, lambda: pop.focus_force())

    def _toggle_creativity_popover(self) -> None:
        if hasattr(self, "_creativity_popover") and self._creativity_popover is not None and self._creativity_popover.winfo_exists():
            self._creativity_popover.destroy()
            self._creativity_popover = None
            return
        if hasattr(self, "_hw_popover") and self._hw_popover is not None and self._hw_popover.winfo_exists():
            self._hw_popover.destroy()
            self._hw_popover = None
        self._build_creativity_popover()

    def _build_creativity_popover(self) -> None:
        pop = tk.Toplevel(self.root)
        pop.wm_overrideredirect(True)
        pop.configure(bg=C["border"])
        self._creativity_popover = pop
        
        self.root.update_idletasks()
        btn = self._creativity_btn
        x = btn.winfo_rootx()
        y = btn.winfo_rooty() - 100
        pop.wm_geometry(f"+{max(x, self.root.winfo_rootx() + 8)}+{y}")

        inner = tk.Frame(pop, bg=C["panel"])
        inner.pack(padx=1, pady=1, fill="both")
        
        self._preset_lbl = tk.Label(inner, text="Balanced", bg=C["panel"], fg=C["accent"], font=("Sans", 9, "bold"))
        self._preset_lbl.pack(fill="x", padx=12, pady=(10, 4))
        
        self._creativity_scale = tk.Scale(
            inner, from_=1, to=4, orient="horizontal",
            variable=self._creativity_var, showvalue=False,
            bg=C["panel"], fg=C["fg"], highlightthickness=0,
            activebackground=C["accent"], troughcolor=C["border"],
            command=self._on_creativity_slider_changed
        )
        self._creativity_scale.bind("<ButtonRelease-1>", self._on_creativity_slider_released)
        self._creativity_scale.pack(fill="x", padx=12, pady=(4, 10))
        
        val = self._creativity_var.get()
        presets = {
            1: "Exceptionally Boring",
            2: "Balanced",
            3: "Creative",
            4: "Confident Hallucinations"
        }
        self._preset_lbl.configure(text=presets.get(val, "Balanced"))
        
        pop.bind("<FocusOut>", lambda _e: self._toggle_creativity_popover())
        pop.after(50, lambda: pop.focus_force())

    def _on_creativity_slider_changed(self, val) -> None:
        val = int(val)
        presets = {
            1: "Exceptionally Boring",
            2: "Balanced",
            3: "Creative",
            4: "Confident Hallucinations"
        }
        name = presets.get(val, "Balanced")
        if hasattr(self, "_preset_lbl") and self._preset_lbl.winfo_exists():
            self._preset_lbl.configure(text=name)

    def _on_creativity_slider_released(self, event) -> None:
        # Wait a tiny bit for the scale variable to update
        self.root.after(10, self._process_creativity_change)

    def _process_creativity_change(self) -> None:
        val = self._creativity_var.get()
        presets = {
            1: "Exceptionally Boring",
            2: "Balanced",
            3: "Creative",
            4: "Confident Hallucinations"
        }
        old_val = getattr(self, "_last_logged_creativity", 1)
        if val != old_val:
            old_name = presets.get(old_val, "Exceptionally Boring")
            new_name = presets.get(val, "Balanced")
            self._log_append(f"[Creativity] Style preset changed from {old_name} to {new_name}", tag="ok")
            self._last_logged_creativity = val
            self._update_ai_creativity()

    def _update_ai_creativity(self, *args) -> None:
        try:
            import ai_process
        except Exception:
            return
        val = self._creativity_var.get()
        if val == 1:
            ai_process.AI_GEN_PARAMS["do_sample"] = False
            ai_process.AI_GEN_PARAMS["temperature"] = 0.0
            ai_process.AI_GEN_PARAMS["top_k"] = None
            ai_process.AI_GEN_PARAMS["top_p"] = None
        elif val == 2:
            ai_process.AI_GEN_PARAMS["do_sample"] = True
            ai_process.AI_GEN_PARAMS["temperature"] = 0.3
            ai_process.AI_GEN_PARAMS["top_k"] = 40
            ai_process.AI_GEN_PARAMS["top_p"] = 0.90
        elif val == 3:
            ai_process.AI_GEN_PARAMS["do_sample"] = True
            ai_process.AI_GEN_PARAMS["temperature"] = 0.7
            ai_process.AI_GEN_PARAMS["top_k"] = 50
            ai_process.AI_GEN_PARAMS["top_p"] = 0.95
        elif val == 4:
            ai_process.AI_GEN_PARAMS["do_sample"] = True
            ai_process.AI_GEN_PARAMS["temperature"] = 1.2
            ai_process.AI_GEN_PARAMS["top_k"] = 100
            ai_process.AI_GEN_PARAMS["top_p"] = 0.99

    # ── unfolding clock → checkpoint timeline popover ──────────────────
    def _toggle_clock_popover(self) -> None:
        if self._clock_popover is not None and self._clock_popover.winfo_exists():
            self._clock_popover.destroy()
            self._clock_popover = None
            return
        self._build_clock_popover()

    def _build_clock_popover(self) -> None:
        pop = tk.Toplevel(self.root)
        pop.wm_overrideredirect(True)
        pop.configure(bg=C["border"])
        self._clock_popover = pop
        # Position it just above the clock label.
        self.root.update_idletasks()
        x = self._clock_lbl.winfo_rootx() - 200
        y = self._clock_lbl.winfo_rooty() - 8
        pop.wm_geometry(f"+{max(x, self.root.winfo_rootx() + 8)}+{y}")

        inner = tk.Frame(pop, bg=C["panel"])
        inner.pack(padx=1, pady=1, fill="both")
        self._clock_body = tk.Frame(inner, bg=C["panel"])
        self._clock_body.pack(fill="both", padx=12, pady=8)
        # Close on click-away.
        pop.bind("<FocusOut>", lambda _e: self._toggle_clock_popover())
        self._render_clock_body()
        pop.after(50, lambda: pop.focus_force())

    def _refresh_clock_popover(self) -> None:
        if (self._clock_popover is not None
                and self._clock_popover.winfo_exists()):
            self._render_clock_body()

    def _render_clock_body(self) -> None:
        """Compact live readout: elapsed + current stage + rough ETA.
        (Checkpoint timeline removed — the clock is just a clickable
        elapsed/stage display now.)"""
        body = getattr(self, "_clock_body", None)
        if body is None or not body.winfo_exists():
            return
        for w in body.winfo_children():
            w.destroy()
        elapsed = self._elapsed_var.get() or "—"
        tk.Label(body, text=f"Elapsed:  {elapsed}", bg=C["panel"],
                 fg=C["accent"], font=("Monospace", 9), anchor="w").pack(
                     fill="x")
        tk.Label(body, text=f"Stage:    {self._stage_var.get()}",
                 bg=C["panel"], fg=C["fg"], font=("Sans", 8),
                 anchor="w").pack(fill="x")
        eta = self._estimate_eta_str()
        if eta:
            tk.Label(body, text=eta, bg=C["panel"], fg=C["warn"],
                     font=("Sans", 8), anchor="w").pack(fill="x")

    def _estimate_eta_str(self) -> str:
        """Best-effort ETA from live throughput. Intentionally rough."""
        if not self._running or self._eta_total <= 0 or self._eta_done <= 0:
            return ""
        if self._eta_done >= self._eta_total:
            return ""
        elapsed = time.monotonic() - (self._phase_started.get(
            self._eta_phase, self._start_time) or self._start_time)
        if elapsed <= 0:
            return ""
        per_item = elapsed / max(self._eta_done, 1)
        remaining = (self._eta_total - self._eta_done) * per_item
        h, rem = divmod(int(remaining), 3600)
        m, s = divmod(rem, 60)
        return (f"~ETA {h:02d}:{m:02d}:{s:02d} left  "
                f"({self._eta_phase}: {self._eta_done}/{self._eta_total}, "
                f"rough)")

    # ── phase dot helpers ──────────────────────────────────────────────────
    def _set_dot(self, phase: str, state: str) -> None:
        if self._dot_canvas is None or phase not in self._dots:
            return
        fill_map = {
            "pending": C["pending"], "active": C["accent"],
            "done": C["ok"], "error": C["err"], "skip": C["fg_dim"],
            "gpu": C["gpu"], "cpu": C["cpu"],
        }
        self._dot_canvas.itemconfigure(
            self._dots[phase],
            fill=fill_map.get(state, C["pending"]))
        for t in self._dot_canvas.gettags(self._dots[phase]):
            if t.startswith("state_"):
                self._dot_canvas.dtag(self._dots[phase], t)
        self._dot_canvas.addtag_withtag(f"state_{state}", self._dots[phase])

    def _dot_state(self, phase: str) -> str:
        if self._dot_canvas is None or phase not in self._dots:
            return "pending"
        for t in self._dot_canvas.gettags(self._dots[phase]):
            if t.startswith("state_"):
                return t[6:]
        return "pending"

    def _reset_dots(self) -> None:
        for phase in PHASE_ALL:
            self._set_dot(phase, "pending")
        self._reposition_score_arrow()
        self._pbar.reset()
        self._pbar_lbl.configure(text="")
        self.root.title("Batchline v4 — Concurrent RAW Pipeline")
        if self._queue_lbl is not None:
            self._queue_lbl.configure(text="Queue: 0")
        if self._phase_order_lbl is not None:
            self._phase_order_lbl.configure(text="")

    # ── controls state ─────────────────────────────────────────────────────
    def _set_controls(self, running: bool) -> None:
        if running:
            self._start_btn.configure(state="disabled")
            # Pause only works in sequential mode (the concurrent pipeline
            # has no pause hook yet — would need to plumb threading.Event
            # through producer + GPU worker. Disabling avoids silent no-op.)
            if getattr(self, "_batch_active", False):
                self._pause_btn.configure(state="disabled",
                                          text="⏸  Pause (n/a in batch)")
            else:
                self._pause_btn.configure(state="normal",
                                          text="⏸  Pause (F6)")
            self._cancel_btn.configure(state="normal")
            self._browse_btn.configure(state="disabled")
            if getattr(self, "_device_cb", None) is not None:
                try:
                    if self._device_cb.winfo_exists():
                        self._device_cb.configure(state="disabled")
                except Exception:
                    pass
            # Rescan during a run only slows the disk further — disable it.
            if getattr(self, "_rescan_btn", None) is not None:
                self._rescan_btn.configure(state="disabled")
            # Benchmark hammers the disk — disable while ingesting.
            if getattr(self, "_bench_btn", None) is not None:
                self._bench_btn.configure(state="disabled")
            # Attn toggle + Concurrent fire button are config-only; lock them.
            if getattr(self, "_attn_toggle", None) is not None:
                try:
                    if self._attn_toggle.winfo_exists():
                        self._attn_toggle.set_enabled(False)
                except Exception:
                    pass
            if getattr(self, "_fp32_toggle", None) is not None:
                try:
                    if self._fp32_toggle.winfo_exists():
                        self._fp32_toggle.set_enabled(False)
                except Exception:
                    pass
            if getattr(self, "_fire_btn", None) is not None:
                self._fire_btn.configure(state="disabled")
        else:
            self._start_btn.configure(state="normal")
            self._pause_btn.configure(state="disabled",
                                       text="⏸  Pause (F6)")
            self._cancel_btn.configure(state="disabled")
            self._browse_btn.configure(state="normal")
            if getattr(self, "_device_cb", None) is not None:
                try:
                    if self._device_cb.winfo_exists():
                        self._device_cb.configure(state="readonly")
                except Exception:
                    pass
            if getattr(self, "_rescan_btn", None) is not None:
                self._rescan_btn.configure(state="normal")
            if getattr(self, "_bench_btn", None) is not None:
                self._bench_btn.configure(state="normal")
            if getattr(self, "_attn_toggle", None) is not None:
                try:
                    if self._attn_toggle.winfo_exists():
                        self._attn_toggle.set_enabled(True)
                except Exception:
                    pass
            if getattr(self, "_fp32_toggle", None) is not None:
                try:
                    if self._fp32_toggle.winfo_exists():
                        self._fp32_toggle.set_enabled(True)
                except Exception:
                    pass
            if getattr(self, "_fire_btn", None) is not None:
                self._fire_btn.configure(state="normal")

    # ── utility actions ────────────────────────────────────────────────────
    def _export_log(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Export Log", defaultextension=".txt",
            filetypes=[("Text", "*.txt"), ("All", "*.*")],
            initialdir=str(SCRIPT_DIR),
            initialfile=f"batchline_{datetime.now():%Y%m%d_%H%M%S}.txt")
        if not path:
            return
        self._log_text.configure(state="normal")
        content = self._log_text.get("1.0", "end")
        self._log_text.configure(state="disabled")
        try:
            with open(path, "w") as fh:
                fh.write(content)
            self._log_append(f"  Log exported → {path}", tag="ok")
        except Exception as exc:
            messagebox.showerror("Export error", str(exc))

    # ── close ──────────────────────────────────────────────────────────────
    def _on_close(self) -> None:
        if self._running:
            if messagebox.askyesno(
                    "Confirm Exit",
                    "Processing is running.\n\n"
                    "Progress is saved and can be resumed.\n"
                    "Cancel and exit?"):
                self._cancel.set()
                self._holder.resume()
                self.root.after(800, self.root.destroy)
            return
        self.root.destroy()


# ════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ════════════════════════════════════════════════════════════════════════════
def main() -> int:
    root = tk.Tk()
    BatchlineGUI(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
