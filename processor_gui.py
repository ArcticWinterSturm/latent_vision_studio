#!/usr/bin/env python3
# =============================================================================
# processor_gui.py — SDhopper v3 GUI Front-End (Linux-native)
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
"""
processor_gui.py — Graphical User Interface for SDhopper v3 Pipeline

=============================================================================
                          ARCHITECTURE OVERVIEW
=============================================================================
This module implements the native Tkinter graphical user interface (GUI) for the
Processor Pipeline. It provides an intuitive, dark-themed control center to orchestrate
source selection, monitor drive health, and visualize phase-by-phase pipeline progress.

=============================================================================
                       THREADING & EVENT LOOP SAFETY
=============================================================================
In graphical applications, executing blocking I/O or GPU operations on the main
event loop freezes the UI, yielding an unresponsive "grey-screen" window.
To prevent this, this module adopts a strict multi-threaded architecture:
  1. Main Thread (GUI Loop): Runs the Tkinter event loop. This thread is
     exclusively responsible for all UI component modifications, redraws, and mouse/keyboard
     event processing. No blocking operations are allowed here.
  2. Worker Thread (Pipeline Engine): Spawns sequentially when a run is initiated.
     This thread executes the high-latency operations of `LocalProcessorEngine` and
     `AIProcessorEngine`.

=============================================================================
                  INTER-THREAD COMMUNICATION PROTOCOLS
=============================================================================
Since Tkinter is not thread-safe, any direct modification of UI widgets from the
Worker Thread will trigger race conditions or segment faults. Three dedicated pathways
are established for secure inter-thread communication:
  - Progress Pathway: The worker thread updates status values inside shared variables
    and schedules redraw events back to the main thread via:
      `root.after(0, self._update_progress)`
  - Logging Pathway: Log lines are pushed into a thread-safe `queue.Queue()`. The main thread
    executes a recursive polling function (`_drain_log()`) every 100 milliseconds using
    `root.after(100)`, safely inserting text logs into the UI text container.
  - Pause / Cancel Synchronization: Thread suspension is managed via `threading.Event`.
    When the user clicks "Pause", the GUI sets the pause event. The worker periodically checks
    this event at designated execution boundaries and blocks via `_pause.wait()`.
    
    CRITICAL Deadlock Avoidance:
    If a user clicks "Cancel" while the engine is paused, the worker would remain suspended
    indefinitely. To prevent this, the GUI thread ALWAYS triggers `holder.resume()` immediately
    before signaling the cancel event, waking the worker thread so it can clean up and terminate
    safely.

=============================================================================
                      SQLITE CONNECTION SERIALIZATION
=============================================================================
SQLite default configurations restrict database handles to the thread that initialized
them. To prevent "Database locked" or thread-access violations:
  - Pre-flight stage: The GUI opens `ProcessorDB` on the main thread to populate the
    session picker dialog.
  - Spawn stage: The GUI completely closes all its active `ProcessorDB` connections
    BEFORE spawning the worker thread.
  - Execution stage: The worker thread opens its own separate, thread-local connections to
    the database during processing.
  - Termination stage: After the worker thread exits, the GUI thread safely re-opens its
    telemetry connection to display results and update tables.
"""
from __future__ import annotations

import os
import queue
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

# ════════════════════════════════════════════════════════════════════════════
# PIPELINE IMPORTS — graceful degradation if a sibling is absent
# ════════════════════════════════════════════════════════════════════════════
SCRIPT_DIR = Path(__file__).resolve().parent

try:
    from local_processor import (
        LocalProcessorEngine, ProcessorDB, SessionSummary,
        DEFAULT_DB_PATH, DEFAULT_PREVIEW_ROOT, MODEL_PT_PATH,
        DEFAULT_HASH_ALGO, DEFAULT_VERIFY_RATIO, HesitancyCleaner,
        DEFAULT_HESITANCY_PATH,
    )
    _HAVE_LOCAL = True
    _LOCAL_ERR = ""
except Exception as exc:
    _HAVE_LOCAL = False
    _LOCAL_ERR = str(exc)
    DEFAULT_DB_PATH = SCRIPT_DIR / "ingest.db"
    DEFAULT_PREVIEW_ROOT = SCRIPT_DIR / "previews"
    MODEL_PT_PATH = SCRIPT_DIR / "model.pt"
    DEFAULT_HASH_ALGO = "sha256"
    DEFAULT_VERIFY_RATIO = 0.15
    DEFAULT_HESITANCY_PATH = SCRIPT_DIR.parent / "hesitancy.txt"

try:
    from ai_process import (
        AIProcessorEngine, AIConfig, _pick_device,
        DEFAULT_SCORE_BATCH, DEFAULT_CAPTION_BATCH, DEFAULT_EDGE_BATCH,
    )
    _HAVE_AI = True
    _AI_ERR = ""
except Exception as exc:
    _HAVE_AI = False
    _AI_ERR = str(exc)
    DEFAULT_SCORE_BATCH = 32
    DEFAULT_CAPTION_BATCH = 8
    DEFAULT_EDGE_BATCH = 16
    def _pick_device(requested: str) -> str:  # type: ignore[misc]
        return "cpu"

try:
    from hdd_diagnostics import DriveMonitor
    _HAVE_DIAG = True
except Exception:
    DriveMonitor = None  # type: ignore[assignment]
    _HAVE_DIAG = False

# ════════════════════════════════════════════════════════════════════════════
# VENV DETECTION — warn if running in base Python while a venv exists.
# Cross-platform: checks Windows (venv\Scripts\python.exe) AND POSIX
# (venv/bin/python3). Mirrors batchline_gui.py's detection so this older
# GUI also tells Windows users to switch to the venv.
# ════════════════════════════════════════════════════════════════════════════
import sys as _sys
_VENV_DIR = SCRIPT_DIR / "venv"
_VENV_PYTHON_CANDIDATES = (
    _VENV_DIR / "Scripts" / "python.exe",   # Windows
    _VENV_DIR / "Scripts" / "pythonw.exe",  # Windows GUI
    _VENV_DIR / "bin" / "python3",          # POSIX
    _VENV_DIR / "bin" / "python",           # POSIX fallback
)
_VENV_PYTHON = next((p for p in _VENV_PYTHON_CANDIDATES if p.exists()),
                    _VENV_PYTHON_CANDIDATES[0])
_IN_VENV = (
    hasattr(_sys, "real_prefix")  # virtualenv
    or (hasattr(_sys, "base_prefix") and _sys.base_prefix != _sys.prefix)  # venv
)
if not _IN_VENV and any(p.exists() for p in _VENV_PYTHON_CANDIDATES):
    print()
    print("=" * 60)
    print("  WARNING: Running in base Python, but a venv was detected.")
    print(f"  Venv:   {_VENV_DIR}")
    print(f"  Python: {_sys.executable}")
    print()
    print("  AI dependencies (torch, transformers, etc.) are installed")
    print("  in the venv, NOT in the base Python environment.")
    print()
    print("  You're not in the venv. Activate it and restart:")
    if os.name == "nt":
        print(f"    {_VENV_DIR}\\Scripts\\activate.bat")
        print(f"    python processor_gui.py")
        print()
        print("  Or simpler: double-click Batchline.bat in this folder.")
        print("  (The installer created it to launch from the venv.)")
    else:
        print(f"    source {_VENV_DIR}/bin/activate")
        print(f"    python3 processor_gui.py")
    print("=" * 60)
    print()

# ════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ════════════════════════════════════════════════════════════════════════════
_SIBLINGS = ["local_processor.py", "ai_process.py", "processor_gui.py"]

PHASE_ORDER = [
    "scan", "ingest",
    "scoring", "captioning", "edge_maps",
]
PHASE_LABELS = [
    "Scan", "Ingest",
    "Score", "Caption", "Edge",
]
AI_PHASE_START = 2

# ── Dark theme palette ────────────────────────────────────────────────────
C: Dict[str, str] = {
    "bg":      "#1e1e1e",
    "panel":   "#252526",
    "border":  "#3e3e42",
    "fg":      "#d4d4d4",
    "fg_dim":  "#888888",
    "accent":  "#569cd6",
    "ok":      "#4ec9b0",
    "err":     "#f44747",
    "warn":    "#dcdcaa",
    "pending": "#444444",
    "entry":   "#3c3c3c",
}

_DOT_FILL = {
    "pending": C["pending"], "active": C["accent"],
    "done": C["ok"], "error": C["err"], "skip": C["fg_dim"],
}
_DOT_R = 8
_DOT_SPACING = 80


# ════════════════════════════════════════════════════════════════════════════
# SESSION PICKER DIALOG
# ════════════════════════════════════════════════════════════════════════════
class SessionPickerDialog(tk.Toplevel):
    """Modal dialog listing sessions with pending work.
    result == None  → closed without choice
    result == -1    → user chose "Start Fresh"
    result == <int> → session_id to resume
    """

    def __init__(self, parent: tk.Tk, sessions: List[dict]) -> None:
        super().__init__(parent)
        self.title("Resume Session")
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
        tk.Label(self, text=f"  {len(sessions)} session(s) with pending work:",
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

        # Auto-select the first (or only) session
        children = self._tree.get_children()
        if children:
            self._tree.selection_set(children[0])
            self._tree.focus(children[0])
            if len(children) == 1:
                # Single session: auto-resume it after dialog opens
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
                         activebackground=C["border"], activeforeground=C["fg"])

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
# ENGINE HOLDER — thread-safe pause / resume / cancel delegation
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
# MAIN WINDOW
# ════════════════════════════════════════════════════════════════════════════
class ProcessorGUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("Batchline — Processor Pipeline")
        root.configure(bg=C["bg"])
        root.minsize(860, 620)

        self._source_var = tk.StringVar()
        self._status_var = tk.StringVar(value="Ready.")
        self._device_var = tk.StringVar(value="auto")
        self._elapsed_var = tk.StringVar(value="")
        self._skip_score = tk.BooleanVar(value=False)
        self._skip_caption = tk.BooleanVar(value=False)
        self._skip_edge = tk.BooleanVar(value=False)
        self._eject_when_done = tk.BooleanVar(value=False)

        self._log_queue: queue.Queue = queue.Queue()
        self._cancel = threading.Event()
        self._holder = _EngineHolder()
        self._running = False
        self._resume_sid: Optional[int] = None
        self._drive_monitor: Optional[Any] = None
        self._timer_running = False
        self._start_time = 0.0

        # SDhopper mode state
        self._sd_mode_active: bool = False
        self._hdd_dest_path: Optional[str] = None
        self._hdd_dest_monitor: Optional[Any] = None

        self._dots: Dict[str, int] = {}
        self._dot_labels: Dict[str, int] = {}  # canvas text IDs
        self._phase_idx = {p: i for i, p in enumerate(PHASE_ORDER)}
        self._dot_canvas: Optional[tk.Canvas] = None

        self._apply_style()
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

        self._pbar = ttk.Progressbar(self.root, orient="horizontal",
                                      mode="determinate", maximum=100)
        self._pbar.pack(fill="x", padx=8, pady=(2, 0))

        self._pbar_lbl = ttk.Label(self.root, text="",
                                    foreground=C["fg_dim"], font=("Sans", 8))
        self._pbar_lbl.pack(anchor="w", padx=8)

        self._build_log()

        tk.Frame(self.root, height=1, bg=C["border"]).pack(fill="x")
        sf = tk.Frame(self.root, bg=C["bg"])
        sf.pack(fill="x", padx=8, pady=2)
        ttk.Label(sf, textvariable=self._status_var,
                  foreground=C["fg_dim"], font=("Sans", 8)).pack(
                      side="left")
        ttk.Label(sf, textvariable=self._elapsed_var,
                  foreground=C["accent"], font=("Monospace", 9)).pack(
                      side="right")

    def _build_header(self) -> None:
        h = tk.Frame(self.root, bg=C["panel"])
        h.pack(fill="x")
        tk.Label(h, text="Batchline — Processor Pipeline",
                 bg=C["panel"], fg=C["fg"], font=("Sans", 11, "bold"),
                 padx=12, pady=6).pack(side="left")

        for name in _SIBLINGS:
            exists = (SCRIPT_DIR / name).exists()
            tk.Label(h, text=f"{'✓' if exists else '✗'} {name}",
                     bg=C["panel"], fg=C["ok"] if exists else C["err"],
                     font=("Monospace", 8), padx=6).pack(side="left")

        if _HAVE_DIAG:
            tk.Label(h, text="⬤ diag", bg=C["panel"], fg=C["fg_dim"],
                     font=("Monospace", 8), padx=6).pack(side="right")

    # ── drive detection panel ──────────────────────────────────────────────
    def _build_drive_panel(self) -> None:
        """Create the removable-drive detection panel (emoji + info + buttons)."""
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

        self._drive_panel = tk.Frame(outer, bg=C["panel"],
                                      highlightbackground=C["border"],
                                      highlightthickness=1)
        self._drive_panel.pack(fill="x", pady=(2, 0))

        # Placeholder shown when no drives are found
        self._no_drives_lbl = tk.Label(
            self._drive_panel,
            text="  No removable drives detected — insert SD card or connect drive",
            bg=C["panel"], fg=C["fg_dim"], font=("Sans", 8),
            anchor="w", padx=8, pady=6)
        self._no_drives_lbl.pack(fill="x")

    def _rescan_drives(self) -> None:
        """Trigger a drive rescan (button callback)."""
        self._log_append("[scan] Rescanning drives…", tag="dim")
        self.root.after(50, self._do_drive_scan)

    def _do_drive_scan(self) -> None:
        """Run the scan and populate the panel."""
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
        """Find all mounted removable/USB block devices under /media, /run/media."""
        if not _HAVE_DIAG or DriveMonitor is None:
            return []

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

        # Detect root device so we can filter it out
        root_dev = ""
        try:
            out = subprocess.check_output(
                ["findmnt", "-n", "-o", "SOURCE", "/"],
                text=True, timeout=3).strip()
            # /dev/sda2 → /dev/sda
            import re as _re
            m = _re.match(r"(/dev/(?:sd|hd|vd|nvme\d+n)\w+?)\d*$", out)
            if m:
                root_dev = m.group(1)
        except Exception:
            pass

        mon = DriveMonitor(log=lambda *a: None)
        seen_parents: dict = {}  # parent_device → first mount entry

        for mp, label in mounts:
            try:
                if not os.path.isdir(mp):
                    continue
                try:
                    os.stat(mp)
                except OSError:
                    continue

                info = mon.classify_drive(mp)

                # Skip stale/unmounted/unreachable drives
                if not info.device_path or not os.path.exists(info.device_path):
                    continue

                # Skip the root filesystem's physical device
                if root_dev and info.parent_device == root_dev:
                    continue

                # Skip non-removable, non-SD internal drives (SSDs, NVMe)
                # Only monitor: removable USB drives, SD cards, and mechanical HDDs
                if not info.is_sd_card and not info.is_removable:
                    if info.drive_type in ("SSD", "NVMe"):
                        continue
                    # Also skip if the rotational flag says non-mechanical
                    if info.rotational is False:
                        continue

                # Deduplicate: if we already have a mount from this parent
                # device, keep the one with the more useful label
                parent = info.parent_device
                if parent in seen_parents:
                    # Prefer mounts with recognisable labels over UUIDs
                    existing = seen_parents[parent]
                    if (len(label) < len(existing["label"])
                            and not label.startswith(("e", "c", "0", "1"))):
                        # New label looks more human-readable, replace
                        drives.remove(existing)
                    else:
                        continue

                # Pick emoji based on drive classification
                if info.is_sd_card:
                    emoji = "📷"
                elif info.drive_type == "HDD":
                    emoji = "💽"
                elif info.drive_type in ("SSD", "NVMe"):
                    emoji = "💾"
                else:
                    emoji = "📀"

                cap_gb = (round(info.capacity_bytes / (1024**3), 1)
                          if info.capacity_bytes else 0)

                entry = {
                    "mount": mp,
                    "label": label,
                    "emoji": emoji,
                    "type": info.drive_type or "USB",
                    "size_gb": cap_gb,
                    "fs": info.filesystem or "?",
                    "model": info.model_name or "",
                    "is_sd": info.is_sd_card,
                    "info": info,
                    "monitor": mon,
                }
                drives.append(entry)
                seen_parents[parent] = entry
            except Exception:
                pass

        # Sort: SD cards first, then by label
        drives.sort(key=lambda d: (not d["is_sd"], d["label"]))
        return drives

    def _populate_drives(self, drives: list) -> None:
        """Fill the drive panel with detected drive rows."""
        # Clear existing rows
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

            # Emoji + label
            emoji_fg = C["warn"] if drv["is_sd"] else C["fg_dim"]
            tk.Label(row, text=drv["emoji"], bg=C["panel"], fg=emoji_fg,
                     font=("Sans", 12)).pack(side="left", padx=(4, 2))

            display_label = drv["label"]
            if len(display_label) > 24:
                display_label = display_label[:21] + "…"

            tk.Label(row, text=display_label, bg=C["panel"], fg=C["fg"],
                     font=("Sans", 9, "bold")).pack(side="left")

            # Type + size + fs
            detail = f" ({drv['type']} · {drv['size_gb']:.0f}GB · {drv['fs']})"
            tk.Label(row, text=detail, bg=C["panel"], fg=C["fg_dim"],
                     font=("Sans", 8)).pack(side="left")

            # Model name if available
            if drv["model"]:
                model_short = drv["model"][:28]
                tk.Label(row, text=f"  [{model_short}]",
                         bg=C["panel"], fg=C["fg_dim"],
                         font=("Sans", 7)).pack(side="left", padx=(4, 0))

            # Eject button
            _info = drv["info"]
            _mon = drv["monitor"]
            tk.Button(
                row, text="Eject", font=("Sans", 8),
                command=lambda i=_info, m=_mon: self._eject_drive(i, m),
                bg=C["panel"], fg=C["err"], relief="flat",
                padx=4, pady=0,
                activebackground=C["border"], activeforeground=C["err"],
            ).pack(side="right", padx=(2, 4))

            # Use as Source — only for SD cards / camera media
            if drv["is_sd"]:
                _mp = drv["mount"]
                tk.Button(
                    row, text="Use as Source",
                    command=lambda p=_mp: self._use_drive_as_source(p),
                    bg=C["accent"], fg="#ffffff", relief="flat",
                    padx=6, pady=1, font=("Sans", 8),
                    activebackground=C["border"], activeforeground=C["fg"],
                ).pack(side="right", padx=2)

    def _use_drive_as_source(self, mount_point: str) -> None:
        """Set a detected drive as the source folder (auto-find DCIM)."""
        dcim = os.path.join(mount_point, "DCIM")
        if os.path.isdir(dcim):
            source = dcim
            self._log_append(
                f"[source] Using DCIM folder: {dcim}", tag="ok")
        else:
            source = mount_point
            self._log_append(
                f"[source] No DCIM found, using mount root: {mount_point}",
                tag="dim")

        self._source_var.set(source)
        self._resume_sid = None
        self._update_drive_label(source)
        self._status_var.set(f"Source: {source}")

    def _eject_drive(self, info, monitor) -> None:
        """Eject/power-off a drive via udisksctl and refresh panel."""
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

        # Set the monitor's internal state so eject_drive() works
        monitor._drive_info = info
        ok = monitor.eject_drive()

        if ok:
            self._log_append(f"[eject] ✓ {label} ejected safely", tag="ok")
            # If ejected drive was the current source, clear it
            src = self._source_var.get()
            if src and src.startswith(info.mount_point):
                self._source_var.set("")
                self._drive_lbl.configure(text="")
                self._drive_monitor = None
        else:
            self._log_append(
                f"[eject] ✗ Failed to eject {dev} — "
                "close any open files and try again", tag="err")

        # Refresh the panel after a short delay
        self.root.after(500, self._do_drive_scan)

    def _do_auto_eject(self) -> None:
        """Auto-eject ALL external drives — called from worker thread.

        Architecture requirement §3.4: "Optional eject when done for both"
        (SD card AND external HDD).  Runs after preview extraction completes
        so AI processing (which reads from local previews) is unaffected.
        Uses self._on_log (thread-safe queue) for all logging.
        """
        if not _HAVE_DIAG or DriveMonitor is None:
            self._on_log("[eject] DriveMonitor not available", tag="warn")
            return

        drives = self._scan_external_drives()
        if not drives:
            self._on_log("[eject] No external drives to eject", tag="dim")
            return

        ejected = 0
        seen_devs: set = set()
        for drv in drives:
            info = drv["info"]
            mon  = drv["monitor"]
            dev  = info.parent_device
            if not dev or dev in seen_devs:
                continue
            seen_devs.add(dev)

            label = drv["label"] or dev
            self._on_log(f"  [eject] Ejecting {label} ({dev})...")
            mon._drive_info = info
            ok = mon.eject_drive()
            if ok:
                self._on_log(f"  ✓ {label} ejected safely", tag="ok")
                ejected += 1
            else:
                self._on_log(
                    f"  ✗ Failed to eject {label} — may still be in use",
                    tag="err")

        self._on_log(
            f"[eject] {ejected}/{len(seen_devs)} drive(s) ejected",
            tag="ok" if ejected == len(seen_devs) else "warn")

        # Update drive label on main thread
        self.root.after(0, lambda: self._drive_lbl.configure(
            text=f"  Eject: {ejected} drive(s) ejected"))
        self._drive_monitor = None

        # Refresh drive panel on main thread
        self.root.after(800, self._do_drive_scan)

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

        ttk.Label(f, text="Device:").pack(side="left")
        self._device_cb = ttk.Combobox(f, textvariable=self._device_var,
                                        values=["auto", "cuda", "hip", "cpu"],
                                        width=6, state="readonly")
        self._device_cb.pack(side="left", padx=(2, 14))

        ttk.Label(f, text="Skip AI:").pack(side="left", padx=(0, 2))
        ttk.Checkbutton(f, text="Score",
                        variable=self._skip_score).pack(side="left")
        ttk.Checkbutton(f, text="Caption",
                        variable=self._skip_caption).pack(side="left")
        ttk.Checkbutton(f, text="Edge",
                        variable=self._skip_edge).pack(side="left")

        # Eject all external drives after preview extraction (arch §3.4)
        ttk.Checkbutton(f, text="Eject when done",
                        variable=self._eject_when_done).pack(
                            side="right", padx=(8, 0))

        if not _HAVE_AI:
            ttk.Label(f, text="  ⚠ ai_process unavailable",
                      foreground=C["warn"]).pack(side="left", padx=8)

    def _build_phase_strip(self) -> None:
        f = tk.Frame(self.root, bg=C["bg"])
        f.pack(fill="x", padx=8, pady=(0, 2))
        ttk.Label(f, text="Phases:", foreground=C["fg_dim"],
                  font=("Sans", 8)).pack(anchor="w")

        n = len(PHASE_ORDER)
        canvas_w = _DOT_SPACING * n + 20
        canvas_h = 48
        c = tk.Canvas(f, width=canvas_w, height=canvas_h,
                      bg=C["bg"], highlightthickness=0)
        c.pack(anchor="w")
        self._dot_canvas = c

        for i, (phase, label) in enumerate(zip(PHASE_ORDER, PHASE_LABELS)):
            x = 16 + i * _DOT_SPACING

            if i == AI_PHASE_START:
                c.create_line(x - 10, 2, x - 10, canvas_h - 4,
                              fill=C["border"], width=1, dash=(3, 4))
                c.create_text(x - 10, canvas_h - 4, text="AI",
                              anchor="s", fill=C["fg_dim"],
                              font=("Sans", 7))

            oid = c.create_oval(x - _DOT_R, 12 - _DOT_R,
                                x + _DOT_R, 12 + _DOT_R,
                                fill=_DOT_FILL["pending"], outline="")
            self._dots[phase] = oid
            tid = c.create_text(x, 30, text=label, fill=C["fg_dim"],
                                font=("Sans", 7))
            self._dot_labels[phase] = tid

    def _animate_dot_swap(self, frame: int = 0) -> None:
        """Animate Score↔Caption dot swap when SDhopper mode engages.

        8 frames over 400ms: slides the two dots past each other
        and recolours them to indicate caption-first order.
        """
        c = self._dot_canvas
        if c is None:
            return
        score_phase = "scoring"
        cap_phase = "captioning"
        if score_phase not in self._dots or cap_phase not in self._dots:
            return

        FRAMES = 8
        if frame == 0:
            # Store original X positions
            s_coords = c.coords(self._dots[score_phase])
            c_coords = c.coords(self._dots[cap_phase])
            self._swap_score_x = (s_coords[0] + s_coords[2]) / 2
            self._swap_cap_x = (c_coords[0] + c_coords[2]) / 2
            self._swap_dx = (self._swap_cap_x - self._swap_score_x)

        if frame < FRAMES:
            t = (frame + 1) / FRAMES
            # Score dot moves right, Caption dot moves left
            dx_s = self._swap_dx * t
            dx_c = -self._swap_dx * t
            # Move ovals
            sx = self._swap_score_x + dx_s
            cx = self._swap_cap_x + dx_c
            c.coords(self._dots[score_phase],
                     sx - _DOT_R, 12 - _DOT_R, sx + _DOT_R, 12 + _DOT_R)
            c.coords(self._dots[cap_phase],
                     cx - _DOT_R, 12 - _DOT_R, cx + _DOT_R, 12 + _DOT_R)
            # Move labels
            if score_phase in self._dot_labels:
                c.coords(self._dot_labels[score_phase], sx, 30)
            if cap_phase in self._dot_labels:
                c.coords(self._dot_labels[cap_phase], cx, 30)
            # Fade colours during transition
            c.itemconfig(self._dots[score_phase], fill="#e0a030")
            c.itemconfig(self._dots[cap_phase], fill="#5090e0")
            self.root.after(50, lambda: self._animate_dot_swap(frame + 1))
        else:
            # Final state: swap complete
            c.itemconfig(self._dots[score_phase], fill="#e0a030")
            c.itemconfig(self._dots[cap_phase], fill="#5090e0")

    def _build_log(self) -> None:
        f = tk.Frame(self.root, bg=C["bg"])
        f.pack(fill="both", expand=True, padx=8, pady=(2, 4))

        lh = tk.Frame(f, bg=C["bg"])
        lh.pack(fill="x")
        ttk.Label(lh, text="Log", foreground=C["fg_dim"],
                  font=("Sans", 8)).pack(side="left")

        self._export_btn = tk.Button(
            lh, text="💾 Export", command=self._export_log,
            bg=C["panel"], fg=C["fg_dim"], relief="flat", padx=6, pady=1,
            font=("Sans", 7), activebackground=C["border"],
            activeforeground=C["fg"])
        self._export_btn.pack(side="right")

        self._log_text = tk.Text(f, bg=C["panel"], fg=C["fg"],
                                  font=("Monospace", 9), relief="flat",
                                  state="disabled", wrap="none")
        sb_y = ttk.Scrollbar(f, orient="vertical",
                              command=self._log_text.yview)
        sb_x = ttk.Scrollbar(f, orient="horizontal",
                              command=self._log_text.xview)
        self._log_text.configure(yscrollcommand=sb_y.set,
                                  xscrollcommand=sb_x.set)
        sb_y.pack(side="right", fill="y")
        sb_x.pack(side="bottom", fill="x")
        self._log_text.pack(fill="both", expand=True)

        self._log_text.tag_configure("err", foreground=C["err"])
        self._log_text.tag_configure("warn", foreground=C["warn"])
        self._log_text.tag_configure("ok", foreground=C["ok"])
        self._log_text.tag_configure("dim", foreground=C["fg_dim"])

    # ── startup ────────────────────────────────────────────────────────────
    def _startup_check(self) -> None:
        if not _HAVE_LOCAL:
            messagebox.showerror(
                "Import Error",
                f"Cannot import local_processor.py:\n{_LOCAL_ERR}\n"
                "All scripts must be in the same directory.")
            self.root.quit()
            return

        if not _HAVE_AI:
            self._log_append(
                f"[WARN] ai_process.py not importable — AI phases disabled.\n"
                f"       {_AI_ERR}\n", tag="warn")

        self._log_append(f"  SCRIPT_DIR : {SCRIPT_DIR}", tag="dim")
        self._log_append(f"  Database   : {DEFAULT_DB_PATH}", tag="dim")
        m_ok = "✓" if MODEL_PT_PATH.exists() else "✗"
        self._log_append(f"  model.pt   : {m_ok}", tag="dim")
        self._log_append(f"  Previews   : {DEFAULT_PREVIEW_ROOT}", tag="dim")
        self._log_append(
            f"  HDD diag   : {'loaded' if _HAVE_DIAG else 'not present'}",
            tag="dim")

        # Auto-scan for removable drives on startup
        if _HAVE_DIAG:
            self.root.after(200, self._do_drive_scan)

        try:
            db = ProcessorDB(DEFAULT_DB_PATH)
            sessions = db.sessions_with_pending_work()
            db.close()
        except Exception:
            sessions = []

        if sessions:
            self.root.after(50, lambda: self._offer_resume(sessions))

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
            
            # Auto-detect SD mode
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
        self._reset_dots()
        self._log_clear()
        self._set_controls(running=True)
        self._start_timer()

        threading.Thread(
            target=self._worker,
            args=(source, self._resume_sid, device),
            daemon=True, name="pipeline-worker").start()

    def _pause_resume(self) -> None:
        if self._holder.is_paused:
            self._holder.resume()
            self._pause_btn.configure(text="⏸  Pause (F6)")
            self._status_var.set("Running…")
        else:
            self._holder.pause()
            self._pause_btn.configure(text="▶  Resume (F6)")
            dev = (self._device_var.get() or "auto").lower() if hasattr(self, "_device_var") else "cpu"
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
                device: str) -> None:
        session_id: Optional[int] = resume_sid

        if not source_folder and resume_sid is not None:
            try:
                _db = ProcessorDB(DEFAULT_DB_PATH)
                _sess = _db.get_session(resume_sid)
                _db.close()
                source_folder = (_sess or {}).get("source_folder", "")
            except Exception as exc:
                self._on_log(f"Could not load session source: {exc}",
                             tag="err")
                self._finish(error=str(exc))
                return

        # Caption cleaning moved to ai_process.py (via hesitancy_parser.py).
        # The ingest engine no longer needs a cleaner instance, but the
        # kwarg is still accepted for back-compat (it's ignored).
        hesitancy = None

        # ── Phase 1: Local ────────────────────────────────────────────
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
                hdd_dest=self._hdd_dest_path,
                hdd_monitor=self._hdd_dest_monitor,
                sd_mode=self._sd_mode_active)
            self._holder.set(engine)
            try:
                result: SessionSummary = engine.run(
                    source_folder=source_folder,
                    session_id=resume_sid)
                session_id = result.session_id

                # Check if engine reported interrupted (cancel caught internally)
                if result.status == "interrupted":
                    self._on_log(
                        f"Interrupted -- session {session_id} - "
                        f"{result.preview_count} previews saved - "
                        f"{result.elapsed_s}s (resumable)",
                        tag="warn")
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

        # ── Auto-eject after preview extraction ───────────────────────
        if self._eject_when_done.get() and _HAVE_DIAG:
            self._on_log("")
            self._on_log("[eject] Auto-ejecting external drives...", tag="dim")
            self._do_auto_eject()

        # ── Phase 2: AI ───────────────────────────────────────────────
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
                hesitancy_cleaner=hesitancy)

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

    def _finish(self, cancelled: bool = False,
                error: Optional[str] = None) -> None:
        self.root.after(0, self._on_finish, cancelled, error)

    def _on_finish(self, cancelled: bool, error: Optional[str]) -> None:
        self._running = False
        self._stop_timer()
        self._set_controls(running=False)

        if cancelled:
            self._status_var.set("Cancelled — session is resumable.")
        elif error:
            self._status_var.set(f"Error: {error}")
            for phase in PHASE_ORDER:
                if self._dot_state(phase) == "active":
                    self._set_dot(phase, "error")
        else:
            self._status_var.set("Pipeline complete ✓")
            for phase in PHASE_ORDER:
                self._set_dot(phase, "done")
            self.root.title("Batchline — Done ✓")

    # ── progress / log ─────────────────────────────────────────────────────
    def _on_progress(self, phase: str, done: int, total: int,
                     filename: str) -> None:
        self.root.after(0, self._update_progress, phase, done, total,
                        filename)

    def _update_progress(self, phase: str, done: int, total: int,
                         filename: str) -> None:
        if phase in self._phase_idx:
            cur_idx = self._phase_idx[phase]
            for p, i in self._phase_idx.items():
                if i < cur_idx and self._dot_state(p) != "done":
                    self._set_dot(p, "done")
            self._set_dot(phase, "done" if done >= total else "active")

            pct = int(done / max(total, 1) * 100)
            self._pbar["value"] = pct
            short = Path(filename).name if filename else ""
            self._pbar_lbl.configure(
                text=f"{phase}  {done}/{total}  {short}")
            self.root.title(f"Batchline — {phase} {pct}%")

    def _on_log(self, msg: str, tag: str = "") -> None:
        self._log_queue.put((msg, tag))

    def _drain_log(self) -> None:
        try:
            while True:
                msg, tag = self._log_queue.get_nowait()
                self._log_append(msg, tag=tag)
        except queue.Empty:
            pass
        self.root.after(100, self._drain_log)

    def _log_append(self, msg: str, tag: str = "") -> None:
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
        self._log_text.see("end")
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

    # ── phase dot helpers ──────────────────────────────────────────────────
    def _set_dot(self, phase: str, state: str) -> None:
        if self._dot_canvas is None or phase not in self._dots:
            return
        self._dot_canvas.itemconfigure(
            self._dots[phase],
            fill=_DOT_FILL.get(state, _DOT_FILL["pending"]))
        item_id = self._dots[phase]
        for tag in self._dot_canvas.gettags(item_id):
            if tag.startswith("state_"):
                self._dot_canvas.dtag(item_id, tag)
        self._dot_canvas.addtag_withtag(f"state_{state}", item_id)

    def _dot_state(self, phase: str) -> str:
        if self._dot_canvas is None or phase not in self._dots:
            return "pending"
        for t in self._dot_canvas.gettags(self._dots[phase]):
            if t.startswith("state_"):
                return t[6:]
        return "pending"

    def _reset_dots(self) -> None:
        for phase in PHASE_ORDER:
            self._set_dot(phase, "pending")
        self._pbar["value"] = 0
        self._pbar_lbl.configure(text="")
        self.root.title("Batchline — Processor Pipeline")

    # ── controls state ─────────────────────────────────────────────────────
    def _set_controls(self, running: bool) -> None:
        if running:
            self._start_btn.configure(state="disabled")
            self._pause_btn.configure(state="normal",
                                       text="⏸  Pause (F6)")
            self._cancel_btn.configure(state="normal")
            self._browse_btn.configure(state="disabled")
            self._device_cb.configure(state="disabled")
        else:
            self._start_btn.configure(state="normal")
            self._pause_btn.configure(state="disabled",
                                       text="⏸  Pause (F6)")
            self._cancel_btn.configure(state="disabled")
            self._browse_btn.configure(state="normal")
            self._device_cb.configure(state="readonly")

    # ── utility actions ────────────────────────────────────────────────────
    def _export_log(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Export Log", defaultextension=".txt",
            filetypes=[("Text", "*.txt"), ("All", "*.*")],
            initialdir=str(SCRIPT_DIR),
            initialfile=f"log_{datetime.now():%Y%m%d_%H%M%S}.txt")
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
def main() -> None:
    root = tk.Tk()
    ProcessorGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
