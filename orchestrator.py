#!/usr/bin/env python3
# =============================================================================
# orchestrator.py — Batchline concurrent producer/consumer pipeline
#
# Also serves as the project's CLI entry point.  The GUI entry is
# batchline_gui.py.  There is intentionally NO separate "batchline.py"
# launcher — that file was 6 KB of arg-routing boilerplate.
#
# Run:
#   python orchestrator.py                       # show help
#   python orchestrator.py /path/to/raws         # concurrent ingest + AI
#   python orchestrator.py /path/to/raws --no-batch
#   python orchestrator.py --list-sessions
#   python orchestrator.py --resume 42
# =============================================================================
"""
Architecture
============
Thread: ingest_producer   (BatchlineLocalEngine, in local_adapter.py)
  Scans source → hashes → extracts previews via exiftool → DB upsert
  Enqueues QueuedPreview tokens into a bounded queue (backpressure)

Thread: gpu_worker        (ConcurrentAIEngine, this file)
  Waits until queue depth ≥ gpu_start_threshold (or producer is done)
  Loads Florence-2 / CLIP / HED on GPU once per phase, processes batches,
  unloads, moves to next phase.  Writes AI results to DB.

Thread: io_monitor        (LiveIOMonitor, this file)
  Polls DriveMonitor every 500 ms during ingest and feeds observed
  read/write MB/s back to the scheduler for future calibration.

(The optional CPU scorer thread from earlier drafts was removed: the
 prototype version never actually scored anything because its queue
 was always empty.  When a CPU offload mode is implemented properly
 it will scan the DB for unscored previews; until then we keep all
 inference on the GPU worker.)
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from flop_eval import probe_gpu, cpu_fallback_profile
from hdd_diagnostics import DriveMonitor
from local_processor import DEFAULT_PREVIEW_ROOT, DEFAULT_DB_PATH
from local_adapter import BatchlineLocalEngine
from local_adapter import (
    QueuedPreview, MachineProfile, ScheduleConfig, make_sentinel,
)

SCRIPT_DIR = Path(__file__).resolve().parent


def _cpu_cores_str(cores: int) -> str:
    """Human-readable core count for the calibration log."""
    return f"{cores} core{'s' if cores != 1 else ''}"


# ════════════════════════════════════════════════════════════════════════════
# SCHEDULER — Hardware-aware phase ordering & threshold calculation
# ════════════════════════════════════════════════════════════════════════════

class BatchlineScheduler:
    """Calibrate the concurrent pipeline based on device + source-drive profile.

    Two-phase calibration:
      1. Startup:  fast probe (GPU device, drive type guess) — ingest begins
         immediately with a conservative estimate.
      2. Adaptive: after ~8 s of live I/O telemetry from DriveMonitor, the
         scheduler re-derives thresholds and phase order if the observed
         read speed differs significantly from the initial guess.

    The GPU worker reads ``config.gpu_start_threshold`` once in its warmup
    loop and NOT continuously, so phase-order changes only affect future
    runs.  Threshold changes, however, are visible to the worker's warmup
    loop immediately (it re-reads ``q.qsize() >= gpu_start_threshold``).
    """

    def __init__(self, log: Callable[[str], None] = print) -> None:
        self.log = log
        self.profile: Optional[MachineProfile] = None
        self.config = ScheduleConfig()
        self._re_derived = False          # True once live data has refined params
        self._live_read_count = 0         # samples collected from I/O monitor

    # ── Startup calibration (fast — ingest starts right after) ────────────

    def calibrate(self, source_path: str,
                  requested_device: str = "auto",
                  attn_implementation: str = "eager") -> MachineProfile:
        """Quick probe. Returns a MachineProfile; ingest can start immediately."""

        # ── Device (GPU / CPU / MPS) ──────────────────────────────────
        gpu = probe_gpu()
        is_cpu = gpu is None
        if is_cpu:
            gpu = cpu_fallback_profile()

        cpu_cores = os.cpu_count() or 4

        # Resolve the torch device string
        try:
            from ai_process import _pick_device
            resolved_device = _pick_device(requested_device)
        except Exception:
            resolved_device = "cpu"

        # ── Drive classification (best-effort; Windows returns stubs) ─
        read_mbps: float = 150.0
        write_mbps: float = 300.0
        source_slow = False
        is_removable = False
        drive_known = False   # True if we got a real classification vs defaults

        try:
            mon = DriveMonitor(log=lambda *a, **kw: None)
            info = mon.classify_drive(source_path)
            is_removable = bool(getattr(info, "is_removable", False)
                                or getattr(info, "is_sd_card", False))
            dtype = getattr(info, "drive_type", None)
            if dtype == "SD":
                read_mbps, write_mbps, source_slow = 20.0, 60.0, True
                drive_known = True
            elif dtype == "HDD":
                read_mbps, write_mbps, source_slow = 150.0, 150.0, True
                drive_known = True
            elif dtype in ("SSD", "NVMe"):
                read_mbps, write_mbps = 500.0, 500.0
                drive_known = True
        except Exception as exc:
            self.log(f"  [calibrate] Drive probe: {exc} "
                     f"— using defaults (150 MB/s read)")

        # ── Flash-attention probe ─────────────────────────────────────
        has_fa = False
        try:
            import flash_attn  # noqa: F401
            has_fa = True
        except Exception:
            pass

        prof = MachineProfile(
            gpu=gpu,
            read_mbps=read_mbps,
            write_mbps=write_mbps,
            has_flash_attn=has_fa,
            cpu_cores=cpu_cores,
            source_is_removable=is_removable,
            source_is_slow=source_slow,
        )
        self.profile = prof
        self.config.attn_implementation = attn_implementation
        self._derive(prof, resolved_device, attn_implementation,
                     drive_known=drive_known)
        return prof

    # ── Derive phase order + thresholds from the current profile ──────────

    def _derive(self, prof: MachineProfile, resolved_device: str,
                attn: str = "eager", drive_known: bool = False,
                _tag: str = "init") -> None:
        """Translate hardware profile into schedule decisions.

        Logs are prefixed ``_tag`` so the user can distinguish the initial
        guess (``init``) from the live-I/O refinement (``live``).
        """
        gpu = prof.gpu
        cfg = self.config
        is_cpu = gpu.name.startswith("CPU")

        cfg.device = resolved_device

        # ── Florence throughput estimate ──────────────────────────────
        # SDPA is ~15-25 % faster than eager on NVIDIA; on CPU it's a
        # wash (both fall back to the same eager loop).  Apply a
        # conservative 0.80× factor when SDPA is active and we're on
        # CUDA/MPS (not CPU).
        florence_ms = max(gpu.florence2_ms, 1.0)
        is_pascal_fp32 = False
        if not is_cpu and gpu.tensor_cores == 0 and gpu.compute_major < 7 and gpu.compute_major > 0:
            # Pascal or older GPU running in FP32 mode.
            # Estimate using FP32 performance (FP16 runs at 1/64 rate on Pascal)
            from flop_eval import _estimate_ms, _REF_MS
            fp32_tflops = gpu.fp16_tflops * 64.0
            florence_ms = _estimate_ms(gpu.bandwidth_gbps, fp32_tflops, _REF_MS)
            is_pascal_fp32 = True

        if attn == "sdpa" and not is_cpu:
            florence_ms *= 0.80
        t_gpu_s = florence_ms / 1000.0

        score_ms = max(getattr(gpu, "score_ms", 200.0), 1.0)
        t_score_s = score_ms / 1000.0

        # ── Phase order ───────────────────────────────────────────────
        # Logic:  always put the longest-pole phase FIRST so its work
        # overlaps with the producer.  On CPU or any slow source,
        # Florence is always the long pole (6-17s per image vs 0.2-0.5s
        # scoring).  On a fast GPU + fast SSD the roles can reverse.
        if is_cpu:
            # CPU:  Florence is ~12-17 s/img, scoring ~0.3 s/img.
            # Whatever the source speed, Florence is the bottleneck.
            cfg.phase_order = ["captioning", "scoring", "edge_maps"]
            cfg.caption_first = True
            order_reason = "CPU → Florence is bottleneck"
        elif prof.source_is_slow:
            # Slow SD / USB-2 HDD: even a fast GPU outruns the source.
            # Stream Florence first so the GPU stays busy while new
            # previews trickle in.
            cfg.phase_order = ["captioning", "scoring", "edge_maps"]
            cfg.caption_first = True
            order_reason = ("slow source "
                            f"({prof.read_mbps:.0f} MB/s) → "
                            "Florence first overlaps I/O")
        elif gpu.fp16_tflops < 30.0 or gpu.vram_gb < 6.0:
            # Weak GPU + fast source: scoring-first to get early results
            # visible while Florence churns in the background.
            cfg.phase_order = ["scoring", "captioning", "edge_maps"]
            cfg.caption_first = False
            order_reason = ("weak GPU "
                            f"({gpu.fp16_tflops:.1f} TFLOPS, "
                            f"{gpu.vram_gb:.1f} GB) + fast source → "
                            "scoring first")
        else:
            # Strong GPU + fast source: Florence first (longer per-item,
            # but GPU is fast enough that it still streams well).
            cfg.phase_order = ["captioning", "scoring", "edge_maps"]
            cfg.caption_first = True
            order_reason = ("strong GPU "
                            f"({gpu.fp16_tflops:.1f} TFLOPS) + "
                            f"fast source → Florence first")

        # CPU offload disabled in v4.
        cfg.score_on_cpu = False

        # ── Batch sizes ───────────────────────────────────────────────
        cfg.florence_batch = max(1, gpu.optimal_batch)
        cfg.score_batch = max(1, min(64, gpu.optimal_batch * 2))
        cfg.edge_batch = max(1, min(32, gpu.optimal_batch))

        # ── Start threshold ───────────────────────────────────────────
        # How many previews must be in the queue before the GPU worker
        # starts?  We want enough to fill a Florence batch plus a
        # cushion so the GPU doesn't stall between batches.
        avg_preview_mb = 3.5
        read_mbps = max(prof.read_mbps, 1.0)
        t_io_per_img = avg_preview_mb / read_mbps
        t_gpu_per_batch = t_gpu_s * cfg.florence_batch

        # The threshold is "how many previews do we need to accumulate
        # while the GPU is busy on one batch?"  If I/O is fast, the
        # answer is small (we refill quickly).  If I/O is slow, we need
        # a bigger buffer.
        threshold = max(
            cfg.florence_batch,
            int(cfg.florence_batch * (t_gpu_per_batch / max(t_io_per_img * cfg.florence_batch, 0.001)) * cfg.safety_factor)
        )
        cfg.gpu_start_threshold = min(threshold, cfg.gpu_start_cap)
        cfg.cpu_start_threshold = int(cfg.gpu_start_threshold * 2.5)

        # ── Log ───────────────────────────────────────────────────────
        tag = f"calibrate:{_tag}"
        if is_cpu:
            self.log(
                f"  [{tag}] Device: CPU — {_cpu_cores_str(prof.cpu_cores)} "
                f"— Florence ~{florence_ms:.0f} ms/img "
                f"(attn={attn})"
            )
        else:
            dtype_suffix = ", dtype=fp32 (Pascal/no-TC)" if is_pascal_fp32 else ""
            self.log(
                f"  [{tag}] Device: {gpu.name}  "
                f"VRAM={gpu.vram_gb:.1f} GB  "
                f"FP16={gpu.fp16_tflops:.1f} TFLOPS  "
                f"Florence ~{florence_ms:.0f} ms/img "
                f"(attn={attn}, FA={prof.has_flash_attn}{dtype_suffix})"
            )
        self.log(
            f"  [{tag}] Source: "
            f"{'guessed' if not drive_known else 'detected'} "
            f"read={prof.read_mbps:.0f} MB/s  "
            f"write={prof.write_mbps:.0f} MB/s  "
            f"slow={prof.source_is_slow}  "
            f"removable={prof.source_is_removable}"
        )
        if not drive_known:
            self.log(
                f"  [{tag}]   (Drive type unknown — I/O estimate will "
                f"refine from live telemetry during ingest)"
            )
        self.log(
            f"  [{tag}] Order: {' → '.join(cfg.phase_order)}  "
            f"  ({order_reason})"
        )
        self.log(
            f"  [{tag}] Batch: florence={cfg.florence_batch}  "
            f"score={cfg.score_batch}  edge={cfg.edge_batch}  "
            f"device={cfg.device}"
        )
        self.log(
            f"  [{tag}] Start threshold: {cfg.gpu_start_threshold}  "
            f"(GPU batch={t_gpu_per_batch:.1f}s, "
            f"I/O per img={t_io_per_img:.2f}s)"
        )

    # ── Live I/O update — may trigger re-derivation ──────────────────────

    def update_io_live(self, read_mbps: float, write_mbps: float) -> None:
        """Record observed I/O speeds.  After enough samples, re-derive
        thresholds if the observed speed differs significantly from the
        initial guess."""
        if self.profile is None:
            return

        # Capture the initial estimate BEFORE we overwrite it
        initial_read = self.profile.read_mbps

        # Update the snapshot (always — so the numbers in the log are current)
        self.profile.read_mbps = read_mbps
        self.profile.write_mbps = write_mbps

        self._live_read_count += 1

        # Re-derive after ~16 samples at 500 ms = 8 s of live data,
        # but only once, and only when the observed speed is less than
        # half of what we guessed (i.e. our initial guess was too
        # optimistic, which is the dangerous case).
        if (not self._re_derived
                and self._live_read_count >= 16
                and read_mbps > 0.0
                and initial_read > 0.0):
            if read_mbps < initial_read * 0.5:
                # Observed I/O is significantly slower than estimated.
                self.profile.source_is_slow = True
                self.log(
                    f"  ⚠ [calibrate:live] Observed read={read_mbps:.0f} MB/s  "
                    f"(was guessed at {initial_read:.0f} MB/s) — re-calibrating "
                    f"for slow source"
                )
                self._derive(self.profile, self.config.device,
                             getattr(self.config, "attn_implementation", "eager"),
                             drive_known=True, _tag="live")
            else:
                # Observed speed matches our guess — no change needed.
                pass
            self._re_derived = True


# ════════════════════════════════════════════════════════════════════════════
# LIVE I/O MONITOR — daemon thread feeding observed MB/s to scheduler
# ════════════════════════════════════════════════════════════════════════════

class LiveIOMonitor(threading.Thread):
    """Poll a DriveMonitor while ingest is active."""

    def __init__(self,
                 drive_monitor: Optional[Any],
                 scheduler: BatchlineScheduler,
                 log: Callable[[str], None] = print,
                 interval_ms: int = 500) -> None:
        super().__init__(name="bl-io-monitor", daemon=True)
        self.dm = drive_monitor
        self.sched = scheduler
        self.log = log
        self.interval = max(0.05, interval_ms / 1000.0)
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        if self.dm is None:
            return
        while not self._stop.is_set():
            time.sleep(self.interval)
            try:
                r = getattr(self.dm, "read_ema_mbps", 0.0)
                w = getattr(self.dm, "write_ema_mbps", 0.0)
                # Properties may be functions or floats depending on impl.
                r_val = float(r() if callable(r) else r)
                w_val = float(w() if callable(w) else w)
                self.sched.update_io_live(r_val, w_val)
            except Exception:
                # Never let the monitor crash the pipeline
                pass


# ════════════════════════════════════════════════════════════════════════════
# CONCURRENT AI ENGINE — queue consumer with batched inference
# ════════════════════════════════════════════════════════════════════════════

class ConcurrentAIEngine:
    """
    GPU/CPU worker that consumes QueuedPreview items from a queue, runs
    inference in batches per phase, and writes results back to the DB.
    """

    def __init__(self, config: Any,  # ai_process.AIConfig
                 log: Callable[[str], None] = print,
                 progress: Optional[Callable[[str, int, int, str], None]] = None,
                 cancel: Optional[threading.Event] = None) -> None:
        self.config = config
        self.log = log
        self.progress = progress or (lambda *a, **kw: None)
        self.cancel = cancel or threading.Event()
        self.db: Optional[Any] = None  # ai_process.AIDB
        self.scorer: Optional[Any] = None
        self.captioner: Optional[Any] = None
        self.edger: Optional[Any] = None
        # Set of preview_ids that were processed inline during streaming
        # of the first phase. The roster mop-up uses this to avoid
        # double-processing the streamed items.
        self._streamed_ids: set = set()
        # Session ID resolved from the DB after connect — used for
        # resume-filtering (skip already-done previews per phase).
        self._session_id: int = 0
        # Running average of the previous score batch (for "^" delta mode).
        self._prev_score_avg: Optional[Dict[str, float]] = None
        self._pause = threading.Event()
        self._pause.set()

    def pause(self) -> None:
        self._pause.clear()

    def resume(self) -> None:
        self._pause.set()

    @property
    def is_paused(self) -> bool:
        return not self._pause.is_set()

    def _check(self) -> None:
        if self.cancel.is_set():
            raise InterruptedError("Cancelled")
        if not self._pause.is_set():
            self.log("  [gpu-worker] ⏸  Paused (model stays in memory)")
            self._pause.wait()

    # ── public ─────────────────────────────────────────────────────────
    def run_concurrent(self,
                       q: "queue.Queue[QueuedPreview]",
                       producer_done: threading.Event,
                       phase_order: List[str],
                       gpu_start_threshold: int = 16,
                       device: str = "cpu") -> Dict[str, Any]:
        """
        Concurrent consumer.

        IMPORTANT: the producer's queue is drained ONCE into an in-memory
        roster.  Each phase then iterates the roster.  We don't try to
        re-use the queue for multiple phases — once a sentinel is seen
        the queue is logically closed.  An earlier draft re-posted the
        sentinel for "sibling consumers" but that caused phase 2/3 to
        see only the sentinel and exit with 0 items.
        """
        from ai_process import AIDB

        # ── Wait for the DB to exist ──────────────────────────────────
        # The producer (LocalProcessorEngine via BatchlineLocalEngine)
        # creates ingest.db on first run, but it and this GPU worker
        # start in parallel. On a fresh install the worker can win the
        # race and try to open a DB that doesn't exist yet, dying with
        # "Database not found: ...\\ingest.db  Run local_processor.py
        # first." Polite wait: up to 30 s, abort on cancel.
        # RACE (v4 lazy-DB): sqlite *creates the file* on connect a beat
        # before the producer runs CREATE TABLE for files/previews/sessions.
        # The old code only waited for the file to EXIST, then opened AIDB —
        # which validates the schema and raised "Schema incomplete — missing
        # columns: [file_id, preview_id, preview_path, …]" (i.e. the previews
        # table didn't exist yet).  The GPU worker then bailed and NO AI ran.
        #
        # Fix: poll by actually *trying to open* AIDB (which validates schema)
        # and retry until it succeeds — the producer finishes the schema
        # within a second or two.  Only give up if the producer is done and
        # the DB is still unusable, or after a generous timeout.
        db_path = Path(self.config.db_path)
        _t0 = time.time()
        _logged_wait = False
        last_err = ""
        self.db = None
        while True:
            if self.cancel.is_set():
                self.log("[gpu-worker] Cancelled before DB was ready.")
                return {"status": "cancelled"}

            if db_path.exists():
                try:
                    self.db = AIDB(self.config.db_path)
                    break  # schema validated OK
                except Exception as exc:
                    last_err = str(exc)  # schema not finished yet — keep waiting

            if producer_done.is_set():
                # Producer is done. Give it one final attempt, then surface
                # the real reason instead of spinning to the timeout.
                if db_path.exists() and self.db is None:
                    try:
                        self.db = AIDB(self.config.db_path)
                        break
                    except Exception as exc:
                        last_err = str(exc)
                if self.db is None:
                    self.log("[gpu-worker] Producer finished but DB not "
                             f"usable: {last_err or 'no DB created'}")
                    return {"status": "no_db", "error": last_err}

            if not _logged_wait and time.time() - _t0 > 1.0:
                self.log(f"[gpu-worker] Waiting for ingest DB schema at "
                         f"{db_path} …")
                _logged_wait = True
            if time.time() - _t0 > 60.0:
                self.log(f"[gpu-worker] Gave up waiting for DB schema after "
                         f"60 s: {last_err}")
                return {"status": "error",
                        "error": f"DB schema not ready within 60s: {last_err}"}
            time.sleep(0.2)

        self.log(f"[gpu-worker] DB ready  device={device}")

        # Resolve session_id for resume filtering (skip already-done items)
        try:
            row = self.db.conn.execute(
                "SELECT DISTINCT f.session_id FROM files f "
                "JOIN previews p ON p.file_id = f.file_id LIMIT 1"
            ).fetchone()
            self._session_id = int(row[0]) if row else 0
        except Exception:
            self._session_id = 0

        self.log(f"[gpu-worker] Waiting for ≥{gpu_start_threshold} previews …")

        # ── warmup ────────────────────────────────────────────────────
        # Exit warmup when one of:
        #   * cancelled
        #   * queue has enough items to start
        #   * producer is done (no more items will arrive; the queue
        #     may still contain real items + the sentinel, but waiting
        #     for `threshold` more is pointless)
        _exit_reason = ""
        while True:
            if self.cancel.is_set():
                self.log("[gpu-worker] Cancelled during warmup.")
                self._close_db()
                return {"status": "cancelled"}
            if producer_done.is_set():
                _exit_reason = "producer-done"
                break
            if q.qsize() >= gpu_start_threshold:
                _exit_reason = "threshold-met"
                break
            time.sleep(0.2)

        # ── READY-FOR-BATCH banner ───────────────────────────────────
        # User-visible yellow line so it's obvious that warmup is over
        # and the GPU side is about to start eating the queue. The GUI's
        # _log_append heuristic colours lines containing "⚠" as warn
        # (yellow); the prefix is intentional and matches the rest of
        # the GUI's tag convention.
        #
        # Print *what we calculated* alongside the trigger so a partial
        # / failing run still tells the user what the scheduler decided
        # — this matters when the run will later fall over and the user
        # needs to know what numbers it was working with.
        _qsize_now = q.qsize()
        _trigger = ("queue depth met threshold"
                    if _exit_reason == "threshold-met"
                    else "producer finished before threshold reached")
        self.log(
            f"  ⚠ READY for batch mode — {_trigger}. "
            f"queue={_qsize_now}  threshold={gpu_start_threshold}  "
            f"device={device}"
        )
        self.log(f"[gpu-worker] Starting  queue={_qsize_now}")

        # ── Streaming + roster hybrid ─────────────────────────────────
        # PRIOR BUG (v4.1.5 and earlier): we drained the ENTIRE queue
        # into a roster before processing the first item. That made
        # 'concurrent batch mode' fully sequential in practice — the
        # GPU worker just blocked in q.get() until ingest of all 492
        # files finished, then started AI work. User observation:
        # "batch started before even 64 were done it was inert it was
        # fully sequential."
        #
        # NEW: the FIRST phase in phase_order streams. Each item is
        # appended to a running roster AND, when we've accumulated
        # `stream_batch` items (or 2 s have elapsed since the last
        # flush), we process them through that phase's batch handler.
        # This delivers visible parallelism: scoring runs while ingest
        # is still extracting previews.
        #
        # Subsequent phases (captioning, edge_maps) run after the
        # producer is done, using the now-complete roster. Florence-2
        # benefits little from streaming because its per-call latency
        # dwarfs any parallelism gain, and its model-load cost is
        # already amortised across the whole roster either way.
        roster: List[QueuedPreview] = []
        roster_lock = threading.Lock()  # guards roster append/snapshot so the
                                        # overlap CPU phases can read it while
                                        # the streaming phase appends to it.
        seen_preview_ids: set = set()
        totals: Dict[str, int] = {}
        phase_status: Dict[str, str] = {}  # phase -> "ok"/"skipped"/"failed"
        phase_errors: Dict[str, str] = {}

        def _enrol(item: QueuedPreview) -> bool:
            """Resolve preview_id/path, dedupe, append to roster.
            Returns True if newly added."""
            if item.preview_id == 0 or not item.preview_path:
                pid, ppath = self._resolve_preview(item.file_id)
                if pid == 0:
                    return False  # not in DB; skip
                item.preview_id = pid
                item.preview_path = ppath
            # Dedupe + append under the lock so overlap CPU workers reading
            # roster[cursor:len] never observe a torn list. The slow DB
            # resolve above is deliberately OUTSIDE the lock.
            with roster_lock:
                if item.preview_id in seen_preview_ids:
                    return False
                seen_preview_ids.add(item.preview_id)
                roster.append(item)
            return True

        # ── Determine the streaming phase (first one that's not skipped)
        skip_map = {
            "scoring":    getattr(self.config, "skip_scoring", False),
            "captioning": getattr(self.config, "skip_captioning", False),
            "edge_maps":  getattr(self.config, "skip_edge_maps", False),
        }
        streaming_phase: Optional[str] = None
        for ph in phase_order:
            if not skip_map.get(ph, False):
                streaming_phase = ph
                break

        # Pre-v4.1.7: captioning was banned from streaming because of an
        # incorrect assumption that slow Florence calls "block the
        # producer."  The producer and consumer are separate threads —
        # the consumer's caption() call blocks its own thread, not the
        # producer's.  Banning captioning streaming meant the GPU worker
        # drained the ENTIRE queue into a roster BEFORE starting any AI
        # work.  On a slow SD card with 1 870 files this meant 1-2 hours
        # of the user watching nothing happen.
        #
        # Now: captioning streams normally.  On CPU each caption takes
        # 17-50 s, but the producer keeps extracting in parallel, and
        # the user sees progress within ~2 minutes instead of ~2 hours.
        # When captioning IS the streaming phase and we're on CPU, we
        # increase the flush-deadline so items accumulate into larger
        # batches before the slow caption call fires.

        # ── Saturation: overlap the light CPU phases with the GPU stream ──
        # The streaming phase (captioning) is the long pole on the GPU and
        # leaves the CPU almost idle for HOURS.  scoring + edge_maps don't
        # need the GPU and only depend on the extracted preview — which is
        # already on disk the moment ingest enrols it.  So instead of
        # waiting for the entire captioning stream to finish before touching
        # the CPU, we run scoring/edge_maps on CPU worker threads that
        # consume the SAME roster incrementally, in parallel with the GPU
        # captioning.  Wall-clock collapses from (caption + score + edge) to
        # roughly max(caption, score+edge).
        #
        # Gated to the real-GPU + captioning-streams case; on a CPU-only box
        # everything fights for the same cores, so we keep the old sequential
        # tail (_run_remaining_phases handles that).
        gpu_is_real = device not in ("cpu", "", None)
        overlap_phases: List[str] = []
        if streaming_phase is not None and gpu_is_real:
            for ph in phase_order:
                if ph == streaming_phase or skip_map.get(ph, False):
                    continue
                if ph in ("scoring", "edge_maps"):  # CPU-friendly light phases
                    overlap_phases.append(ph)

        overlap_stop = threading.Event()
        overlap_threads: List[threading.Thread] = []

        try:
            if overlap_phases:
                self.log(
                    f"[gpu-worker] Saturate: {' ∥ '.join(p + '@cpu' for p in overlap_phases)} "
                    f"running CONCURRENTLY with {streaming_phase}@{device} "
                    f"(light CPU phases ride the idle cores during the GPU stream)"
                )
                for ph in overlap_phases:
                    t = threading.Thread(
                        target=self._run_overlap_cpu_phase,
                        args=(ph, roster, roster_lock, totals,
                              phase_status, phase_errors, overlap_stop),
                        name=f"bl-overlap-{ph}", daemon=True)
                    t.start()
                    overlap_threads.append(t)

            if streaming_phase is not None:
                ok = self._stream_first_phase(
                    q=q, producer_done=producer_done,
                    phase=streaming_phase, device=device,
                    enrol=_enrol,
                    totals=totals,
                    status=phase_status, errors=phase_errors,
                )
                if not ok and phase_status.get(streaming_phase) == "failed":
                    # Model load failed: continue draining the queue so
                    # subsequent phases still see items.
                    self._drain_remaining_to_roster(q, producer_done, _enrol)
            else:
                # No streaming phase — drain entire queue first.
                self._drain_remaining_to_roster(q, producer_done, _enrol)

            # The roster is now final (no more enrol calls). Tell the overlap
            # CPU workers to drain the tail and exit, then wait for them.
            overlap_stop.set()
            for t in overlap_threads:
                t.join()

            self.log(f"[gpu-worker] Roster: {len(roster)} unique previews")

            # ── Remaining phases ──────────────────────────────────────
            # Determine which phases still need a full roster pass (i.e.
            # everything except the one we already streamed inline and
            # anything the user skipped).
            remaining: List[str] = []
            for phase in phase_order:
                if skip_map.get(phase, False):
                    phase_status[phase] = "skipped"
                    continue
                if phase in overlap_phases:
                    # Already handled by its overlap CPU worker (which ran
                    # the full roster incrementally and set phase_status).
                    self.log(f"[gpu-worker] Phase {phase} complete "
                             f"— {totals.get(phase, 0)} processed "
                             f"(overlapped @cpu)")
                    continue
                if phase == streaming_phase:
                    # Already processed inline. Mop up any items that
                    # arrived AFTER the streaming loop exited (rare:
                    # producer-done fires but the queue had a few in
                    # flight). Process them as a final batch.
                    leftover = [it for it in roster
                                if it.preview_id not in self._streamed_ids]
                    if leftover and not self.cancel.is_set():
                        extra = self._run_phase_over_items(
                            leftover, phase, device,
                            already_loaded=True)
                        totals[phase] = totals.get(phase, 0) + extra
                    self.log(f"[gpu-worker] Phase {phase} complete "
                             f"— {totals.get(phase, 0)} processed "
                             f"(streamed)")
                    continue
                remaining.append(phase)

            if not self.cancel.is_set() and remaining:
                self._run_remaining_phases(
                    roster, remaining, device,
                    totals, phase_status, phase_errors)
        finally:
            # Ensure overlap CPU workers have stopped touching self.db /
            # self.scorer / self.edger BEFORE we tear them down — even if the
            # streaming phase raised. (set/join are idempotent on the happy
            # path where we already joined above.)
            overlap_stop.set()
            for t in overlap_threads:
                if t.is_alive():
                    t.join()
            self._unload_all()
            self._close_db()

        return {
            "status": "completed" if not self.cancel.is_set() else "cancelled",
            "totals": totals,
            "phase_status": phase_status,   # phase -> ok/skipped/failed
            "phase_errors": phase_errors,   # phase -> err string (if failed)
        }

    # ── streaming helpers ─────────────────────────────────────────────
    def _drain_remaining_to_roster(
        self,
        q: "queue.Queue[QueuedPreview]",
        producer_done: threading.Event,
        enrol: Callable[[QueuedPreview], bool],
    ) -> None:
        """Drain the queue until sentinel or producer-done+empty."""
        while True:
            if self.cancel.is_set():
                return
            try:
                item = q.get(timeout=0.5)
            except queue.Empty:
                if producer_done.is_set():
                    return
                continue
            if item.is_sentinel():
                return
            enrol(item)

    def _stream_first_phase(
        self,
        q: "queue.Queue[QueuedPreview]",
        producer_done: threading.Event,
        phase: str,
        device: str,
        enrol: Callable[[QueuedPreview], bool],
        totals: Dict[str, int],
        status: Dict[str, str],
        errors: Dict[str, str],
    ) -> bool:
        """Process items in `phase` as they arrive on `q`. Returns True
        on clean exit. Loads the model once, holds it for the duration."""
        # ── Pre-flight: skip model load if no work pending ─────────
        # Query DB first so we don't load a 1.5 GB model only to
        # discover every preview is already scored/captioned/mapped.
        done_ids: set = set()
        if self.db is not None and self._session_id:
            try:
                done_ids = self.db.get_done_ids_for_phase(
                    self._session_id, phase)
            except Exception:
                pass
        if done_ids:
            self.log(
                f"[gpu-worker] Phase '{phase}': {len(done_ids)} items "
                f"already done — will skip during streaming"
            )

        # Load the model up front (but only after the cheap DB check above).
        loaded, load_err = self._safe_load_phase_model(phase, device)
        if not loaded:
            status[phase] = "failed"
            errors[phase] = load_err
            self.log(f"[gpu-worker] {phase} model failed to load — "
                     f"streaming disabled: {load_err}")
            return False

        # Track which preview_ids we've already streamed so the roster
        # mop-up at the end doesn't double-process them.
        self._streamed_ids: set = set()

        # Batch size: use the configured batch for this phase.
        batch_size = self._batch_size_for(phase)
        pending: List[QueuedPreview] = []
        flush_deadline = time.time() + 2.0
        processed = 0

        self.log(f"[gpu-worker] Streaming phase '{phase}' "
                 f"(batch={batch_size}) — model held in memory")

        while True:
            self._check()
            if self.cancel.is_set():
                break

            # Drain whatever is currently available without blocking long.
            try:
                item = q.get(timeout=0.25)
            except queue.Empty:
                # No new items right now. Flush what we have if we've
                # been waiting more than the deadline (~2 s) and there
                # is anything pending.
                if pending and time.time() >= flush_deadline:
                    n = self._stream_flush(pending, phase, device)
                    processed += n
                    totals[phase] = totals.get(phase, 0) + n
                    self.progress(phase, processed,
                                  processed + q.qsize(), "")
                    pending = []
                    flush_deadline = time.time() + 2.0
                if producer_done.is_set() and q.empty():
                    break
                continue

            if item.is_sentinel():
                break

            if not enrol(item):
                continue  # dup or unresolved
            if item.preview_id in done_ids:
                self._streamed_ids.add(item.preview_id)
                continue  # already done, skip
            self._streamed_ids.add(item.preview_id)
            pending.append(item)

            # Flush when we have a full batch.
            if len(pending) >= batch_size:
                n = self._stream_flush(pending, phase, device)
                processed += n
                totals[phase] = totals.get(phase, 0) + n
                self.progress(phase, processed,
                              processed + q.qsize(), item.preview_path)
                pending = []
                flush_deadline = time.time() + 2.0

        # Final flush
        if pending and not self.cancel.is_set():
            n = self._stream_flush(pending, phase, device)
            processed += n
            totals[phase] = totals.get(phase, 0) + n

        # Terminal progress so the bar/dot lands exactly at 100% instead of
        # freezing at the last (processed + qsize) estimate (~99%).
        if not self.cancel.is_set() and processed > 0:
            self.progress(phase, processed, processed, "")

        status[phase] = "ok" if not self.cancel.is_set() else "cancelled"
        self.log(f"[gpu-worker] Streaming phase '{phase}' complete "
                 f"— {processed} processed inline with ingest")
        return True

    def _stream_flush(self, items: List[QueuedPreview],
                      phase: str, device: str) -> int:
        """Run the batch handler for `phase` on a chunk of items."""
        try:
            handler = self._batch_handler_for(phase)
            if handler is None:
                return 0
            ok = handler(items)
            return len(items) if ok else 0
        except Exception as exc:
            self.log(f"[gpu-worker] {phase} stream batch error: {exc}")
            return 0

    # ── Overlap CPU phase (runs alongside the GPU stream) ─────────────
    def _run_overlap_cpu_phase(
        self,
        phase: str,
        roster: List[QueuedPreview],
        roster_lock: threading.Lock,
        totals: Dict[str, int],
        status: Dict[str, str],
        errors: Dict[str, str],
        stop_event: threading.Event,
    ) -> None:
        """Process `phase` on the CPU, consuming `roster` incrementally as the
        streaming (GPU) phase appends to it.  Exits when `stop_event` is set
        AND the roster tail has been drained.  This is what keeps the CPU busy
        during the long Florence captioning stream instead of idling for hours.

        Each phase touches DISTINCT totals/status/errors keys, so concurrent
        dict writes from sibling workers don't collide.  AIDB.batch_write_*
        serialise internally, so concurrent writers are safe.
        """
        dev = "cpu"

        # Resume filter: don't re-process previews already done in a prior run.
        done_ids: set = set()
        if self.db is not None and self._session_id:
            try:
                done_ids = self.db.get_done_ids_for_phase(self._session_id, phase)
            except Exception:
                pass

        loaded, load_err = self._safe_load_phase_model(phase, dev)
        if not loaded:
            status[phase] = "failed"
            errors[phase] = load_err
            self.log(f"[gpu-worker] overlap {phase}@cpu model failed to load — "
                     f"phase skipped: {load_err}")
            return

        handler = self._batch_handler_for(phase)
        if handler is None:
            status[phase] = "failed"
            errors[phase] = f"no handler for {phase}"
            return

        bs = self._batch_size_for(phase)
        cursor = 0
        processed = 0
        pending: List[QueuedPreview] = []
        self.log(f"[gpu-worker] Overlap phase '{phase}'@cpu started (batch={bs})")

        def _flush() -> None:
            nonlocal processed, pending
            if not pending or self.cancel.is_set():
                return
            last_path = pending[-1].preview_path
            try:
                if handler(pending):
                    processed += len(pending)
                    totals[phase] = totals.get(phase, 0) + len(pending)
                    # Report against the live roster size so the bar climbs
                    # toward 100% as we catch up to ingest (the final flush
                    # lands processed == roster size == 100%).
                    with roster_lock:
                        tot = len(roster)
                    self.progress(phase, processed, max(tot, processed),
                                  last_path)
            except Exception as exc:
                self.log(f"[gpu-worker] overlap {phase} batch error: {exc}")
            pending = []

        while True:
            if self.cancel.is_set():
                break
            # Snapshot any newly-enrolled items under the lock.
            with roster_lock:
                end = len(roster)
                new_items = roster[cursor:end] if end > cursor else []
            cursor = end

            for it in new_items:
                if it.preview_id in done_ids:
                    continue
                pending.append(it)
                if len(pending) >= bs:
                    _flush()

            if not new_items:
                # Caught up. Exit only once the streaming side has finished
                # appending — otherwise wait for more work.
                if stop_event.is_set():
                    break
                time.sleep(0.15)

        _flush()  # final partial batch
        status[phase] = "ok" if not self.cancel.is_set() else "cancelled"
        self.log(f"[gpu-worker] Overlap phase '{phase}'@cpu complete "
                 f"— {processed} processed concurrently with the GPU stream")

    # ── Concurrent roster phases ──────────────────────────────────────
    def _run_remaining_phases(self,
                              roster: List[QueuedPreview],
                              phases: List[str],
                              device: str,
                              totals: Dict[str, int],
                              phase_status: Dict[str, str],
                              phase_errors: Dict[str, str]) -> None:
        """Run the remaining roster phases, concurrently when it pays off.

        Rationale (user goal: max hardware utilisation, least wall-clock):
        Florence-2 captioning is the long pole on the GPU but leaves the
        CPU almost idle (observed: CPU barely above browser load).  HED
        edge detection is a small conv net that runs fine on CPU.  So
        instead of running phases one-after-another, we run them at the
        SAME TIME with a device split:

          * ONE phase keeps the GPU  (captioning if present, else the
            first remaining phase).  This honours the "1 heavy model in
            GPU at a time" baseline.
          * EVERY OTHER concurrent phase is pinned to CPU, so there is
            zero VRAM contention and zero GPU time-slicing.  HED/CLIP on
            CPU overlap Florence's GPU time for free.

        Wall-clock becomes max(per-phase time) instead of the sum.
        AIDB.batch_write_* already serialise via an internal lock, so
        concurrent writers are safe.

        Concurrency is gated:
          * Only when 2+ phases remain.
          * Only when the GPU phase actually has a GPU (device != cpu);
            on a CPU-only box we'd just be fighting over the same cores,
            so we fall back to sequential there.
        """
        gpu_is_real = device not in ("cpu", "", None)

        # Choose which phase keeps the GPU: prefer captioning (Florence),
        # since it is by far the heaviest and benefits most from the GPU.
        if "captioning" in phases:
            gpu_phase = "captioning"
        else:
            gpu_phase = phases[0]

        run_concurrent = len(phases) >= 2 and gpu_is_real

        if not run_concurrent:
            # Sequential fallback (single phase, or CPU-only box).
            reason = ("CPU-only — sequential to avoid core contention"
                      if not gpu_is_real else "single phase")
            self.log(f"[gpu-worker] Roster phases {phases} "
                     f"(sequential: {reason})")
            for phase in phases:
                if self.cancel.is_set():
                    break
                self._run_one_roster_phase(
                    roster, phase, device, totals,
                    phase_status, phase_errors)
            return

        # Concurrent path: gpu_phase on `device`, the rest on CPU.
        cpu_phases = [p for p in phases if p != gpu_phase]
        self.log(
            f"[gpu-worker] Concurrent roster phases — "
            f"{gpu_phase}@{device} ∥ "
            f"{' ∥ '.join(p + '@cpu' for p in cpu_phases)}  "
            f"(GPU stays on the long pole, light phases ride the idle CPU)"
        )

        threads: List[threading.Thread] = []

        def _worker(phase: str, dev: str) -> None:
            self._run_one_roster_phase(
                roster, phase, dev, totals,
                phase_status, phase_errors)

        # Launch CPU phases first so they start immediately, then run the
        # GPU phase on this thread (no need to spawn an extra thread for it).
        for phase in cpu_phases:
            t = threading.Thread(
                target=_worker, args=(phase, "cpu"),
                name=f"bl-phase-{phase}", daemon=True)
            t.start()
            threads.append(t)

        # Run the GPU phase inline on the worker thread.
        _worker(gpu_phase, device)

        # Wait for the CPU phases to finish too.
        for t in threads:
            t.join()

    def _run_one_roster_phase(self,
                              roster: List[QueuedPreview],
                              phase: str,
                              device: str,
                              totals: Dict[str, int],
                              phase_status: Dict[str, str],
                              phase_errors: Dict[str, str]) -> None:
        """Run a single roster phase and record its outcome."""
        count, err = self._safe_run_phase(roster, phase, device)
        totals[phase] = count
        if err:
            phase_status[phase] = "failed"
            phase_errors[phase] = err
            self.log(f"[gpu-worker] Phase {phase} FAILED — {err}")
        else:
            phase_status[phase] = "ok"
            self.log(f"[gpu-worker] Phase {phase} complete "
                     f"— {count} processed  (device={device})")

    def _safe_run_phase(self, roster: List[QueuedPreview],
                        phase: str, device: str) -> Tuple[int, str]:
        """Wrap _run_phase_over_roster to capture errors per-phase
        instead of letting one bad phase abort the whole worker."""
        try:
            count = self._run_phase_over_roster(roster, phase, device)
            return count, ""
        except Exception as exc:
            return 0, str(exc)[:240]

    def _safe_load_phase_model(self, phase: str,
                               device: str) -> Tuple[bool, str]:
        """Load the model for `phase` and return (ok, error_msg)."""
        try:
            if phase == "scoring":
                if self.scorer is None:
                    from ai_process import AestheticScorer
                    self.scorer = AestheticScorer(
                        getattr(self.config, "model_path", Path("model.pt")),
                        device,
                    )
                return (self.scorer.load(self.log), "")
            if phase == "captioning":
                if self.captioner is None:
                    from ai_process import FlorenceCaptioner
                    _attn = getattr(self.config, "attn_implementation", "eager")
                    _fp32 = getattr(self.config, "force_fp32", False)
                    self.captioner = FlorenceCaptioner(device, _attn, _fp32)
                return (self.captioner.load(self.log), "")
            if phase == "edge_maps":
                if self.edger is None:
                    from ai_process import EdgeMapper
                    self.edger = EdgeMapper(device)
                return (self.edger.load(self.log), "")
            return (False, f"unknown phase: {phase}")
        except Exception as exc:
            return (False, str(exc)[:240])

    def _batch_size_for(self, phase: str) -> int:
        if phase == "scoring":
            return max(1, int(getattr(self.config, "score_batch_size", 32)))
        if phase == "captioning":
            return max(1, int(getattr(self.config, "caption_batch_size", 8)))
        if phase == "edge_maps":
            return max(1, int(getattr(self.config, "edge_batch_size", 16)))
        return 1

    def _batch_handler_for(self, phase: str
                           ) -> Optional[Callable[[List[QueuedPreview]], bool]]:
        if phase == "scoring":
            return self._score_batch
        if phase == "captioning":
            return self._caption_batch
        if phase == "edge_maps":
            return self._edge_batch
        return None

    def _run_phase_over_items(self, items: List[QueuedPreview],
                              phase: str, device: str,
                              already_loaded: bool = False) -> int:
        """Process an arbitrary list of items through `phase`. Used for
        the mop-up batch after streaming ends."""
        if not items:
            return 0
        if not already_loaded:
            ok, err = self._safe_load_phase_model(phase, device)
            if not ok:
                self.log(f"[gpu-worker] {phase} load failed for mop-up: {err}")
                return 0
        handler = self._batch_handler_for(phase)
        if handler is None:
            return 0
        bs = self._batch_size_for(phase)
        n = 0
        for i in range(0, len(items), bs):
            if self.cancel.is_set():
                break
            chunk = items[i:i + bs]
            if handler(chunk):
                n += len(chunk)
        return n

    # ── per-phase iteration (over the in-memory roster) ───────────────
    def _run_phase_over_roster(self, roster: List[QueuedPreview],
                               phase: str, device: str) -> int:
        # ── Resume filter: skip already-done previews ────────────────
        done_ids: set = set()
        if self.db is not None and self._session_id:
            try:
                done_ids = self.db.get_done_ids_for_phase(
                    self._session_id, phase)
            except Exception:
                pass

        todo = [it for it in roster if it.preview_id not in done_ids]
        skipped = len(roster) - len(todo)
        if skipped > 0:
            self.log(
                f"[gpu-worker] Phase {phase}: {skipped}/{len(roster)} "
                f"already done — skipping"
            )
        if not todo:
            self.log(
                f"[gpu-worker] Phase {phase}: all {len(roster)} "
                f"already done — nothing to process"
            )
            return len(roster)  # report full count as "processed"

        # Load model + pick batch size + pick batch handler
        if phase == "scoring":
            if self.scorer is None:
                from ai_process import AestheticScorer
                self.scorer = AestheticScorer(
                    getattr(self.config, "model_path", Path("model.pt")),
                    device,
                )
            if not self.scorer.load(self.log):
                self.log("[gpu-worker] Scorer failed to load — skipping phase")
                return 0
            batch_size = max(1, int(getattr(self.config, "score_batch_size", 32)))
            process_fn = self._score_batch
        elif phase == "captioning":
            if self.captioner is None:
                from ai_process import FlorenceCaptioner
                _attn = getattr(self.config, "attn_implementation", "eager")
                _fp32 = getattr(self.config, "force_fp32", False)
                self.captioner = FlorenceCaptioner(device, _attn, _fp32)
            if not self.captioner.load(self.log):
                self.log("[gpu-worker] Captioner failed to load — skipping phase")
                return 0
            batch_size = max(1, int(getattr(self.config, "caption_batch_size", 8)))
            process_fn = self._caption_batch
        elif phase == "edge_maps":
            if self.edger is None:
                from ai_process import EdgeMapper
                self.edger = EdgeMapper(device)
            if not self.edger.load(self.log):
                self.log("[gpu-worker] Edger failed to load — skipping phase")
                return 0
            batch_size = max(1, int(getattr(self.config, "edge_batch_size", 16)))
            process_fn = self._edge_batch
        else:
            return 0

        total = len(todo)
        processed = skipped  # count previously-done items as processed
        idx = 0
        while idx < total:
            self._check()
            if self.cancel.is_set():
                break
            batch = todo[idx:idx + batch_size]
            idx += len(batch)
            try:
                ok = process_fn(batch)
                if ok:
                    processed += len(batch)
                    self.progress(phase, processed, len(roster), "")
            except Exception as exc:
                self.log(f"[gpu-worker] {phase} batch error: {exc}")
        return processed

    # ── DB lookup helper ─────────────────────────────────────────────
    def _resolve_preview(self, file_id: int) -> Tuple[int, str]:
        if self.db is None or not file_id:
            return 0, ""
        try:
            row = self.db.conn.execute(
                "SELECT preview_id, preview_path FROM previews WHERE file_id=?",
                (file_id,),
            ).fetchone()
            if row:
                return int(row[0]), str(row[1])
        except Exception as exc:
            self.log(f"[gpu-worker] preview lookup error: {exc}")
        return 0, ""

    # ── batch handlers ────────────────────────────────────────────────
    def _score_batch(self, items: List[QueuedPreview]) -> bool:
        from ai_process import ScorePayload
        if self.scorer is None or self.db is None:
            return False
        payloads: List[Any] = []
        batch_scores: List[Dict[str, float]] = []
        for it in items:
            p = Path(it.preview_path)
            if not p.is_absolute():
                p = SCRIPT_DIR / p
            if not p.exists():
                continue
            try:
                from PIL import Image
                with Image.open(p) as img:
                    img_rgb = img.convert("RGB")
                scores = self.scorer.score(img_rgb)
                payloads.append(ScorePayload(it.preview_id, scores))
                batch_scores.append(scores)
            except Exception as exc:
                self.log(f"    ✗ score {p.name}: {exc}")
        if payloads:
            self.db.batch_write_scores(payloads)
        # Interleaved score diagnostics (mode controlled live from the GUI:
        # "^" = compact per-batch averages/deltas, "v" = verbose per-image).
        if batch_scores:
            self._log_score_batch(batch_scores)
        return True

    # ── score-logging (interleaves with ingest DSC x→x lines) ──────────
    # Order in which categories are printed; short tags keep the line tight.
    _SCORE_TAGS = [
        ("overall", "ovr"), ("quality", "qual"), ("composition", "comp"),
        ("lighting", "lgt"), ("color", "col"), ("dof", "dof"),
        ("content", "cont"),
    ]

    def _score_mode(self) -> str:
        """Current scorer log mode: '^' (delta/summary) or 'v' (verbose).

        Read live via the optional getter so the GUI's clickable green ball
        affects NEW batches only; default is '^'.
        """
        getter = getattr(self.config, "score_log_mode_getter", None)
        if callable(getter):
            try:
                m = getter()
                if m in ("^", "v"):
                    return m
            except Exception:
                pass
        return "^"

    def _log_score_batch(self, batch_scores: List[Dict[str, float]]) -> None:
        mode = self._score_mode()
        if mode == "v":
            # Verbose: print every image's full scores as they came in.
            for sc in batch_scores:
                parts = [f"{tag}={sc.get(cat, 0.0):.2f}"
                         for cat, tag in self._SCORE_TAGS]
                self.log("    [score v] " + "  ".join(parts))
            return

        # Compact "^" mode: one line per batch.
        n = len(batch_scores)
        avg: Dict[str, float] = {}
        for cat, _tag in self._SCORE_TAGS:
            avg[cat] = sum(s.get(cat, 0.0) for s in batch_scores) / max(n, 1)

        prev = getattr(self, "_prev_score_avg", None)
        if prev is None:
            # FIRST batch: absolute averages, no deltas.
            parts = [f"{tag} {avg[cat]:.2f}"
                     for cat, tag in self._SCORE_TAGS]
            self.log(f"    [score ^] avg{n}  " + "  ".join(parts))
        else:
            # Subsequent batches: per-category delta vs the previous batch.
            parts = []
            for cat, tag in self._SCORE_TAGS:
                d = avg[cat] - prev.get(cat, avg[cat])
                if d > 0.0049:
                    arrow = f"▲{d:.2f}"
                elif d < -0.0049:
                    arrow = f"▼{abs(d):.2f}"
                else:
                    arrow = "▬"          # unchanged (within ±0.005)
                parts.append(f"{tag} {avg[cat]:.2f}{arrow}")
            self.log(f"    [score ^] avg{n} Δ  " + "  ".join(parts))

        self._prev_score_avg = avg

    # Sentinels around green spans for the GUI caption-cleaner diagnostic
    # (must match batchline_gui.BatchlineGUI.GREEN_OPEN/CLOSE).
    GREEN_OPEN = "\x01"
    GREEN_CLOSE = "\x02"

    def _caption_mode(self) -> str:
        """'^' = show a short head of every cleaned caption in the log;
        any other value = show nothing. Read live from the GUI."""
        getter = getattr(self.config, "caption_log_mode_getter", None)
        if callable(getter):
            try:
                return "^" if getter() == "^" else ""
            except Exception:
                pass
        return "^"

    def _get_caption_cleaner(self):
        """Lazy, cached HesitancyParser (or None)."""
        if hasattr(self, "_cap_cleaner"):
            return self._cap_cleaner
        cleaner = None
        try:
            from hesitancy_parser import get_parser
            cleaner = get_parser(str(SCRIPT_DIR))
        except Exception:
            cleaner = None
        self._cap_cleaner = cleaner
        return cleaner

    def _caption_batch(self, items: List[QueuedPreview]) -> bool:
        from ai_process import CaptionPayload
        if self.captioner is None or self.db is None:
            return False
        cleaner = self._get_caption_cleaner()
        mode = self._caption_mode()
        payloads: List[Any] = []
        for it in items:
            p = Path(it.preview_path)
            if not p.is_absolute():
                p = SCRIPT_DIR / p
            if not p.exists():
                continue
            try:
                from PIL import Image
                import time
                with Image.open(p) as img:
                    img_rgb = img.convert("RGB")
                t0 = time.monotonic()
                raw = self.captioner.caption(img_rgb)
                elapsed_s = time.monotonic() - t0
                # Clean via hesitancy rules; capture the green-marked
                # diagnostic string for the log.
                cleaned, marked = raw, raw
                if cleaner is not None:
                    try:
                        cleaned, marked = cleaner.clean_caption_diag(raw)
                    except Exception:
                        cleaned = (cleaner.clean_caption(raw)
                                   if hasattr(cleaner, "clean_caption") else raw)
                        marked = cleaned
                payloads.append(CaptionPayload(it.preview_id, cleaned))
                if mode == "^":
                    self._log_caption_head(marked, elapsed_s)
            except Exception as exc:
                self.log(f"    ✗ caption {p.name}: {exc}")
        if payloads:
            self.db.batch_write_captions(payloads)
        return True

    def _log_caption_head(self, marked: str, elapsed_s: float, head_chars: int = 90) -> None:
        """Emit a short head of the cleaned caption to the log, preserving
        the green sentinels (truncation never splits a sentinel pair)."""
        # Count only visible chars toward the head limit.
        out = []
        visible = 0
        in_green = False
        for ch in marked:
            if ch == self.GREEN_OPEN:
                in_green = True; out.append(ch); continue
            if ch == self.GREEN_CLOSE:
                in_green = False; out.append(ch); continue
            if visible >= head_chars:
                break
            out.append(ch); visible += 1
        if in_green:
            out.append(self.GREEN_CLOSE)  # close a dangling span
        s = "".join(out)
        ell = "…" if visible >= head_chars else ""
        self.log(f"    [{elapsed_s:.3f}] {s}{ell}")

    def _edge_batch(self, items: List[QueuedPreview]) -> bool:
        from ai_process import EdgePayload, EDGE_MAP_ENCODING
        if self.edger is None or self.db is None:
            return False
        payloads: List[Any] = []
        for it in items:
            p = Path(it.preview_path)
            if not p.is_absolute():
                p = SCRIPT_DIR / p
            if not p.exists():
                continue
            try:
                from PIL import Image
                with Image.open(p) as img:
                    img_rgb = img.convert("RGB")
                data = self.edger.detect(img_rgb)
                payloads.append(EdgePayload(it.preview_id, data, EDGE_MAP_ENCODING))
            except Exception as exc:
                self.log(f"    ✗ edge {p.name}: {exc}")
        if payloads:
            self.db.batch_write_edge_maps(payloads)
        return True

    # ── teardown ──────────────────────────────────────────────────────
    def _unload_all(self) -> None:
        for m in (self.scorer, self.captioner, self.edger):
            if m is not None:
                try:
                    m.unload(self.log)
                except Exception:
                    pass

    def _close_db(self) -> None:
        if self.db is not None:
            try:
                self.db.close()
            except Exception:
                pass
            self.db = None


# ════════════════════════════════════════════════════════════════════════════
# PIPELINE — holds queue + threads together
# ════════════════════════════════════════════════════════════════════════════

class ConcurrentPipeline:
    """Holds the queue, producer thread, GPU worker, and I/O monitor."""

    def __init__(self,
                 scheduler: BatchlineScheduler,
                 log: Callable[[str], None] = print,
                 progress: Optional[Callable[[str, int, int, str], None]] = None,
                 cancel: Optional[threading.Event] = None,
                 on_queue_depth: Optional[Callable[[int], None]] = None):
        self.scheduler = scheduler
        self.log = log
        self.progress = progress or (lambda *a, **kw: None)
        self.cancel = cancel or threading.Event()
        self.on_queue_depth = on_queue_depth or (lambda _d: None)
        self.queue: "queue.Queue[QueuedPreview]" = queue.Queue(
            maxsize=scheduler.config.max_queue_depth
        )
        self._producer_done = threading.Event()
        self._ingest_summary: Optional[Any] = None
        self._ai_result: Optional[Dict[str, Any]] = None
        self._summary_lock = threading.Lock()
        
        self._pause_event = threading.Event()
        self._pause_event.set()
        self._producer_engine = None
        self._consumer_engine = None

    def pause(self) -> None:
        self._pause_event.clear()
        if self._producer_engine is not None:
            self._producer_engine.pause()
        if self._consumer_engine is not None:
            self._consumer_engine.pause()

    def resume(self) -> None:
        self._pause_event.set()
        if self._producer_engine is not None:
            self._producer_engine.resume()
        if self._consumer_engine is not None:
            self._consumer_engine.resume()

    @property
    def is_paused(self) -> bool:
        return not self._pause_event.is_set()

    def queue_depth(self) -> int:
        try:
            return self.queue.qsize()
        except Exception:
            return 0

    def run(self,
            source_folder: str,
            session_id: Optional[int] = None,
            session_name: Optional[str] = None,
            device: str = "auto",
            db_path: Path = DEFAULT_DB_PATH,
            preview_root: Path = DEFAULT_PREVIEW_ROOT,
            skip: Optional[Dict[str, bool]] = None,
            monitor: Optional[Any] = None,
            hdd_dest: Optional[Path] = None,
            hdd_monitor: Optional[Any] = None,
            sd_mode: bool = False,
            force_fp32: bool = False,
            score_log_mode_getter: Optional[Callable[[], str]] = None,
            caption_log_mode_getter: Optional[Callable[[], str]] = None,
            ) -> Dict[str, Any]:

        skip = skip or {}
        cfg = self.scheduler.config

        # ── Build AI config ────────────────────────────────────────────
        from ai_process import AIConfig
        ai_cfg = AIConfig(
            skip_scoring=skip.get("scoring", False),
            skip_captioning=skip.get("captioning", False),
            skip_edge_maps=skip.get("edge_maps", False),
            score_batch_size=cfg.score_batch,
            caption_batch_size=cfg.florence_batch,
            edge_batch_size=cfg.edge_batch,
            device=device if device != "auto" else cfg.device,
            model_path=Path("model.pt"),
            db_path=db_path,
            caption_first=cfg.caption_first,
            attn_implementation=getattr(cfg, "attn_implementation", "eager"),
            force_fp32=force_fp32,
            score_log_mode_getter=score_log_mode_getter,
            caption_log_mode_getter=caption_log_mode_getter,
        )

        # ── Producer ───────────────────────────────────────────────────
        def producer() -> None:
            try:
                engine = BatchlineLocalEngine(
                    db_path=db_path,
                    preview_root=preview_root,
                    preview_queue=self.queue,
                    log=self.log,
                    progress=self.progress,
                    cancel=self.cancel,
                    monitor=monitor,
                    hdd_dest=hdd_dest,
                    hdd_monitor=hdd_monitor,
                    sd_mode=sd_mode,
                )
                self._producer_engine = engine
                if self.is_paused:
                    engine.pause()
                result = engine.run(source_folder, session_id, session_name)
                with self._summary_lock:
                    self._ingest_summary = result
            except Exception as exc:
                import traceback as _tb
                self.log(f"[producer] fatal: {exc}")
                self.log(_tb.format_exc())
            finally:
                self._producer_done.set()
                # Belt-and-braces sentinel (BatchlineLocalEngine.run also
                # pushes one in its finally clause; the second is a no-op
                # because the consumer breaks on the first).
                try:
                    self.queue.put(make_sentinel(), timeout=5.0)
                except queue.Full:
                    pass

        # ── GPU worker ─────────────────────────────────────────────────
        def gpu_worker() -> None:
            try:
                engine = ConcurrentAIEngine(
                    config=ai_cfg,
                    log=self.log,
                    progress=self.progress,
                    cancel=self.cancel,
                )
                self._consumer_engine = engine
                if self.is_paused:
                    engine.pause()
                res = engine.run_concurrent(
                    self.queue, self._producer_done,
                    phase_order=cfg.phase_order,
                    gpu_start_threshold=cfg.gpu_start_threshold,
                    device=ai_cfg.device,
                )
                with self._summary_lock:
                    self._ai_result = res
            except Exception as exc:
                self.log(f"[gpu-worker] fatal: {exc}")
                with self._summary_lock:
                    self._ai_result = {"status": "error", "error": str(exc)}

        # ── Queue-depth ticker (cheap; helps the GUI status bar) ─────
        def depth_ticker() -> None:
            while not self._producer_done.is_set() or self.queue_depth() > 0:
                if self.cancel.is_set():
                    return
                try:
                    self.on_queue_depth(self.queue_depth())
                except Exception:
                    pass
                time.sleep(0.25)
            try:
                self.on_queue_depth(self.queue_depth())
            except Exception:
                pass

        # ── Start threads ──────────────────────────────────────────────
        t_prod = threading.Thread(target=producer, name="bl-producer", daemon=True)
        t_gpu = threading.Thread(target=gpu_worker, name="bl-gpu", daemon=True)
        t_depth = threading.Thread(target=depth_ticker, name="bl-depth", daemon=True)

        io_mon: Optional[LiveIOMonitor] = None
        if monitor is not None:
            io_mon = LiveIOMonitor(monitor, self.scheduler, log=self.log)
            io_mon.start()

        t_prod.start()
        t_gpu.start()
        t_depth.start()

        # ── Wait ───────────────────────────────────────────────────────
        try:
            t_prod.join()
            self._producer_done.set()
            t_gpu.join()
            t_depth.join(timeout=2.0)
        finally:
            if io_mon is not None:
                io_mon.stop()

        with self._summary_lock:
            return {
                "status": ("cancelled" if self.cancel.is_set()
                           else "completed"),
                "ingest": self._ingest_summary,
                "ai": self._ai_result,
            }


# ════════════════════════════════════════════════════════════════════════════
# Top-level helper used by the GUI
# ════════════════════════════════════════════════════════════════════════════

def run_batchline(source_folder: str,
                  session_id: Optional[int] = None,
                  session_name: Optional[str] = None,
                  device: str = "auto",
                  db_path: Path = DEFAULT_DB_PATH,
                  preview_root: Path = DEFAULT_PREVIEW_ROOT,
                  log: Callable[[str], None] = print,
                  progress: Optional[Callable[[str, int, int, str], None]] = None,
                  cancel: Optional[threading.Event] = None,
                  skip: Optional[Dict[str, bool]] = None,
                  monitor: Optional[Any] = None,
                  hdd_dest: Optional[Path] = None,
                  hdd_monitor: Optional[Any] = None,
                  sd_mode: bool = False,
                  on_queue_depth: Optional[Callable[[int], None]] = None,
                  on_scheduler: Optional[Callable[["BatchlineScheduler"], None]] = None,
                  attn_implementation: str = "eager",
                  force_fp32: bool = False,
                  score_log_mode_getter: Optional[Callable[[], str]] = None,
                  caption_log_mode_getter: Optional[Callable[[], str]] = None,
                  on_pipeline_created: Optional[Callable[["ConcurrentPipeline"], None]] = None,
                  ) -> Dict[str, Any]:
    """One-shot concurrent pipeline. Returns a dict {ingest, ai, status}."""
    cancel = cancel or threading.Event()

    sched = BatchlineScheduler(log=log)
    sched.calibrate(source_folder, requested_device=device,
                     attn_implementation=attn_implementation)
    if on_scheduler is not None:
        try:
            on_scheduler(sched)
        except Exception:
            pass

    pipeline = ConcurrentPipeline(
        scheduler=sched,
        log=log,
        progress=progress,
        cancel=cancel,
        on_queue_depth=on_queue_depth,
    )

    if on_pipeline_created is not None:
        try:
            on_pipeline_created(pipeline)
        except Exception:
            pass

    return pipeline.run(
        source_folder=source_folder,
        session_id=session_id,
        session_name=session_name,
        device=device,
        db_path=db_path,
        preview_root=preview_root,
        skip=skip,
        monitor=monitor,
        hdd_dest=hdd_dest,
        hdd_monitor=hdd_monitor,
        sd_mode=sd_mode,
        force_fp32=force_fp32,
        score_log_mode_getter=score_log_mode_getter,
        caption_log_mode_getter=caption_log_mode_getter,
    )


# ════════════════════════════════════════════════════════════════════════════
# CLI ENTRY POINT
# (Replaces the old batchline.py launcher — no separate entry file.)
# ════════════════════════════════════════════════════════════════════════════

def _gui() -> int:
    try:
        from batchline_gui import main as gui_main
    except ImportError as exc:
        print(f"[batchline] GUI import failed: {exc}")
        print("[batchline] Run installer.py first.")
        return 1
    return gui_main()


def _cli(source: str, *, device: str, session_name: Optional[str],
         batch: bool, skip: Dict[str, bool],
         db_path: Path, preview_root: Path,
         resume: Optional[int]) -> int:
    cancel = threading.Event()

    def log(msg: str = "") -> None:
        print(msg)

    # ── degraded-mode check ─────────────────────────────────────────
    # If AI model weights aren't on disk, force-skip the matching phases
    # and tell the user why. This matches what the GUI does in
    # _report_degraded_mode(); the two front-ends agree on what "AI is
    # available" means.
    try:
        from ai_process import _hf_cached
        from local_processor import (
            FLORENCE_MODEL_ID, CLIP_MODEL_ID, HED_MODEL_ID, MODEL_PT_PATH,
        )
        forced_skips: List[str] = []
        if not MODEL_PT_PATH.exists() or not _hf_cached(CLIP_MODEL_ID):
            if not skip.get("scoring"):
                skip["scoring"] = True
                forced_skips.append("scoring (needs CLIP + model.pt)")
        if not _hf_cached(FLORENCE_MODEL_ID):
            if not skip.get("captioning"):
                skip["captioning"] = True
                forced_skips.append("captioning (needs Florence-2)")
        if not _hf_cached(HED_MODEL_ID):
            if not skip.get("edge_maps"):
                skip["edge_maps"] = True
                forced_skips.append("edge_maps (needs HED weights)")
        if forced_skips:
            log("")
            log("[batchline] LIMITED FUNCTIONALITY -- AI weights missing.")
            log("[batchline] Ingest will run; the following phases are")
            log("[batchline] auto-disabled until you re-run installer.bat:")
            for s in forced_skips:
                log(f"[batchline]   - {s}")
            log("")
    except Exception as exc:
        log(f"[batchline] (could not verify AI weights: {exc})")

    def progress(phase: str, done: int, total: int, filename: str) -> None:
        if total > 0:
            pct = done * 100 // total
            print(f"\r[{phase}] {done}/{total} ({pct}%) {filename[:40]}",
                  end="", flush=True)
        else:
            print(f"\r[{phase}] {done} {filename[:40]}", end="", flush=True)

    if batch:
        log("[batchline] Concurrent batch mode enabled")
        result = run_batchline(
            source_folder=source,
            session_id=resume,
            session_name=session_name or "batchline_cli",
            device=device,
            db_path=db_path,
            preview_root=preview_root,
            log=log,
            progress=progress,
            cancel=cancel,
            skip=skip,
        )
        print()
        print(json.dumps(_jsonable(result), indent=2, default=str))
        return 0 if result.get("status") == "completed" else 1

    # ── Sequential legacy mode ─────────────────────────────────────────
    log("[batchline] Sequential mode (legacy)")
    from local_processor import LocalProcessorEngine
    from ai_process import AIProcessorEngine, AIConfig, _pick_device

    engine = LocalProcessorEngine(
        db_path=db_path, preview_root=preview_root,
        log=log, progress=progress, cancel=cancel,
    )
    r1 = engine.run(source_folder=source, session_id=resume,
                    session_name=session_name)
    print()
    print(json.dumps(r1.to_dict(), indent=2, default=str))
    if r1.status != "completed":
        return 1

    dev = _pick_device(device)
    cfg = AIConfig(
        skip_scoring=skip.get("scoring", False),
        skip_captioning=skip.get("captioning", False),
        skip_edge_maps=skip.get("edge_maps", False),
        device=dev,
        model_path=Path("model.pt"),
        db_path=db_path,
    )
    ai = AIProcessorEngine(config=cfg, log=log, progress=progress, cancel=cancel)
    r2 = ai.run(r1.session_id)
    print()
    print(json.dumps(r2, indent=2, default=str))
    return 0 if r2.get("status") == "completed" else 1


def _jsonable(obj: Any) -> Any:
    """Best-effort conversion for printing pipeline results."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if hasattr(obj, "to_dict"):
        try:
            return _jsonable(obj.to_dict())
        except Exception:
            return str(obj)
    if isinstance(obj, (str, int, float, bool)):
        return obj
    return str(obj)


def main() -> int:
    p = argparse.ArgumentParser(
        prog="orchestrator",
        description="Batchline — concurrent RAW ingest + AI pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python orchestrator.py                       # GUI\n"
            "  python orchestrator.py D:\\DCIM               # concurrent CLI\n"
            "  python orchestrator.py D:\\DCIM --no-batch    # sequential CLI\n"
            "  python orchestrator.py --list-sessions       # list resumable\n"
            "  python orchestrator.py --resume 42 D:\\DCIM   # resume session\n"
        ),
    )
    p.add_argument("source", nargs="?", default=None,
                   help="Source folder containing RAW files")
    p.add_argument("--device", default="auto",
                   choices=["auto", "cpu", "cuda", "hip", "mps"])
    p.add_argument("--session-name", default=None)
    p.add_argument("--no-batch", action="store_true",
                   help="Disable concurrent batch mode (sequential legacy)")
    p.add_argument("--db", default=str(SCRIPT_DIR / "ingest.db"))
    p.add_argument("--preview-root", default=str(SCRIPT_DIR / "previews"))
    p.add_argument("--skip-scoring", action="store_true")
    p.add_argument("--skip-captioning", action="store_true")
    p.add_argument("--skip-edge-maps", action="store_true")
    p.add_argument("--list-sessions", action="store_true",
                   help="List sessions with pending work and exit")
    p.add_argument("--resume", type=int, default=None, metavar="ID",
                   help="Resume the named session ID")
    p.add_argument("--gui", action="store_true",
                   help="Force GUI launch even with positional args set")
    args = p.parse_args()

    db_path = Path(args.db)
    preview_root = Path(args.preview_root)

    if args.list_sessions:
        try:
            from local_processor import ProcessorDB
        except Exception as exc:
            print(f"[batchline] local_processor unavailable: {exc}",
                  file=sys.stderr)
            return 2
        db = ProcessorDB(db_path)
        try:
            sessions = db.sessions_with_pending_work()
        finally:
            db.close()
        if not sessions:
            print("(no sessions with pending work)")
            return 0
        for s in sessions:
            print(f"{s.get('session_id', 0):>4}  "
                  f"{s.get('status', '?'):<12}  "
                  f"{s.get('name') or s.get('session_name', '')}")
        return 0

    if args.gui or (args.source is None and args.resume is None):
        return _gui()

    skip = {
        "scoring": args.skip_scoring,
        "captioning": args.skip_captioning,
        "edge_maps": args.skip_edge_maps,
    }
    return _cli(
        source=args.source or "",
        device=args.device,
        session_name=args.session_name,
        batch=not args.no_batch,
        skip=skip,
        db_path=db_path,
        preview_root=preview_root,
        resume=args.resume,
    )


if __name__ == "__main__":
    raise SystemExit(main())
