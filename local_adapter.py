#!/usr/bin/env python3
from __future__ import annotations
# =============================================================================
# local_adapter.py — Concurrent ingest adapter for the Batchline pipeline
#
# Extends local_processor.LocalProcessorEngine to stream successfully-extracted
# previews into a thread-safe queue for concurrent GPU/CPU AI workers.
#
# Renamed from batchline_local_processor.py; the "batchline_" prefix is
# redundant inside the project (the project is Batchline).
# =============================================================================

import queue
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from local_processor import LocalProcessorEngine
from flop_eval import GPUProfile

from dataclasses import dataclass, field
from typing import List



SENTINEL_PREVIEW_ID = 0
SENTINEL_FILE_ID = 0


@dataclass
class QueuedPreview:
    """Lightweight queue token representing a preview ready for AI."""
    preview_id: int
    file_id: int
    preview_path: str
    file_path: str = ""
    source_hash: str = ""

    def is_sentinel(self) -> bool:
        return (self.preview_id == SENTINEL_PREVIEW_ID
                and self.file_id == SENTINEL_FILE_ID
                and not self.preview_path)


def make_sentinel() -> QueuedPreview:
    return QueuedPreview(SENTINEL_PREVIEW_ID, SENTINEL_FILE_ID, "")


@dataclass
class MachineProfile:
    """Snapshot of the target machine at pipeline start."""
    gpu: GPUProfile
    read_mbps: float = 50.0
    write_mbps: float = 500.0
    has_flash_attn: bool = False
    cpu_cores: int = 4
    source_is_removable: bool = False
    source_is_slow: bool = False


@dataclass
class ScheduleConfig:
    """Derived scheduling parameters."""
    phase_order: List[str] = field(
        default_factory=lambda: ["captioning", "scoring", "edge_maps"]
    )
    gpu_start_threshold: int = 16
    cpu_start_threshold: int = 64
    # Queue capacity. 0 == unbounded: ingest writes previews to disk at full
    # I/O speed and enqueues lightweight tokens without ever blocking on the
    # GPU/captioner. Decoupling ingest throughput from inference is the whole
    # point of the concurrent pipeline — a bounded queue throttled ingest to
    # stay only N items ahead of Florence-2, which defeated it.
    max_queue_depth: int = 0
    # Cap on how many previews the GPU worker waits for before starting
    # (the warmup cushion). Distinct from queue capacity above.
    gpu_start_cap: int = 256
    score_on_cpu: bool = False
    safety_factor: float = 2.0
    florence_batch: int = 8
    score_batch: int = 32
    edge_batch: int = 16
    device: str = "cpu"
    caption_first: bool = True
    attn_implementation: str = "eager"  # "eager", "sdpa", or "flash_attention_2"



# How many enqueued items to buffer before flushing to the bounded queue.
# Small enough to keep GPU fed, large enough to amortise lock churn.
_FLUSH_AT = 8

# Timeout (s) when putting on the bounded queue. Producer briefly blocks here
# under backpressure; if exceeded we log + retry once more then drop the token
# (the consumer can still recover via DB scan, but we want to avoid wedging
# the producer thread forever if the GPU worker died).
_PUT_TIMEOUT = 5.0


class BatchlineLocalEngine(LocalProcessorEngine):
    """
    Ingest engine that streams freshly-extracted previews into a queue.

    The base class' ``_process_one_preview`` does the heavy work — hashing,
    extraction, DB upsert, manifest flush — and we wrap it to enqueue a
    lightweight token after a successful extraction.

    NOTE: The base class does NOT populate ``preview_path`` on the input
    ``row`` dict (it computes the path internally and writes it to the DB).
    We therefore enqueue the queue token with empty preview_path; the
    consumer resolves the real (preview_id, preview_path) from the DB by
    file_id. This is intentional — keeping the token small avoids cross-
    thread Path object churn, and a single DB SELECT per item is cheap
    next to ~2 s/image Florence-2 inference.
    """

    def __init__(self,
                 preview_queue: Optional["queue.Queue[QueuedPreview]"] = None,
                 **kwargs) -> None:
        super().__init__(**kwargs)
        self.preview_queue = preview_queue
        self._row_buffer: List[QueuedPreview] = []
        self._buf_lock = threading.Lock()
        # The base class doesn't expose any "did this row succeed?" signal,
        # so we accept that occasional skipped rows (preview already verified
        # in DB) will also be enqueued — the consumer will idempotently
        # re-process them at worst, and AIDB upserts dedupe by preview_id.

    # ── enqueue plumbing ────────────────────────────────────────────────
    def _process_one_preview(self,
                             session_id: int,
                             row: Dict[str, Any],
                             idx: int,
                             total: int,
                             source: Optional[Path] = None) -> None:
        """Run the original preview extraction, then enqueue a token."""
        super()._process_one_preview(session_id, row, idx, total, source)

        if self.preview_queue is None:
            return

        # Only file_id is reliably present on the input row. preview_id /
        # preview_path are resolved lazily by the consumer via AIDB.
        file_id = row.get("file_id")
        if not file_id:
            return

        qp = QueuedPreview(
            preview_id=0,
            file_id=int(file_id),
            preview_path="",  # consumer resolves from DB
            file_path=str(row.get("file_path", "")),
            source_hash=str(row.get("source_hash", "")),
        )
        with self._buf_lock:
            self._row_buffer.append(qp)
            should_flush = len(self._row_buffer) >= _FLUSH_AT
        if should_flush:
            self._drain_buffer()

    def _drain_buffer(self) -> None:
        if self.preview_queue is None:
            return
        with self._buf_lock:
            items = self._row_buffer[:]
            self._row_buffer.clear()
        for qp in items:
            while not self.cancel.is_set():
                try:
                    self.preview_queue.put(qp, timeout=1.0)
                    break
                except queue.Full:
                    # Bounded queue is full; retry until queue space is available or cancel is requested
                    continue

    # ── lifecycle ───────────────────────────────────────────────────────
    def run(self, source_folder: str,
            session_id: Optional[int] = None,
            session_name: Optional[str] = None) -> Any:
        """Run standard ingest, flush queue + push sentinel on completion.

        Resume-from-cache caveat: when the original source folder is no
        longer mounted but every preview is already extracted on disk,
        ``LocalProcessorEngine.run`` returns ``status="completed"``
        WITHOUT ever calling ``_process_one_preview`` — so no tokens
        reach the queue and the GPU worker sees an empty roster. We
        detect that case here and back-fill the queue from the DB so
        AI phases can still run on the cached previews. (Symptom in
        v4.1.4: "[gpu-worker] Roster built: 0 unique previews".)
        """
        result = None
        try:
            result = super().run(
                source_folder=source_folder,
                session_id=session_id,
                session_name=session_name,
            )
            return result
        finally:
            # Always flush the row buffer so partial results reach the GPU
            # worker even on cancel/error.
            try:
                self._drain_buffer()
            except Exception:
                pass

            # Resume-from-cache back-fill: if the base engine completed
            # but enqueued nothing (e.g. source missing, previews all on
            # disk), pump the existing previews into the queue from DB.
            try:
                if (result is not None
                        and getattr(result, "status", "") == "completed"
                        and self.preview_queue is not None
                        and not self._anything_enqueued()):
                    enqueued = self._backfill_from_db(
                        getattr(result, "session_id", None))
                    if enqueued > 0:
                        try:
                            self._log(
                                f"  [Resume] Back-filled {enqueued} cached "
                                f"previews into AI queue.")
                        except Exception:
                            pass
            except Exception as exc:
                try:
                    self._log(f"  [Resume] back-fill failed: {exc}")
                except Exception:
                    pass

            # Sentinel is pushed by ConcurrentPipeline.producer() in a
            # try/finally as well — pushing twice is harmless because
            # the consumer breaks on the first sentinel; the second
            # one just sits in the (now-drained) queue.
            if self.preview_queue is not None:
                try:
                    self.preview_queue.put(make_sentinel(),
                                           timeout=_PUT_TIMEOUT)
                except queue.Full:
                    pass

    # ── resume-from-cache back-fill helpers ─────────────────────────────
    def _anything_enqueued(self) -> bool:
        """Heuristic: did we push at least one real token this run?

        The queue could currently be empty because the GPU worker
        already drained it, so we use queue size as a lower-bound
        signal and combine with whether the row-buffer ever saw work.
        Cheap and correct enough: if we did real ingest work, the
        buffer flushed at least once and `qsize()` is non-zero OR
        the GPU worker drained it (in which case we don't want to
        back-fill anyway).
        """
        if self.preview_queue is None:
            return True  # nowhere to push, treat as a no-op
        try:
            if self.preview_queue.qsize() > 0:
                return True
        except Exception:
            pass
        with self._buf_lock:
            return len(self._row_buffer) > 0

    def _backfill_from_db(self, session_id: Optional[int]) -> int:
        """Enumerate previews for ``session_id`` from the DB and push a
        ``QueuedPreview`` token for each. Returns the number enqueued.

        Uses the same DB connection the engine has already opened
        (``self.db``) so we don't double-connect to sqlite.
        """
        if self.preview_queue is None or self.db is None or not session_id:
            return 0
        try:
            rows = self.db.get_previews_for_session(session_id)
        except Exception:
            return 0
        n = 0
        for row in rows:
            # `row` is a PreviewRecord-like object exposing .file_id,
            # .preview_id, .preview_path (see ProcessorDB.get_previews_for_session)
            file_id = getattr(row, "file_id", 0)
            if not file_id:
                continue
            qp = QueuedPreview(
                preview_id=int(getattr(row, "preview_id", 0) or 0),
                file_id=int(file_id),
                preview_path=str(getattr(row, "preview_path", "") or ""),
                file_path=str(getattr(row, "file_path", "") or ""),
                source_hash=str(getattr(row, "source_hash", "") or ""),
            )
            retries = 0
            while True:
                try:
                    self.preview_queue.put(qp, timeout=_PUT_TIMEOUT)
                    n += 1
                    break
                except queue.Full:
                    retries += 1
                    if retries > 120:  # 120 × ~1s wait = 2 min timeout
                        try:
                            self._log(
                                f"  [Resume] backfill gave up after "
                                f"2 min — queue still full "
                                f"(enqueued {n}/{len(rows)})"
                            )
                        except Exception:
                            pass
                        return n
                    time.sleep(1.0)  # wait for GPU worker to drain
        return n
