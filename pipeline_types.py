#!/usr/bin/env python3
# =============================================================================
# pipeline_types.py — Shared dataclasses for the Batchline pipeline
#
# Lives in its own module to break the cycle:
#     orchestrator <- local_adapter <- pipeline_types -> flop_eval
#
# NOTE: This file used to be called types.py but that shadows the
#       stdlib `types` module on import; never rename it back.
# =============================================================================
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from flop_eval import GPUProfile


# ── Sentinel value for "end of producer stream" ─────────────────────────────
# A QueuedPreview with preview_id == 0 AND file_id == 0 AND preview_path == ""
# means the producer is done. Consumers MUST check all three (file_id alone
# is not enough — early-resolve placeholders also have file_id and an empty
# preview_id but a non-empty preview_path).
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
    max_queue_depth: int = 256
    score_on_cpu: bool = False
    safety_factor: float = 2.0
    florence_batch: int = 8
    score_batch: int = 32
    edge_batch: int = 16
    device: str = "cpu"
    caption_first: bool = True
    attn_implementation: str = "eager"  # "eager", "sdpa", or "flash_attention_2"
