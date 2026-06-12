# ARCHMAP · SDHOPPER V3  (5 files, ~7.5kLoC)
# Fusion: BATCHLINE v4 grep-density + LVS deep-architecture context
# Grep fuel — zero fluff in symbol blocks. Deep context in preamble/gotchas.
# ============================================================================

## 0. FILE LIST  (name → role → lines)

  ai_process.py          1586L  AI INFERENCE: Florence-2 + CLIP scorer + HED edge maps + AIDB
  flop_eval.py            628L  GPU PROBE: baked microarch DB, Florence-2 perf model, live estimator
  hdd_diagnostics.py     1230L  DRIVE MONITOR: Linux sysfs/udev SMART, EMA contention detection, eject
  local_processor.py     2568L  INGEST ENGINE: scan/hash/exiftool/burst/DB V4 schema/SDhopper copy mode
  processor_gui.py       1475L  Tk FRONT-END: dark-theme, session picker, drive panel, phase dots, worker


## 1. ARCHITECTURE AT A GLANCE

SDHOPPER V3 is a Linux-native RAW photo pipeline (NEF/ARW) with three
hardware-aware layers:

| Layer | File | Runtime | Core Responsibility |
|-------|------|---------|---------------------|
| GUI + Control | `processor_gui.py` | Main Tk thread | Drive discovery, session resume, phase dots, worker spawn, log drain |
| Ingest + DB | `local_processor.py` | Worker thread | SHA-256 hashing, exiftool batch metadata, burst grouping, preview extraction, SQLite V4 WAL schema, SDhopper HDD copyback |
| AI Inference | `ai_process.py` | Worker thread (sequential) | CLIP aesthetic scoring, Florence-2 captioning, HED edge detection, DB batch writes |
| GPU Calibration | `flop_eval.py` | Import / init | PyTorch CUDA probe → `_GPURef` lookup → optimal batch size + time estimates |
| Drive Telemetry | `hdd_diagnostics.py` | Worker thread | `/sys/block/*/stat` read/write EMA, SMART delta, write-contention suppression, udisksctl eject |

Data (relative to SCRIPT_DIR = "workspace"):

```
workspace/
├── ingest.db            # SQLite V4 (WAL, foreign_keys) — sessions, files, bursts, previews, drive logs
│                        #   sessions(session_id, ai_status, ...)
│                        #   files(file_id, session_id, burst_id, source_hash, capture_time, ...)
│                        #   previews(preview_id, file_id, scored, captioned, edge_mapped, score_*, caption, edge_map_data)
│                        #   bursts(burst_id, session_id, burst_index, frame_count, ...)
│                        #   drive_info / drive_read_log / drive_smart_deltas (hdd_diagnostics)
├── previews/            # extracted JPEGs from RAW: {stem}_{16hex_hash}.jpg
├── model.pt             # CLIP + 7-head linear regression weights
└── hesitancy.txt        # optional caption phrase filter / replacement rules
```

---

## 2. PIPELINE PHASES & DATA FLOW

```
[GUI] → pick source / resume session → spawn Worker
   │
   ├──► LocalProcessorEngine.run() ───────────────────────────────┐
   │    Phase SCAN   → os.walk(source) → filter .nef/.arw          │
   │    Phase HASH   → SHA-256 per file (or skip if DB exists)     │
   │    Phase META   → exiftool -json batch read (2000 file chunks)│
   │    Phase BURST  → group_bursts() by Δt ≤ 200ms, same camera   │
   │    Phase INGEST → per file: preview extraction → DB upsert     │
   │                   SDhopper mode: copy RAW → HDD while ingesting │
   │    Phase SCORE  → AestheticScorer (CLIP ViT-B/32 + 7 heads)  │
   │    Phase CAPTION→ FlorenceCaptioner (Florence-2-large-PromptGen)│
   │    Phase EDGE   → EdgeMapper (HED controlnet_aux)             │
   │                                                                 │
   └──► hdd_diagnostics.DriveMonitor ──► kernel I/O EMA, SMART, DB◄┘
```

**SDhopper Mode** (auto-detected SD card):
- `_hdd_dest` is set to a fast external drive; RAWs are copied once during ingest
- `_sd_mode_active = True` triggers caption-first AI phase order (Florence is most expensive)
- Drive auto-eject after preview extraction so the card can be removed while AI runs

---

## 3. DEPENDENCY GRAPH

```
local_processor.py ──► ai_process.py   (imports: ProcessorDB, PreviewRow, payloads, constants, model IDs)
local_processor.py ──► flop_eval.py    (lazy: _try_import_flop_eval → probe_gpu, cpu_fallback)
local_processor.py ──► hdd_diagnostics.py (lazy: _try_import_drive_monitor → DriveMonitor)
local_processor.py ←── ai_process.py   (AIDB owns sqlite3 connection, uses PreviewRow from local)
processor_gui.py   ──► local_processor.py (LocalProcessorEngine, ProcessorDB, HesitancyCleaner, constants)
processor_gui.py   ──► ai_process.py   (AIProcessorEngine, AIConfig, _pick_device)
processor_gui.py   ──► hdd_diagnostics.py (DriveMonitor, scan/eject)
processor_gui.py   ──► flop_eval.py     (implicit via ai_process._pick_device)
```

No cycles. `local_processor.py` is the schema/DB root. `flop_eval.py` is a leaf.

---

## 4. THREADING MODEL

```
Main Thread (Tk) ───────────────────────────────────────────────────────
   │ event loop, widget redraw, log drain (100ms poll), timer tick (1s)
   │ opens ProcessorDB pre-flight for session picker, then CLOSES before spawn
   │
   ├─► t_worker(daemon) ── LocalProcessorEngine.run() + AIProcessorEngine.run()
   │     ├── file I/O (blocking, but DriveMonitor.timed_read wraps it)
   │     ├── exiftool subprocess (batch json, 120s timeout)
   │     ├── sqlite3 (check_same_thread=False, per-thread connections)
   │     └── PyTorch inference (GPU-bound, GIL released)
   │
   └─ UI callbacks: _on_progress (phase dots), _on_log (queue drain), _on_finish
```

**Critical thread-safety rules:**
- Tk widgets are **never** touched from `t_worker`. All UI updates are scheduled via `root.after(0, ...)`.
- SQLite connections are opened per-thread: GUI uses `ProcessorDB` briefly, worker creates its own.
- `DriveMonitor` is passed into the worker; `_log` is rebound to `self._on_log` so diagnostics appear in the GUI log.

---

## 5. ENVIRONMENT & CONFIG FLOW

| Variable | Used by | Effect |
|----------|---------|--------|
| `SDHOPPER_OFFLINE=1` | `ai_process.py` | Forces HF offline; skips socket probe |
| `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` | `ai_process.py` | Bypasses any huggingface.co reachability attempt |
| `HF_HOME` | `ai_process.py` | Cache directory for model snapshots (default `~/.cache/huggingface`) |

Config propagation path:
```
processor_gui.py _device_var → worker → AIConfig(device=...) →
  AestheticScorer(device) / FlorenceCaptioner(device) / EdgeMapper(device)
processor_gui.py _skip_score/_skip_caption/_skip_edge → AIConfig booleans
SD mode → AIConfig(caption_first=True) → captioning runs before scoring
```

---

## 6. CONSTANTS HUB  (module-level, grep targets)

### local_processor.py
  L157 SCRIPT_DIR                L158 DEFAULT_DB_PATH
  L159 DEFAULT_PREVIEW_ROOT      L160 MODEL_PT_PATH
  L161 DEFAULT_HESITANCY_PATH    L163 RAW_EXTENSIONS={.nef,.arw}
  L164 SUPPORTED_HASHES={sha256,md5}  L165 DEFAULT_HASH_ALGO="sha256"
  L171 BURST_GAP_MS=200          L172 DEFAULT_VERIFY_RATIO=0.15
  L173 VERIFY_RATIO_STEP=0.05    L174 MAX_VERIFY_RATIO=0.50
  L175 MAX_EXTRACT_ATTEMPTS=3   L177 MIN_PREVIEW_BYTES=2048
  L178 TEMP_SUFFIX=".part"      L179 MANIFEST_SUFFIX=".json"
  L181 EDGE_MAP_ENCODING="hex"  L182 EDGE_MAP_QUALITY=80
  L183 CAPTION_MODE="<MORE_DETAILED_CAPTION>"
  L189 FLORENCE_MODEL_ID="MiaoshouAI/Florence-2-large-PromptGen-v2.0"
  L190 CLIP_MODEL_ID="openai/clip-vit-base-patch32"
  L191 HED_MODEL_ID="lllyasviel/Annotators"
  L193 SCORE_CATEGORIES=(overall,quality,composition,lighting,color,dof,content)
  L201 EXIF_TAGS=(DateTimeOriginal,SubSecTimeOriginal,ExposureTime,...)
  L213 DB_VERSION_TARGET=4

### ai_process.py
  L140 SCRIPT_DIR
  L142 DEFAULT_SCORE_BATCH=32    L143 DEFAULT_CAPTION_BATCH=8
  L144 DEFAULT_EDGE_BATCH=16     L145 HF_CONNECT_TIMEOUT=3
  L146 CAPTION_MAX_DIM=1920     L147 CAPTION_MAX_NEW_TOKENS=512
  L148 CAPTION_NUM_BEAMS=3       L150 _GEN_COMPAT_ATTRS
  L153 _PATCH_SENTINEL           L230 _FLASH_IMPORT_PATTERNS
  L935 _AI_INDEXES (3 CREATE INDEX statements)

### flop_eval.py
  L83  __version__="1.1.0"
  L118 _CORES_PER_SM (dict mapping compute capability → core count)
  L234 _GPU_DB (80+ entries, _GPURef dataclass: bw, boost, fp16, tc)
  L267 _REF_MS=2000.0  _REF_BW=360.0  _REF_FP16=12.7
  L270 _BW_WEIGHT=0.70  _FP_WEIGHT=0.30
  L274 _FLORENCE_PARAMS_B=0.77  L275 _FLORENCE_VRAM_FP16=1.6
  L277 _ACTIVATION_PER_IMG=0.4   L278 _CUDA_OVERHEAD_GB=0.5
  L280 _SCORE_MS_REF=45.0        L281 _EDGE_MS_REF=80.0
  L417 _WARMUP_SKIP=1

### hdd_diagnostics.py
  L122 __version__="3.1.0-L"
  L143 SAMPLE_SIZE_SMALL=64   L144 SAMPLE_SIZE_MEDIUM=128
  L145 SAMPLE_SIZE_LARGE=256   L147 WARMUP_READS=16
  L150 SLOW_SEEK_MULTIPLIER=2.5 L151 RETRY_MULTIPLIER=6.0
  L152 TIMEOUT_ABS_MS=30000    L155 EMA_ALPHA=0.06
  L158 OUTLIER_SIGMA=2.0       L161 HDD_SEEK_FLOOR_MS=8.0
  L162 SSD_SEEK_FLOOR_MS=0.1   L164 READ_LOG_BATCH_SIZE=50
  L165 SECTOR_BYTES=512         L166 MIN_FILE_SIZE=100000
  L169 CONTENTION_CHECK_INTERVAL_MS=500
  L170 CONTENTION_WRITE_MIN_BPMS=1000
  L171 CONTENTION_TOTAL_BW_FLOOR=0.40
  L174 EXPECTED_SEQ_BPMS (HDD/SSD/NVMe/SD/unknown)
  L183 WATCHED_SMART_ATTRS (dict: attr_id → name)
  L433 SMART_DDL (drive_info, drive_read_log, drive_smart_deltas)

### processor_gui.py
  L101 SCRIPT_DIR
  L150 PHASE_ORDER=[scan,ingest,scoring,captioning,edge_maps]
  L154 PHASE_LABELS=[Scan,Ingest,Score,Caption,Edge]
  L158 AI_PHASE_START=2
  L161 C (dark-theme palette dict: bg, panel, border, fg, accent, ok, err, warn, pending, entry)
  L174 _DOT_FILL (pending/active/done/error/skip → colour)
  L175 _DOT_R=8  L176 _DOT_SPACING=80


## 7. FILE-BY-FILE SYMBOL MAP  (grep fuel)

---
### ai_process.py  (1586L) — AI Inference Subsystem
---

Module-level helpers
  L164  def _hf_online() -> bool
  L182  def _is_offline_or_conn_error(exc) -> bool
  L193  def _hf_cached(model_id) -> bool
  L202  def _hf_snapshot_dir(model_id) -> Optional[Path]
  L216  def _restore_env(key, original)
  L236  def _patch_florence_cached_file(log) -> bool
        └─ comments out flash_attn imports in modeling_florence2.py snapshot
  L309  def _configs_to_patch(model) -> List[Any]
  L321  def _patch_generation_compat(model) -> None
  L329  def _patch_florence_lang_generate(model) -> None
        └─ MRO walk to bind GenerationMixin.generate as instance method
  L364  def _stub_missing_transformers_utils() -> None
  L383  def _encode_image_bytes(buf) -> str
  L391  def _resolve_stored(stored) -> Path

AestheticScorer  L401
  L404  def __init__(model_path, device)
  L411  def load(log) -> bool
        └─ CLIPVisionModel.from_pretrained(CLIP_MODEL_ID) + torch.load(model.pt)
  L511  def score(image) -> Dict[str,float]
        └─ 7 heads, clamp [0,5] except lighting (index 3 raw)
  L528  def unload(log) -> None
        └─ .cpu()+del+gc+cuda.empty_cache

FlorenceCaptioner  L545
  L566  def __init__(device)
  L573  def load(log) -> bool
        └─ AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True,
               attn_implementation="eager", torch_dtype=fp16(cuda)/fp32(cpu))
  L682  def caption(image) -> str
        └─ thumbnail to CAPTION_MAX_DIM, processor→generate→post_process_generation
  L714  def _generate(inp) -> Any
        └─ 3-tier fallback: beam(3) → greedy(1) → _manual_generate
  L749  def _manual_generate(input_ids, pixel_values) -> Any
        └─ raw forward() loop + KV cache + argmax + eos_id bound
  L791  def unload(log) -> None

EdgeMapper  L812
  L815  def __init__(device)
  L820  def load(log) -> bool
        └─ HEDdetector.from_pretrained(HED_MODEL_ID)
  L864  def detect(image) -> str
        └─ bucket resize → WEBP → _encode_image_bytes
  L875  def unload(log) -> None

AIConfig  L892 (@dataclass)
  skip_scoring/captioning/edge_maps, score/caption/edge_batch_size,
  device, model_path, db_path, caption_first, hesitancy_cleaner

AIDB  L945
  L948  def __init__(db_path) → raises FileNotFoundError if !exists
  L975  def _connect_and_setup() → WAL+foreign_keys+row_factory
  L981  def _migrate() → add AI columns + indexes idempotently
  L1002 def _verify()
  L1010 def _cols(table) -> set
  L1016 def list_sessions() -> [dict]
  L1021 def get_session(sid) -> dict|None
  L1027 def set_ai_status(sid, status)
  L1038 def get_previews(sid) -> [PreviewRow]
  L1058 def get_unscored(sid) -> [PreviewRow]
  L1061 def get_uncaptioned(sid) -> [PreviewRow]
  L1064 def get_unmapped(sid) -> [PreviewRow]
  L1069 def batch_write_scores([ScorePayload])
  L1091 def batch_write_captions([CaptionPayload])
  L1104 def batch_write_edge_maps([EdgePayload])
  L1119 def reset_phase(sid, phase) -> int
  L1140 def ai_summary(sid) -> dict
  L1158 def close()

AIProcessorEngine  L1166
  L1175 def __init__(config, log, progress, cancel)
  L1193 def pause()
  L1197 def resume()
  L1201 @property is_paused -> bool
  L1205 def _check()
  L1213 def unload_all()
  L1219 def run(session_id) -> dict
        └─ pre-flight dep check → AIDB open → phase dispatch (caption_first vs normal)
  L1390 def _phase_scoring(sid)
  L1430 def _phase_captioning(sid)
  L1475 def _phase_edge_maps(sid)

Probes
  L1521 def _probe_ai_deps() -> Dict[str,bool]  (torch, transformers, controlnet_aux, pillow)
  L1568 def _pick_device(requested) -> str       (auto→cuda→hip→mps→cpu)

---
### flop_eval.py  (628L) — GPU Capability Evaluator
---

Lookup tables
  L118  def _cores_for_sm(major, minor) -> int
  L234  def _lookup_gpu(name) -> (Optional[_GPURef], str)

Performance model
  L284  def _estimate_ms(bw_gbps, fp16_tflops, ref_ms=_REF_MS) -> float
  L294  def _batch_scaling(batch_size) -> float
  L306  def _max_batch(vram_gb) -> int
  L417  def _robust_median(samples) -> float

Dataclasses
  L138  @dataclass _GPURef(bw, boost, fp16, tc)
  L319  @dataclass GPUProfile
        └─ vram_gb, caption_time_estimate, score_time_estimate,
           edge_time_estimate, total_ai_estimate, summary_lines, to_dict
  L435  @dataclass LiveEstimator
        └─ record_caption, record_score, record_edge,
           caption_remaining, score_remaining, edge_remaining

Public API
  L479  def probe_gpu(device_index=0) -> Optional[GPUProfile]
        └─ PyTorch CUDA props → _lookup_gpu → _estimate_ms → optimal_batch (power-of-2 ≤ 32)
  L564  def make_estimator(profile=None, device_index=0) -> Optional[LiveEstimator]
  L578  def cpu_fallback_profile() -> GPUProfile
        └─ scales by sqrt(cores/8), ref 12s/image on 8-core Zen3

---
### hdd_diagnostics.py  (1230L) — Drive Health Monitor
---

Dataclasses
  L201  @dataclass DriveInfo
        (device_path, parent_device, drive_type, model_name, serial_number,
         firmware, capacity_bytes, filesystem, mount_point, rotational,
         smart_accessible, smart_mode, has_io_stats, is_removable, is_sd_card)
  L220  @dataclass DiskIOSnapshot
        └─ read_ios, read_sectors, read_time_ms, write_ios, write_sectors,
           write_time_ms, io_time_ms, timestamp, read_bytes, delta, to_dict
  L259  @dataclass ReadEvent
        (file_path, file_size_bytes, read_start_ts, read_end_ts, read_time_ms,
         expected_ms, flag, detail, read_type, outlier, contention)
  L273  @dataclass ThroughputStats
        └─ count, total_bytes, total_ms, ema_bpms, seek_floor_ms,
           _rolling_mean, _rolling_var, _rolling_n, _clean_count,
           update, expected_time, avg_mbps, ema_mbps, stddev_mbps, summary_dict

Helpers
  L410  def _run_cmd(cmd, timeout=10) -> Optional[str]
  L419  def _read_sysfs(path) -> Optional[str]
  L426  def _unescape_octal(s) -> str
  L483  def ensure_tables(db_conn)

DriveMonitor  L491
  L494  def __init__(log=print)
  L519  def ensure_tables(db_conn)
  L526  def classify_drive(path) -> DriveInfo
        └─ /sys/block/*/queue/rotational, udevadm, lsblk, findmnt
  L603  def _resolve_device(path) -> Optional[str]
  L626  def _resolve_parent(device) -> Optional[str]
        └─ partition → whole disk (nvme0n1p1 → nvme0n1, sda1 → sda)
  L664  def eject_drive() -> bool
        └─ udisksctl power-off → fallback eject
  L692  def try_smart(device) -> (Optional[dict], str)
        └─ smartctl -j -a (sudo fallback), permission_denied vs full
  L715  @staticmethod def extract_watched_attrs(smart_json) -> Dict[int,dict]
  L731  @staticmethod def diff_smart(before, after) -> [dict]
  L756  def start_session(db_conn, session_id, source_path) -> Optional[int]
        └─ classify, SMART baseline, io snapshot, INSERT drive_info
  L810  def end_session()
        └─ io snapshot delta, contention sweep (invalidate false flags),
           UPDATE drive_info with throughput_json + smart_end
  L865  def capture_io_snapshot(parent_device) -> Optional[DiskIOSnapshot]
  L883  def _check_contention() -> bool
        └─ poll /sys/block/stat; if write≥1MB/s AND total BW≥40% expected → contention_active
  L935  def log_file_read(...)
        └─ Welford update, 2σ outlier rejection, EMA, flagging (slow_seek/retry/timeout),
            contention suppression, _read_buffer batching
  L991  def _flush_read_buffer()
  L1009 def timed_read(func, file_path, file_size_bytes, batch=False) -> Any
  L1019 def timed_write(func, file_path, file_size_bytes) -> Any
  L1031 def _log_file_write(...)
        └─ mirrors log_file_read for HDD write telemetry
  L1101 def _flush_write_buffer()
  L1118 @property def write_ema_mbps -> float
  L1123 @property def read_ema_mbps -> float
  L1132 def benchmark(source_path, count=None) -> dict

---
### local_processor.py  (2568L) — Ingest Engine & Schema
---

Helpers
  L233  def _run(cmd, timeout=30) -> Optional[str]
  L242  def _run_ok(cmd, timeout=20) -> bool
  L251  def _now() -> str                 # UTC ISO-8601
  L256  def _slug(value, max_len=80) -> str
  L262  def _normalise_path(p) -> str
  L267  def _safe_relpath(path) -> str
  L275  def _resolve_stored(stored) -> Path
  L283  def checksum_file(path, algorithm) -> str
  L294  def _parse_datetime(value) -> Optional[str]
  L309  def _parse_float(value) -> Optional[float]
  L318  def _parse_int(value) -> Optional[int]
  L327  def _format_shutter(value) -> str
  L342  def _normalize_meta(row) -> Dict
  L366  def _bucket_size(w, h) -> Tuple[int,int]
  L377  def _try_import_flop_eval() -> Optional[tuple]
  L386  def _try_import_drive_monitor() -> Optional[type]

Phase constants
  L216  class Phase
        SCAN HASH METADATA BURSTS PREVIEW INGEST SCORING CAPTIONING EDGE_MAPS

Dataclasses
  L400  @dataclass FileRecord
  L422  @dataclass BurstRecord
  L433  @dataclass PreviewRecord
  L447  @dataclass PreviewRow
        └─ L455 @property abs_path -> Path
        └─ L459 @property exists -> bool
  L466  @dataclass ScorePayload
  L472  @dataclass CaptionPayload
  L478  @dataclass EdgePayload
  L485  @dataclass SessionSummary
        └─ L502 def to_dict()

BaseEngine  L522
  L524  @abstractmethod def run(**kwargs) -> SessionSummary
  L527  @abstractmethod def pause() -> None
  L530  @abstractmethod def resume() -> None
  L532  @property @abstractmethod def is_paused -> bool
  L536  def _check() -> None

HesitancyCleaner  L555
  L558  def __init__(hesitancy_path, log)
  L566  def _load(path) -> None
        └─ parses §1 full-line deletions, §3 pattern|replacement hedging rules
  L616  def clean(caption) -> str
        └─ line-by-line deletion → regex replacement → whitespace collapse
  L641  @property active -> bool

ProcessorDB  L764
  L767  def __init__(db_path)
  L789  def _connect_and_setup() → WAL+NORMAL+MEMORY
  L799  def _user_version() -> int
  L802  def _set_user_version(v)
  L805  def _column_names(table) -> Set[str]
  L809  def _migrate() → V1→V2→V3→V4 (idempotent, ALTER TABLE ADD COLUMN)
  L835  def _add_ai_columns() → previews + sessions AI columns
  L849  def get_or_create_session(name, source, algo) -> (int, bool)
  L877  def get_session(session_id) -> Optional[dict]
  L883  def list_sessions() -> [dict]
  L889  def update_session_counts(session_id)
  L916  def finalize_session(session_id, status="completed")
  L925  def set_ai_status(session_id, status)
  L935  def upsert_file(session_id, record) -> int
        └─ INSERT ... ON CONFLICT(file_path) DO UPDATE ...
  L979  def get_files(session_id) -> [dict]
  L986  def existing_file_paths(session_id) -> Set[str]
  L994  def insert_burst(session_id, burst) -> int
  L1007 def link_burst(file_id, burst_id)
  L1016 def upsert_preview(record) -> int
        └─ INSERT ... ON CONFLICT(file_id) DO UPDATE ...
  L1050 def get_previews_for_session(session_id) -> [PreviewRow]
  L1070 def get_pending_previews(session_id) -> [dict]
  L1090 def mark_preview_mismatch(file_id)
  L1100 def get_unscored(session_id) -> [PreviewRow]
  L1104 def get_uncaptioned(session_id) -> [PreviewRow]
  L1108 def get_unmapped(session_id) -> [PreviewRow]
  L1112 def batch_write_scores([ScorePayload])
  L1131 def batch_write_captions([CaptionPayload])
  L1144 def batch_write_edge_maps([EdgePayload])
  L1157 def reset_ai_phase(session_id, phase) -> int
  L1180 def reset_failed_previews(session_id) -> int
  L1192 def ai_summary(session_id) -> dict
  L1212 def sessions_with_pending_work() -> [dict]
  L1250 def get_session_resume_info(session_id) -> Dict
  L1276 def fixup_missing_preview_paths(session_id) -> int
        └─ re-links broken previews by basename under DEFAULT_PREVIEW_ROOT
  L1298 def close()

_SessionManifest  L1306
  L1314 def __init__(preview_root, session_id)
  L1320 def load(preview_root)
  L1330 def _migrate_sidecars(preview_root)
        └─ converts old *.jpg.json sidecars into unified JSON
  L1349 def get(source_hash) -> Optional[dict]
  L1353 def put(source_hash, preview_hash, algo, preview_path)
  L1364 def flush()
        └─ atomic .part write → rename

ExifToolManager  L1384
  L1387 def __init__(exe="exiftool")
  L1390 def available() -> bool
  L1393 def version() -> str
  L1397 def read_json(files, tags) -> [dict]
        └─ argfile-based batch, tempfile, 120s timeout
  L1418 def extract_preview(raw_path, out_path, orientation=1) -> bool
        └─ tries JpgFromRaw then PreviewImage (ARW reverses order), min size check, _fix_orientation
  L1459 @staticmethod def _fix_orientation(image_path, orientation)
        └─ PIL transpose + save JPEG q=92

Burst / SD / CLI helpers
  L1491 def group_bursts(records) -> [BurstRecord]
        └─ Δt ≤ BURST_GAP_MS, same camera_make/model, ordered by capture_time
  L1539 def scan_sd_cards(log=print) -> [dict]
        └─ scans /media, /run/media for ID_BUS=mmc or USB+removable

LocalProcessorEngine  L1588 (BaseEngine)
  L1597 def __init__(db_path, preview_root, checksum_algo, verification_ratio,
                     log, progress, cancel, confirm, monitor, hesitancy_cleaner,
                     hdd_dest, hdd_monitor, sd_mode)
  L1644 def pause()
  L1647 def resume()
  L1650 @property is_paused
  L1654 def _timed_read(func, file_path, file_size) -> Any
        └─ wraps read with DriveMonitor.timed_read (skipped if sd_mode)
  L1665 def _move_to_hdd(temp_path, dest_path, file_size)
        └─ shutil.move wrapped with DriveMonitor.timed_write
  L1681 def run(source_folder, session_id=None, session_name=None) -> SessionSummary
        └─ resume check → scan → hash → metadata → ingest (preview+hash per file) →
           burst grouping → DB finalize → return SessionSummary
  L2063 def _validate() → exiftool presence check
  L2070 def _scan(source) -> [Path] (os.walk, .nef/.arw, skip preview_root)
  L2084 def _read_metadata(raw_files) -> Dict[str,dict]
        └─ chunk 2000 files, exiftool -json batch
  L2097 def _preview_path(session_id, source_hash, file_name, subfolder) -> Path
  L2105 def _build_verify_set(rows, total) -> Set[int]
  L2126 def _process_one_preview(session_id, row, idx, total, source)
        └─ manifest check → skip if verified → extract_preview → checksum → upsert
  L2273 @staticmethod def _cli_confirm(message, default_yes=True) -> bool

CLI
  L2287 def _build_arg_parser() -> argparse.ArgumentParser
  L2447 def main() -> int

---
### processor_gui.py  (1475L) — Tk Front-End
---

SessionPickerDialog  L186 (tk.Toplevel)
  L193  def __init__(parent, sessions)
  L209  def _build(sessions)
  L257  def _btn(parent, text, cmd, bg, fg)
  L262  def _selected_sid() -> Optional[int]
  L268  def _on_resume()
  L277  def _on_fresh()

_EngineHolder  L285
  L286  def __init__()
  L290  def set(engine)
  L294  def clear()
  L298  def pause()
  L303  def resume()
  L308  @property is_paused

ProcessorGUI  L317
  L318  def __init__(root)
  L360  def _apply_style()
  L385  def _bind_keys() → F5=start, F6=pause, Escape=cancel, Ctrl+O=pick, Ctrl+L=export
  L393  def _build_ui()
  L420  def _build_header()
  L438  def _build_drive_panel()
  L468  def _rescan_drives()
  L473  def _do_drive_scan()
  L485  def _scan_external_drives() -> [dict]
        └─ /media, /run/media, filters root filesystem, dedupes by parent_device
  L597  def _populate_drives(drives)
  L662  def _use_drive_as_source(mount_point)
        └─ auto-picks DCIM/ subfolder if present
  L680  def _eject_drive(info, monitor)
  L717  def _do_auto_eject()
        └─ worker-thread safe; logs via _on_log; refreshes panel via root.after
  L768  def _build_source_row()
  L789  def _build_controls_row()
  L837  def _build_phase_strip()
  L869  def _animate_dot_swap(frame=0)
        └─ 8-frame canvas animation swapping Score↔Caption dot positions when SD mode active
  L918  def _build_log()
  L953  def _startup_check()
  L990  def _offer_resume(sessions)
  L1035 def _pick_source()
  L1046 def _update_drive_label(path)
        └─ DriveMonitor.classify_drive; auto-detects SD mode + HDD destination
  L1099 def _start_run()
  L1125 def _pause_resume()
  L1135 def _cancel_run()
  L1143 def _worker(source_folder, resume_sid, device)
        └─ Phase 1: LocalProcessorEngine.run() → Phase 2: AIProcessorEngine.run()
           Auto-eject after local if enabled; writes all logs via thread-safe _on_log
  L1273 def _finish(cancelled, error)
  L1277 def _on_finish(cancelled, error)
  L1296 def _on_progress(phase, done, total, filename)
  L1301 def _update_progress(phase, done, total, filename)
  L1317 def _on_log(msg, tag)
  L1320 def _drain_log()
  L1329 def _log_append(msg, tag)
  L1348 def _log_clear()
  L1354 def _confirm_callback(message, default_yes) -> bool
        └─ cross-thread dialog: main thread shows askyesno, blocks via Event.wait(120)
  L1369 def _start_timer()
  L1374 def _tick_timer()
  L1383 def _stop_timer()
  L1387 def _set_dot(phase, state)
  L1399 def _dot_state(phase) -> str
  L1407 def _reset_dots()
  L1415 def _set_controls(running)
  L1432 def _export_log()
  L1451 def _on_close()

Entry
  L1464 def main()


## 8. DATABASE SCHEMA V4  (local_processor.py)

```sql
-- V1 core (L650)
schema_version(version)
sessions(session_id, session_name, process_date, source_folder, checksum_algo,
         status, file_count, burst_count, preview_count, verified_count,
         mismatch_count, created_at, updated_at)
bursts(burst_id, session_id, burst_index, frame_count, start_time, end_time,
       camera_make, camera_model)
files(file_id, session_id, burst_id, file_path UNIQUE, file_name, file_ext,
      file_size_bytes, camera_make, camera_model, orientation, capture_time,
      shutter_speed, iso, aperture, focal_length_mm, focus_distance_m,
      shooting_mode, source_hash, source_hash_algo)
previews(preview_id, file_id UNIQUE, preview_path, source_hash, source_hash_algo,
         preview_hash, preview_hash_algo, preview_verified, preview_status,
         updated_at)

-- V2 AI columns (L727)
previews: scored, score_overall, score_quality, score_composition,
          score_lighting, score_color, score_dof, score_content,
          captioned, caption, edge_mapped, edge_map_data, edge_map_encoding,
          ai_updated_at
sessions: ai_status, ai_updated_at

-- V3 indexes (L749)
idx_previews_scored / captioned / edge

-- V4 extract_attempts (L755)
previews.extract_attempts INTEGER NOT NULL DEFAULT 0
```

---

## 9. KEY ALGORITHMS & FORMULAS

### Burst Clustering (local_processor.py L1491)
```
Sort by capture_time ascending.
For each next record:
    gap_ms = (current.capture_time - prev.capture_time) * 1000
    same_camera = make.lower()==make.lower() AND model.lower()==model.lower()
    if gap_ms ≤ 200 AND same_camera:
        append to current burst
    else:
        start new burst
```

### Florence-2 Flash-Attention Workaround (ai_process.py L236)
HuggingFace `check_imports()` text-scans `modeling_florence2.py` for `from flash_attn import` **before** the file is executed. Since the imports are already inside `if is_flash_attn_2_available():` blocks (which return False on systems without the C++ library), the code is safe to comment out. `_patch_florence_cached_file()` locates the HF snapshot, comments the three import lines, and appends `_PATCH_SENTINEL` to prevent double-patching.

### MRO Generate Binding (ai_process.py L329)
`Florence2LanguageForConditionalGeneration` may not expose `generate()` in transformers ≥ 4.43. The fix walks `type(lang).__mro__[1:]` to find `GenerationMixin.generate`, then binds it as an instance method via `types.MethodType(found_fn, lang)`.

### GPU Performance Model (flop_eval.py L267–L306)
```
_per_img_ms = ref_ms * (0.70 * (ref_bw / bw) + 0.30 * (ref_fp16 / fp16))
_max_batch  = max(1, floor((vram_gb - 1.6 - 0.5) / 0.4))
_opt_batch  = largest power-of-2 ≤ max_batch, capped at 32
```

### Write Contention Detection (hdd_diagnostics.py L883)
```
Poll /sys/block/<dev>/stat every 500ms.
If write_bytes/elapsed_ms ≥ 1000 bytes/ms
   AND total_bw ≥ 0.40 * expected_seq_bw:
    contention = True
    → suppress slow_seek/retry/timeout flags for the duration
```

### EMA + Outlier Rejection (hdd_diagnostics.py L273)
Welford's algorithm for rolling mean/variance; observations outside μ ± 2σ are discarded from EMA update. Seek floor prevents false flags on tiny EXIF reads:
```
expected_time_ms = seek_floor + (size_bytes / ema_bpms)
```

---

## 10. NON-OBVIOUS BEHAVIOURS / GOTCHAS

1. **Caption-first order is SD-mode only.** `processor_gui.py` swaps the Score/Caption dot order on canvas when an SD card is detected. `ai_process.py` respects `AIConfig.caption_first` to reorder phase execution.

2. **Lighting score is NOT clamped.** In `AestheticScorer.score()` (L511), all 7 heads are clamped `[0, 5]` **except** index 3 (`lighting`), which is returned raw. This preserves the model's original lighting scale.

3. **Preview integrity uses adaptive sampling.** `DEFAULT_VERIFY_RATIO=0.15` but increments by `0.05` on each mismatch up to `MAX_VERIFY_RATIO=0.50`. The first and last files plus chronological extremes are always included.

4. **Florence-2 device ping-pong is gone.** In earlier versions, `model.to(device)` was called per image. v3 moves the model to device **once** in `load()` and only unloads after the phase ends.

5. **HF offline is a three-layer fallback.** `SDHOPPER_OFFLINE` → `HF_HUB_OFFLINE` → `TRANSFORMERS_OFFLINE`. Each layer is checked by `_hf_online()` and set temporarily during `from_pretrained()` calls, then restored via `_restore_env()`.

6. **ExifTool reads are batched to 2000 files.** The argfile strategy prevents command-line length limits and keeps a single subprocess alive for the batch (though the current implementation spawns a new process per batch, not stay-open).

7. **Session manifest is a single JSON.** `_SessionManifest` replaces per-preview `.jpg.json` sidecars with `session_{id}_manifest.json`, atomic-written via `.part` temp.

8. **HDD write diagnostics share the read buffer table.** `drive_read_log` stores both reads and writes; the `read_type` column distinguishes "single", "batch", and "write".

9. **GUI auto-detects DCIM.** When a drive row shows "Use as Source", the handler prefers `<mount>/DCIM` if it exists, otherwise falls back to the mount root.

10. **Pause holds VRAM.** `AIProcessorEngine.pause()` only blocks the worker loop; models remain on GPU. Resume continues from the next pending image without reloading.

---

## 11. BUG SWEEP / CRITICAL FIXES (SDhopper v3 delta)

| # | File | Issue | Fix |
|---|------|-------|-----|
| 1 | `ai_process.py` | Florence-2 `flash_attn` ImportError on Linux without NVIDIA flash-attention library, because HF `check_imports()` text-scans imports before execution. | `_patch_florence_cached_file()` comments out the three flash_attn import lines in the cached snapshot; zero runtime impact since `is_flash_attn_2_available()` already returns False. |
| 2 | `ai_process.py` | `transformers >= 4.43` removes `generate()` from `Florence2LanguageForConditionalGeneration` MRO; caption fails with AttributeError. | `_patch_florence_lang_generate()` walks MRO to find `GenerationMixin.generate` and binds it via `types.MethodType`. |
| 3 | `local_processor.py` | SD card random reads destroy performance and card lifetime when AI re-reads RAWs for every phase. | **SDhopper mode**: copy RAWs to HDD during ingest; AI reads from fast previews only. `_hdd_dest` + `_hdd_monitor` track write telemetry. |
| 4 | `hdd_diagnostics.py` | FUSE/NTFS-3g user-space overhead skews `time.perf_counter()` read timings, producing false drive-degradation warnings. | Use `/sys/block/*/stat` kernel block-layer counters instead of wall-clock for I/O classification. Contention detection silences flags when background writes are active. |
| 5 | `local_processor.py` | Resume with missing source folder crashes because `_scan()` returns empty. | `run()` checks `existing_files` and `all_exist` on previews; if source is missing but previews are present, skips to finalization with `status=completed`. |
| 6 | `processor_gui.py` | `_animate_dot_swap()` crashes if canvas is destroyed before 8-frame animation completes. | Defensive: checks `self._dot_canvas is not None` every frame; no-op if GUI was closed. |

---

## 12. QUICK SYMBOL LOCATOR  (consolidated grep targets)

```
_hf_online / _is_offline_or_conn_error / _hf_cached / _hf_snapshot_dir
    → ai_process.py
_patch_florence_cached_file / _patch_florence_lang_generate / _stub_missing_transformers_utils
    → ai_process.py
AestheticScorer / FlorenceCaptioner / EdgeMapper / AIConfig / AIDB / AIProcessorEngine
    → ai_process.py
_probe_ai_deps / _pick_device
    → ai_process.py

cores_for_sm / _lookup_gpu / _estimate_ms / _batch_scaling / _max_batch
    → flop_eval.py
GPUProfile / LiveEstimator / probe_gpu / make_estimator / cpu_fallback_profile
    → flop_eval.py

DriveInfo / DiskIOSnapshot / ReadEvent / ThroughputStats
    → hdd_diagnostics.py
DriveMonitor / classify_drive / try_smart / start_session / end_session / capture_io_snapshot
    → hdd_diagnostics.py
_check_contention / log_file_read / timed_read / timed_write / benchmark
    → hdd_diagnostics.py

Phase / FileRecord / BurstRecord / PreviewRecord / PreviewRow / ScorePayload / CaptionPayload / EdgePayload / SessionSummary
    → local_processor.py
BaseEngine / HesitancyCleaner / ProcessorDB / _SessionManifest / ExifToolManager
    → local_processor.py
group_bursts / scan_sd_cards / checksum_file / _normalize_meta / _bucket_size
    → local_processor.py
LocalProcessorEngine / run / _scan / _read_metadata / _process_one_preview / _move_to_hdd
    → local_processor.py
_DDL_V1 / _AI_PREVIEW_COLS / _AI_SESSION_COLS / _DDL_V3_INDEXES / _DDL_V4_EXTRACT_ATTEMPTS
    → local_processor.py

SessionPickerDialog / _EngineHolder / ProcessorGUI
    → processor_gui.py
_worker / _start_run / _pause_resume / _cancel_run / _on_finish / _on_progress / _on_log
    → processor_gui.py
_scan_external_drives / _populate_drives / _use_drive_as_source / _eject_drive / _do_auto_eject
    → processor_gui.py
_animate_dot_swap / _set_dot / _dot_state / _reset_dots
    → processor_gui.py
```

---
# END OF ARCHMAP · SDHOPPER V3
