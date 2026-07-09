# ARCMAP v4.1.7 · BATCHLINE  (13 files, ~16kLoC)
# Every class/function/constant with line numbers — grep fuel, zero narrative.
# ============================================================================

## FILE LIST  (name → role)

  ai_process.py          2232L  AI BRAIN: scoring+captioning+HED+AIDB+sequential engine
  orchestrator.py        2021L  SCHEDULER: calibration+ConcurrentAIEngine+ConcurrentPipeline+CLI
  local_processor.py     3012L  INGEST BRAIN: scan+hash+exiftool+DB+constants hub
  local_adapter.py        310L  Queue adapter: BatchlineLocalEngine + Shared dataclasses
  batchline_gui.py       3638L  Tk front-end: drives+CUDA-escape+concurrent runner
  processor_gui.py        1534L  Legacy Tk front-end: sequential only
  flop_eval.py             607L  GPU detection+CPU fallback+offline FLOPS table
  hdd_diagnostics.py      1712L  Drive classify+SMART+throughput EMA+contention probe
  hesitancy_parser.py      445L  Caption cleaner (lazy, optional)
  installer.py            2580L  Windows bootstrapper (owner edits, off-chains)
  installer.bat             48L  Double-click wrapper
  model.pt                    –  Aesthetic-scorer weights (Linear heads on CLIP pool)


## PIPELINE TYPES  ·  local_adapter.py

  L32 @dataclass QueuedPreview
      preview_id: int  file_id: int  preview_path: str  file_path=""  source_hash=""
  L40 is_sentinel() → bool   SENTINEL_PREVIEW_ID(0)&&SENTINEL_FILE_ID(0)&&!preview_path
  L46 make_sentinel() → QueuedPreview

  L51 @dataclass MachineProfile
      gpu: GPUProfile  read_mbps  write_mbps  has_flash_attn  cpu_cores
      source_is_removable  source_is_slow

  L63 @dataclass ScheduleConfig
      phase_order=[captioning,scoring,edge_maps]  gpu_start_threshold=16
      max_queue_depth=256  safety_factor=2.0
      florence_batch=8  score_batch=32  edge_batch=16  device=cpu
      caption_first=True  attn_implementation="eager"


## CONSTANTS HUB  ·  local_processor.py

  L156 raw-ext: .nef .arw
  L167 MODEL_PT_PATH        L160 DEFAULT_DB_PATH      L161 DEFAULT_PREVIEW_ROOT
  L163 DEFAULT_HESITANCY_PATH  L165 DEFAULT_HASH_ALGO  L166 DEFAULT_VERIFY_RATIO
  L168 FLORENCE_MODEL_ID="MiaoshouAI/Florence-2-large-PromptGen-v2.0"
  L169 CLIP_MODEL_ID="openai/clip-vit-base-patch32"
  L170 HED_MODEL_ID="lllyasviel/Annotators"
  L175 SCORE_CATEGORIES=(overall,quality,composition,lighting,color,dof,content)
  L177 MIN_PREVIEW_BYTES=2048  L180 EDGE_MAP_ENCODING=hex
  L182 CAPTION_MODE=<MORE_DETAILED_CAPTION>  L197 DB_VERSION_TARGET=4
  L216 class Phase: SCAN HASH METADATA BURSTS PREVIEW INGEST SCORING CAPTIONING EDGE_MAPS

--- payload dataclasses ---
  L420 FileRecord    L442 BurstRecord    L454 PreviewRecord    L467 PreviewRow
  L486 ScorePayload  L493 CaptionPayload  L499 EdgePayload  L506 SessionSummary
  L543 BaseEngine(ABC)    L582 HesitancyCleaner (NO-OP shim)


## GPU DETECTION  ·  flop_eval.py

  L272 @dataclass GPUProfile
      name vram_bytes sm_count cuda_cores fp16_tflops bandwidth_gbps tensor_cores
      florence2_ms score_ms edge_ms optimal_batch max_batch matched_ref has_flash_attn
      .vram_gb .caption_time_estimate() .score_time_estimate() .edge_time_estimate()
      .total_ai_estimate() .summary_lines() .to_dict()

  L426 probe_gpu(device_index=0)→Optional[GPUProfile]
      imports torch, scans CUDA, matches hardcoded REF table (~80 GPUs)
      returns None if no CUDA/ROCm/MPS → caller uses cpu_fallback_profile()
  L563 cpu_fallback_profile()→GPUProfile
      name="CPU (N cores)" fp16_tflops=0 vram=0 bandwidth=0
      florence2_ms=12000/sqrt(cores/8) score_ms=200 edge_ms=500
      optimal_batch=1 max_batch=1 has_flash_attn=False matched_ref=cpu_fallback

  L205 _lookup_gpu(name)→(_GPURef,"")   L196 _probe_flash_attn()→bool
  L245 _estimate_ms(bw,fp16)→float      L254 _batch_scaling(bs)→float
  L260 _max_batch(vram_gb)→int          L410 _is_rocm_build()→bool


## HDD DIAGNOSTICS  ·  hdd_diagnostics.py

  L200 @dataclass DriveInfo
      device_path parent_device drive_type filesystem rotational model_name
      smart_mode is_sd_card is_removable capacity_bytes mount_point
  L272 @dataclass ThroughputStats
      .update(size,ms,warmup) .avg_mbps .ema_mbps .stddev_mbps .summary_dict()
  L491 class DriveMonitor
      .classify_drive(path)→DriveInfo    (Linux /sys/block; Windows stubs)
      .try_smart(device)→(dict,str)      .start_session/.end_session
      .timed_read/.timed_write            .read_ema_mbps/.write_ema_mbps
      .eject_drive()→bool                .benchmark(source,count)→dict


## HESITANCY PARSER  ·  hesitancy_parser.py

  L192 class HesitancyParser(workspace_dir)
      .clean_caption(s)→str  .matched_phrases(s)→[str]  .display_phrases(s)→[str]
      .apply_score_modifiers(caption,scores)→scores  .has_caption_rules()→bool
  L327 get_parser(workspace_dir)→HesitancyParser  (module-level cached singleton)


## AI PROCESS  ·  ai_process.py  (2112L)

### module-level helpers

  L157 _bl_compat_initialize_weights     DaViT shim (HF #38358)
  L234 _hf_online(log)→bool
      cached socket check; v4.1.7: if all 3 model dirs in HF cache → False (no socket)
  L294 _is_offline_or_conn_error(exc)→bool
  L305 _hf_cached(model_id)→bool          L323 _hf_snapshot_dir(model_id)→Path|None
  L345 _restore_env(key,original)         L365 _find_florence_modeling_files(log)→[Path]
  L417 _patch_modeling_file(target,log)→bool
  L511 _rewrite_flash_attn_blocks(content)→(str,int)
  L566 _patch_florence_cached_file(log)→bool  (comments out flash_attn imports)
  L623 _configs_to_patch(model)→[Any]
  L635 _patch_generation_compat(model)        (forced_bos/eos_token_id)
  L643 _patch_florence_lang_generate(model)   (binds generate via MRO)
  L678 _stub_missing_transformers_utils()     (monkeypatches missing HF utils)
  L697 _encode_image_bytes(buf)→str           (base64)
  L2010 _probe_ai_deps()→Dict[str,bool]       (torch/transformers/controlnet_aux/PIL)
  L2077 _pick_device(requested)→str            auto→cuda→hip→mps→cpu

--- model constants ---
  L215 HF_CONNECT_TIMEOUT=3   L216 CAPTION_MAX_DIM=1920
  L217 CAPTION_MAX_NEW_TOKENS=512   L218 CAPTION_NUM_BEAMS=3 (GPU only; CPU→greedy)
  L2103 DEFAULT_SCORE_BATCH=32  L2104 DEFAULT_CAPTION_BATCH=8  L2105 DEFAULT_EDGE_BATCH=16

### AestheticScorer  L715

  L718 __init__(model_path: Path, device: str)
  L725 load(log)→bool
      CLIP ViT-B/32 from HF → model.pt Linear heads via torch.load → model.to(device)
  L825 score(image: PIL.Image)→Dict[str,float]
      CLIPProcessor→pooler→7 heads; clamped [0,5] except lighting (index 3 raw)
  L842 unload(log)   .cpu()+del+gc

### FlorenceCaptioner  L859

  L880 __init__(device: str, attn_implementation: str="eager")
  L888 load(log)→bool
      stubs HF utils + patches flash_attn + from_pretrained(attn_implementation=self._attn)
      dtype: fp16(cuda) fp32(cpu/old-AMD)
      v4.1.7: model.to(device) ONCE here (L982); was per-call in caption()
      logs: device,dtype,attn={self._attn}
  L1009 caption(image: PIL.Image)→str
      v4.1.7: validates input_ids not None (L1027)
      v4.1.7: NO per-call .to()/.cpu() (model resident since load)
      v4.1.7: RuntimeError safety net (batch handler continues on failure)
  L1055 _generate(inp)→tensor
      v4.1.7: is_cpu = self.device=="cpu" (L1066)
      Strategy 1 beam: SKIPPED on CPU; GPU/MPS only (L1069-1083)
      Strategy 2 greedy: always tried, first choice on CPU (L1086-1098)
      Strategy 3 _manual_generate() (L1103)
      All catch (AttributeError,TypeError,ValueError)
  L1103 _manual_generate(input_ids,pixel_values)→tensor
      raw forward() loop + KV cache + argmax decoding + eos_id bound
  L1145 unload(log)  .cpu()+del+gc

### EdgeMapper  L1166

  L1169 __init__(device)  L1174 load(log)→bool  HED from controlnet_aux
  L1291 detect(image)→str (base64 PNG)  L1302 unload(log)

### AIConfig  L1319 (@dataclass)

  L1320 skip_scoring/captioning/edge_maps: bool=False
  L1324 score/caption/edge_batch_size: int
  L1327 device: str="cpu"  attn_implementation: str="eager"
  L1328 model_path: Path  db_path: Path
  L1329 caption_first: bool=False  hesitancy_cleaner: Optional[HesitancyCleaner]=None

### AIDB  L1373  (thin sqlite wrapper, own connection to ProcessorDB's file)

  L1376 __init__(db_path)→raises if !exists; ._connect_and_setup()._migrate()._verify()
  L1444 list_sessions()→[dict]          L1449 get_session(sid)→dict|None
  L1455 set_ai_status(sid,status)        L1466 get_previews(sid)→[PreviewRow]
  L1486 get_unscored(sid)→[PreviewRow]   L1489 get_uncaptioned  L1492 get_unmapped
  L1495 get_done_ids_for_phase(sid,phase)→set[int]   ** v4.1.7 NEW **
      maps phase→col: scoring→scored captioning→captioned edge_maps→edge_mapped
      used by concurrent resume filter in _run_phase_over_roster+_stream_first_phase
  L1520 batch_write_scores([ScorePayload])          UPDATE SET scored=1,score_*...
  L1542 batch_write_captions([CaptionPayload])      UPDATE SET captioned=1,caption=...
  L1555 batch_write_edge_maps([EdgePayload])        UPDATE SET edge_mapped=1,edge_map*...
  L1570 reset_phase(sid,phase)→int    L1591 ai_summary(sid)→dict  L1609 close()

### AIProcessorEngine  L1617  (sequential — NOT used by concurrent path)

  L1628 __init__(config,log,progress,cancel)
      self.scorer=AestheticScorer(config.model_path,config.device)
      self.captioner=FlorenceCaptioner(config.device, config.attn_implementation)
      self.edger=EdgeMapper(config.device)
  L1645 pause() L1649 resume() L1654 is_paused L1657 _check()
  L1671 run(sid)→dict  → _phase_scoring→_phase_captioning→_phase_edge_maps
      Each: db.get_un*ed(sid)→load model→iterate→batch_write→unload
      _phase_captioning: lazy-imports HesitancyParser, applies .clean_caption()


## SCHEDULER + CONCURRENT PIPELINE  ·  orchestrator.py  (1496L)

  L61 _cpu_cores_str(cores)→str  "4 cores"

### BatchlineScheduler  L70

  L87 __init__(log)
      self.profile: Optional[MachineProfile]  self.config=ScheduleConfig()
      self._re_derived=False (one-shot re-cal gate)  self._live_read_count=0

  L95 calibrate(source_path,requested_device="auto",attn_implementation="eager")
      → MachineProfile
      ── Device: probe_gpu() or cpu_fallback_profile(); resolved_device=_pick_device(req)
      ── Drive: DriveMonitor.classify_drive(source_path)
          SD→20MB/s  HDD→150MB/s  SSD/NVMe→500MB/s  unknown→150MB/s (Windows stubs)
          drive_known flag tracks real-vs-guess
      ── Build MachineProfile; call _derive(prof,device,attn,drive_known,"init")

  L166 _derive(prof,resolved_device,attn="eager",drive_known=False,_tag="init")
      is_cpu = gpu.name.startswith("CPU")
      florence_ms adjustment: if attn=="sdpa" and !is_cpu → *=0.80

      PHASE ORDER (5-way):
        is_cpu                      → captioning→scoring→edge_maps  "CPU→Florence bottleneck"
        source_is_slow              → captioning→scoring→edge_maps  "slow source→Florence first"
        fp16<30 OR vram<6 + !slow   → scoring→captioning→edge_maps  "weak GPU+fast→scoring first"
        else (strong+fast)          → captioning→scoring→edge_maps  "strong GPU+fast→Florence first"

      BATCH SIZES: florence=gpu.optimal_batch(1 on CPU) score=min(64,opt*2) edge=min(32,opt)

      START THRESHOLD:
        t_io_per_img = 3.5MB/read_mbps
        t_gpu_per_batch = florence_ms/1000 * florence_batch
        threshold = max(florence_batch,int(florence_batch*(t_gpu_batch/t_io_total)*safety))
        gpu_start_threshold = min(threshold,max_queue_depth)

      LOG: [calibrate:init] Device/Florence ms/Source/Order/reason/Batch/Threshold+I/O timing

  L305 update_io_live(read_mbps,write_mbps)
      captures initial_read BEFORE overwrite (L314), increments _live_read_count
      at 16 samples (~8s): if read_mbps<initial_read*0.5 → marks source_slow,
        logs ⚠ [calibrate:live], re-derives with _tag="live", _re_derived=True

### LiveIOMonitor  L350

  L352 __init__(drive_monitor,scheduler,log,interval_ms=500)  L365 stop()  L368 run()
      polls dm.read_ema_mbps/write_ema_mbps→scheduler.update_io_live()

### ConcurrentAIEngine  L389  (queue consumer, one per pipeline run)

  L392 __init__(config: AIConfig,log,progress,cancel)
      self.db/scorer/captioner/edger=None
      self._streamed_ids: set           (dedupe for streaming mop-up)
      self._session_id: int=0           (resolved after DB connect, v4.1.7)

  L416 run_concurrent(q:Queue[QueuedPreview], producer_done:Event,
                      phase_order:[str], gpu_start_threshold:int, device:str)→Dict

      Phase 0 — WAIT FOR DB
        polls db_path.exists() up to 30s; opens AIDB
        resolves _session_id from "SELECT DISTINCT f.session_id...LIMIT 1"

      Phase 1 — WARMUP
        spin-waits q.qsize()≥threshold OR producer_done
        exit_reason logged: "threshold-met"/"producer finished before threshold"

      Phase 2 — BUILD ROSTER
        streaming_phase = first non-skipped phase in phase_order
        v4.1.7: captioning ALLOWED to stream (ban removed L581-593)
        calls _stream_first_phase() OR _drain_remaining_to_roster()

      Phase 3 — ROSTER-MODE PHASES
        for each remaining phase: _safe_run_phase()→_run_phase_over_roster()
        _run_phase_over_roster v4.1.7:
          done_ids = db.get_done_ids_for_phase(_session_id,phase)
          todo = [it for it in roster if it.preview_id not in done_ids]
          skipped count logged; returns len(roster) if !todo

      Returns: {status, totals:{}, phase_status:{}, phase_errors:{}}

  L554 _enrol(item)→bool              resolve preview_id→roster, dedupe on seen_preview_ids
  L661 _drain_remaining_to_roster()    drain q until sentinel or producer-done+empty
  L681 _stream_first_phase()           v4.1.7: done_ids DB check BEFORE model load (L688)
      v4.1.7: done_ids skip in stream loop (L753-757)
      streams items from q; flushes on batch_full or 2s deadline
  L800 _safe_run_phase(roster,phase,device)→(count,err)
  L810 _safe_load_phase_model(phase,device)→(ok,err)
      passes attn_implementation to FlorenceCaptioner (L821/L838)
  L837 _batch_size_for(phase)→int    L846 _batch_handler_for(phase)→fn
  L856 _run_phase_over_items(items,phase,device,already_loaded)→int
  L882 _run_phase_over_roster(roster,phase,device)→int
      v4.1.7: done_ids filter→todo list→load model→iterate batch_size chunks
  L960 _resolve_preview(file_id)→(pid,path)

--- batch handlers (one call per batch, write payloads to AIDB) ---
  L975 _score_batch([QueuedPreview])→bool     Image.open→scorer.score→batch_write_scores
  L998 _caption_batch([QueuedPreview])→bool   Image.open→captioner.caption→batch_write_captions
  L1021 _edge_batch([QueuedPreview])→bool     Image.open→edger.detect→batch_write_edge_maps

  L1045 _unload_all()    L1053 _close_db()   db.close();db=None

### ConcurrentPipeline  L1066  (holds queue+threads)

  L1069 __init__(scheduler,log,progress,cancel,on_queue_depth)
      self.queue = Queue(maxsize=scheduler.config.max_queue_depth)
      self._producer_done = threading.Event()
  L1088 queue_depth()→int
  L1094 run(source_folder,...)→Dict
  L1127 producer() thread: BatchlineLocalEngine→engine.run(); finally: _producer_done.set()+sentinel
  L1157 gpu_worker() thread: ConcurrentAIEngine→run_concurrent(q,_producer_done,phase_order,threshold,device)
  L1179 depth_ticker() thread: self.queue_depth()→on_queue_depth every 250ms
  L1191-1218 start threads: t_prod,t_gpu,t_depth(+io_mon); t_prod.join(); t_gpu.join()

### run_batchline()  L1230

  L1230 run_batchline(source_folder,session_id,session_name,device,db_path,preview_root,
                      log,progress,cancel,skip,monitor,hdd_dest,hdd_monitor,sd_mode,
                      on_queue_depth,on_scheduler,attn_implementation)→Dict

  L1242 sched=BatchlineScheduler(log); sched.calibrate(source_folder,device,attn_implementation)
  L1247 on_scheduler callback→GUI reads phase_order for dot reorder
  L1252 ConcurrentPipeline(sched,log,progress,cancel,on_queue_depth)
  L1261 pipeline.run(...)→{status,ingest,ai}

### CLI  L1288-1506
  _gui() L1288  _cli() L1298  _jsonable() L1399  main() L1417


## INGEST ENGINE  ·  local_processor.py  (2614L)

### ExifToolManager  L1344  (v4.1.7: stay_open mode — persistent process)

  L1353 __init__(exe="exiftool")   self._proc:Optional[Popen]  self._proc_lock=Lock()
  L1367 _ensure_stay_open()
      spawns ONE persistent exiftool: -stay_open True -@ -  (CREATE_NO_WINDOW on Win)
      drains initial {ready} sentinel via _read_until_ready()
  L1389 _read_until_ready()→bytes   reads stdout line-by-line until b"{ready}"
  L1407 _send_command(args,timeout=60)→bytes
      writes args (one/line)+-execute to stdin; returns binary between {ready}s
      on process death: kills, restarts, retries once
  L1438 _shutdown_stay_open()   sends -stay_open\nFalse\n-execute\n; wait(5) or kill()
  L1455 read_json(files,tags)→[dict]   argfile-based batch metadata (still single-shot)
  L1476 extract_preview(raw_path,out_path,orientation)→bool
      v4.1.7: _send_command(["-b",tag,str(raw_path)])
      tries -JpgFromRaw then -PreviewImage (arw=reverse)
      checks len(data)>=MIN_PREVIEW_BYTES→_fix_orientation→True
  L1505 _fix_orientation(image_path,orientation)  PIL transpose+save JPEG q=92

### ProcessorDB  L724  (sqlite, owns schema V1→V4+AI columns)

  L749 _connect_and_setup()   WAL+foreign_keys+row_factory
  L769 _migrate()   V1→V2→V3→V4; idempotent
  L795 _add_ai_columns()   ALTER TABLE ADD scored/captioned/edge_mapped/score_*/caption/edge_map*
  L809 get_or_create_session(source,name)→int
  L837 get_session   L843 list_sessions   L849 update_session_counts   L876 finalize_session
  L885 set_ai_status   L895 upsert_file→id   L939 get_files   L946 existing_file_paths→set
  L954 insert_burst   L967 link_burst   L976 upsert_preview
  L1010 get_previews_for_session→[PreviewRow]
  L1060 get_unscored   L1064 get_uncaptioned   L1068 get_unmapped
  L1072 batch_write_scores   L1091 batch_write_captions   L1104 batch_write_edge_maps
  L1117 reset_ai_phase(sid,phase)→int   L1152 ai_summary(sid)→dict
  L1172 sessions_with_pending_work()→[dict]
  L1210 get_session_resume_info(sid)→dict
  L1236 fixup_missing_preview_paths(sid)→int    L1258 close()

### _SessionManifest  L1266  (JSON sidecar, fast resume skip)

  L1280 load(preview_root)  L1290 _migrate_sidecars
  L1309 get(source_hash)→dict  L1313 put()  L1324 flush()

### LocalProcessorEngine  L1633  (BaseEngine, sequential ingest)

  L1642 __init__(db_path,preview_root,checksum_algo,verification_ratio,
                 log,progress,cancel,confirm,monitor,hesitancy_cleaner,
                 hdd_dest,hdd_monitor,sd_mode)
  L1689 pause() L1692 resume() L1696 is_paused
  L1699 _timed_read(fn,path,size)→Any  wraps read with DriveMonitor
  L1710 _move_to_hdd(temp,dest,size)   SD-mode: copy RAW to NVMe/HDD
  L1726 run(source_folder,session_id,session_name)→SessionSummary
      _validate→_scan→hash→_read_metadata→group_bursts→upsert files+bursts→
      for each: _process_one_preview→commit/64→finalize_session
  L2108 _validate()      L2115 _scan(source)→[Path] (os.walk .nef/.arw)
  L2129 _read_metadata(raw_files)→{path→meta}  ExifToolManager.read_json
  L2142 _preview_path(sid,hash,name,subfolder)→Path
  L2150 _build_verify_set(rows,total)→set  (adaptive sampling)
  L2171 _process_one_preview(sid,row,idx,total,source)
      manifest check→skip if verified→extract_preview(stay_open)→checksum→upsert→manifest.put
  L1536 group_bursts(records)→[BurstRecord]


## LOCAL ADAPTER  ·  local_adapter.py  (254L)

### BatchlineLocalEngine(LocalProcessorEngine)  L34

  L38 __init__(preview_queue:Optional[Queue[QueuedPreview]],**kwargs)
      _row_buffer:[QueuedPreview]  _buf_lock=Lock()  _FLUSH_AT=8  _PUT_TIMEOUT=5.0

  L64 _process_one_preview(sid,row,idx,total,source)
      super()._process_one_preview()→enqueue QueuedPreview→flush@8

  L95 _drain_buffer()  push buffer→preview_queue; drop on Full after retry

  L122 run(source_folder,session_id,session_name)→Any
      calls super().run() in try; finally:
        _drain_buffer() (partial buffer flush even on cancel)
        if status=="completed" and !_anything_enqueued(): _backfill_from_db()
        pushes sentinel

  L187 _anything_enqueued()→bool  queue.qsize()>0 or row_buffer non-empty

  L208 _backfill_from_db(session_id)→int
      v4.1.7: RETRIES on queue.Full (was: break)
      max 120 retries × 1s sleep = 2min timeout; logs "(enqueued N/M)" on bailout
      enumerates db.get_previews_for_session(sid)→QueuedPreview→queue.put()


## GUI  ·  batchline_gui.py  (2028L)

### CUDA escape (module-level)

  L166 _SYSTEM_CUDA_PYTHON:Optional[str]=None   L167 _SYSTEM_CUDA_INFO:str=""
  L170 _bl_win_flags()→Dict   CREATE_NO_WINDOW=0x08000000 on NT
  L177 _bl_torch_has_cuda_in_this_process()→bool
  L185 _bl_probe_python_for_cuda(py_exe)→(bool,str)  8s subprocess probe
  L218 _bl_candidate_system_pythons()→[str]
      NT: py launcher, PATH python, C:\Python31x, %LOCALAPPDATA%\Programs\Python\*
      POSIX: python3/python on PATH (skip if same as sys.executable)
  L270 _bl_detect_system_cuda()
      v4.1.7: sets globals ONLY, no .bat write (deferred)
      iterates candidates; first CUDA match wins
  L285 _write_cuda_launcher()→Optional[Path]
      v4.1.7: robust Batchline-CUDA.bat with existence check+CPU fallback
      called lazily from _report_system_cuda_escape()
  L330 try:_bl_detect_system_cuda() (import-time; swallows all exceptions)

### BatchlineGUI  L513

  L515 __init__(root)
      _attn_var="eager" (v4.1.7)  _device_var="auto"  _batch_mode=True
  L985 _attn_cb Combobox:eager|sdpa width=5 readonly
      disabled during run(L1973) re-enabled on finish(L1981)
  L1494-1522 _run_concurrent(): run_batchline(...attn_implementation=self._attn_var.get())
  L1267-1310 _report_system_cuda_escape()
      v4.1.7: calls _write_cuda_launcher(); logs "Launcher written: ..."
  L1175 _report_degraded_mode()  checks model.pt+HF cache for FLORENCE/CLIP/HED
  L1319 _offer_resume(sessions)  SessionPickerDialog→resume
  L1370 _update_drive_label(path)  SD-mode detection+dot swap
  L1568 _reorder_phase_dots(ai_order)  repositions canvas dots to scheduler order
  L1838 _update_progress()  dot+progress bar+title
  L1858 _drain_log()  100ms poll log_queue→_log_append with tag coloring


## DEPENDENCY GRAPH

  flop_eval.py      ←─ local_adapter.py (GPUProfile)
  local_adapter.py  ←─ orchestrator.py  (QueuedPreview,MachineProfile,ScheduleConfig)

  flop_eval.py      ←─ orchestrator.py  (probe_gpu,cpu_fallback_profile)
  hdd_diagnostics.py←─ orchestrator.py  (DriveMonitor)
  hdd_diagnostics.py←─ batchline_gui.py (DriveMonitor)
  local_processor.py←─ ai_process.py    (ALL constants,ProcessorDB,PreviewRow,payloads,model IDs)
  local_processor.py←─ orchestrator.py  (DEFAULT_DB_PATH,DEFAULT_PREVIEW_ROOT)
  local_processor.py←─ local_adapter.py (LocalProcessorEngine)
  local_processor.py←─ batchline_gui.py (ProcessorDB,SessionSummary)
  ai_process.py     ←─ orchestrator.py  (AIConfig,AIDB,AestheticScorer,FlorenceCaptioner,EdgeMapper)
  ai_process.py     ←─ batchline_gui.py (AIConfig,_pick_device,_hf_cached,DEFAULT_*_BATCH)
  local_adapter.py  ←─ orchestrator.py  (BatchlineLocalEngine)
  hesitancy_parser.py←─ ai_process.py   (lazy import in _phase_captioning)
  orchestrator.py   ←─ batchline_gui.py (run_batchline,BatchlineScheduler)

  No cycles. local_processor.py is root. flop_eval+hdd_diagnostics are leaves.


## THREADING MODEL

  Main(Tk)──t_prod(daemon)   BatchlineLocalEngine.run()  scan→hash→exiftool(stay_open)→DB→enqueue
         ├──t_gpu(daemon)    ConcurrentAIEngine.run_concurrent()  warmup→stream→roster
         ├──t_depth(daemon)  depth_ticker→on_queue_depth→GUI
         └──t_io_mon(daemon) LiveIOMonitor polls DriveMonitor→scheduler.update_io_live()

  IPC: queue.Queue(bounded)+threading.Event(producer_done,cancel)
  DB: sqlite3 check_same_thread=False, ProcessorDB+AIDB own connections
  ExifTool: one subprocess+Lock on stdin


## CONFIG FLOW (attn_implementation)

  GUI _attn_var→run_batchline(attn_implementation=...)
    →BatchlineScheduler.calibrate(attn_implementation=...)
      →sets config.attn_implementation→_derive(attn=...)×0.80 if sdpa+!cpu
    →AIConfig(attn_implementation=getattr(cfg,"attn_implementation","eager"))
      →FlorenceCaptioner(device,attn_implementation=config.attn_implementation)
        →self._attn stored→load()→from_pretrained(attn=self._attn)×2


## KEY CHANGES v4.1.6→v4.1.7

  ai_process.py:
    L234 _hf_online: cache-first (all 3 cached→no socket)
    L880 FlorenceCaptioner: +attn_implementation param
    L937 from_pretrained(attn_implementation=self._attn) was hardcoded "eager"
    L982 model.to(device) ONCE in load() — removed per-call ping-pong
    L1027 input_ids None guard + safety-net RuntimeError
    L1055 _generate: is_cpu skips beam search (3× speedup)
    L1495 AIDB.get_done_ids_for_phase — concurrent resume filter

  orchestrator.py:
    L70 BatchlineScheduler: 2-phase cali with live re-derivation
    L95 calibrate: +attn_implementation, drive_known
    L166 _derive: 5-way phase order, SDPA factor, readable [calibrate:tag] logs
    L305 update_io_live: re-derives after 8s if I/O << guess
    L416 run_concurrent: resolves _session_id
    L581 removed captioning-stream ban
    L688 _stream_first_phase: DB check BEFORE model load
    L885 _run_phase_over_roster: done_ids filter + todo list

  local_processor.py:
    L1344 ExifToolManager: stay_open mode
    L1367 _ensure_stay_open/-send_command/-shutdown
    L1476 extract_preview: uses _send_command

  local_adapter.py:
    L235 _backfill_from_db: retry loop (was: break on Full)
    L32 QueuedPreview: merged from pipeline_types.py
    L51 MachineProfile: merged from pipeline_types.py
    L63 ScheduleConfig: merged from pipeline_types.py

  batchline_gui.py:
    L285 _write_cuda_launcher: robust .bat (deferred from import)
    L524 _attn_var + L985 _attn_cb: eager/sdpa dropdown
    L1522 run_batchline: +attn_implementation param

  orchestrator.py:
    * Improved scheduler for concurrency and live I/O re-calibration
    
  local_processor.py:
    * Image orientation fix (handling EXIF rotation correctly)
