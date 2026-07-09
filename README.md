> [!WARNING]
> **Intermediate Release (Not Fully Updated)**: This is an intermediate developmental release. Some documentation or metadata might not be fully updated to reflect the latest codebase enhancements (such as the improved scheduler and image orientation fixes).

A resumable, multi-stage RAW photo ingestion pipeline with AI-powered aesthetic scoring, captioning, and edge detection.

```
┌─────────────────────────────────────────────────────────────┐
│   Tkinter GUI Front-End                                     │
│   ─────────────────────────────────────────────────────────  │
│   processor_gui.py (Linux/SDhopper) | batchline_gui.py (Win) │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│   Core Pipeline Engine                                      │
│   ─────────────────────────────────────────────────────────  │
│   • local_processor.py (Sequential) or orchestrator.py (Con)│
│   • local_adapter.py (Queue bridge for Batchline)           │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│   AI Inference & Telemetry                                  │
│   ─────────────────────────────────────────────────────────  │
│   • ai_process.py (Florence-2 / CLIP / HED / AIDB)          │
│   • hdd_diagnostics.py (SMART / Kernel stat EMA)            │
└─────────────────────────────────────────────────────────────┘
```
---

| Branch | OS Platform | Engine Style | Key Capabilities | Status |
|--------|-------------|--------------|-------------------|--------|
| `linux` | Linux (Xubuntu) | **SDhopper v3** (Sequential) | Auto-copies RAWs from SD to HDD while sequentially processing previews. Drive telemetry via `/sys/block`. | ✅ Stable |
| `windows`| Windows 10/11 | **Batchline v4** (Concurrent) | Multi-threaded CPU/GPU queue concurrency. Stay-open ExifTool daemon, Windows installer & CUDA-escape. | ✅ Stable |

---

### Pipeline Architectures

#### 🐧 Linux Branch (`SDhopper v3` — Sequential Ingest)
Built for direct card-ingest on Linux workstations.
* **Background Copyback**: Plug in an SD card; the engine automatically copies raw files to your destination HDD in the background while processing extracted previews sequentially in a single worker thread.
* **HDD Telemetry**: Reads kernel I/O statistics (`/sys/block/*/stat`) and computes Exponential Moving Averages (EMA) to identify drive degradation or write contention.
* **Auto-Eject**: Safely unmounts and ejects the SD card as soon as the local ingest phase is complete, allowing you to remove the card while the GPU continues running the AI inference phases.

#### 🪟 Windows Branch (`Batchline v4` — Concurrent Ingest)
Optimized for high-throughput Windows workstations.
* **Concurrent Pipeline**: Divides work between a CPU producer thread (file scan, hash, ExifTool ingest) and a GPU consumer thread (CLIP, Florence-2, HED) running in parallel. This keeps both CPU and GPU fully saturated for maximum speed.
* **Stay-Open ExifTool**: Spawns a persistent background ExifTool process to avoid the massive performance overhead of spawning separate processes for each file batch.
* **CUDA Escape**: Automatically scans the system for installed Python runtimes with CUDA capabilities and dynamically configures a launcher (`Batchline-CUDA.bat`) to bypass target restrictions.

---

### Minimum Requirements
* **Python**: 3.9+ (Python 3.12 recommended)
* **RAM**: 8 GB minimum (16 GB recommended)
* **Disk**: 5 GB for PyTorch + HuggingFace cache
* **GPU**: CUDA-compatible GPU (Highly recommended for 25x speedup in AI phases)

### Dependencies
```bash
# Core Dependencies
torch torchvision
transformers accelerate safetensors
Pillow opencv-python controlnet-aux

# External Drivers
exiftool  # System package (Linux) or bundled binary (Windows)
```

---

### Installation & Setup

#### Linux (`linux` branch — manual)
```bash
# 1. Install system utilities
sudo apt update && sudo apt install python3-venv python3-pip exiftool smartmontools

# 2. Checkout the branch
git checkout linux

# 3. Setup Virtual Environment
python3 -m venv venv
source venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

# 4. Run the application
python processor_gui.py
```

#### Windows (`windows` branch — automated)
1. Checkout the branch:
   ```bash
   git checkout windows
   ```
2. Double-click `installer.bat`. The bootstrapper will:
   * Download and install the correct ExifTool binary.
   * Auto-detect your system Python and build a virtual environment.
   * Proactively locate system CUDA libraries and generate a dedicated `Batchline-CUDA.bat` launcher.
3. Run the GUI:
   Double-click `Batchline-CUDA.bat` (or run `python batchline_gui.py`).

---

### File Structure Comparison

```
latent_vision_studio/
├── ai_process.py             # Shared AI inference (CLIP, Florence, HED, AIDB)
├── hdd_diagnostics.py        # Shared drive telemetry (Linux sysfs, Windows stubs)
├── local_processor.py        # Core database schema, burst grouping, and ingest
│
├── [linux branch specific]
│   └── processor_gui.py      # Sequential Tkinter GUI
│
├── [windows branch specific]
│   ├── orchestrator.py       # Concurrent scheduler and GPU calibrator
│   ├── local_adapter.py      # Queue adapter bridging sequential -> concurrent
│   ├── batchline_gui.py      # Concurrent Tkinter GUI with eager/sdpa controls
│   ├── installer.py / .bat   # Windows automated bootstrapper & CUDA runner
│   └── pipeline_types.py     # Shared concurrency dataclasses
│
├── model.pt                  # User-supplied CLIP aesthetic weights
└── ingest.db                 # SQLite DB V4 (WAL enabled)
```

---

### AI Processing Pipeline Phases

```
[Phase 1: Scan] ──► [Phase 2: Ingest] ──► [Phase 3: AI Inference]
```

Depending on the active branch, the execution order and threading model differ:

1. **SDhopper v3 (Linux)**: 
   Runs sequentially. If `SD mode` is active, it runs **Captioning first** (Florence-2) to finish card-bound I/O rapidly, ejects the card, and then runs **Scoring** (CLIP) and **Edge Mapping** (HED) sequentially.
2. **Batchline v4 (Windows)**:
   Runs concurrently. The ingest thread feeds a queue. As soon as the queue reaches the `gpu_start_threshold`, the GPU thread starts popping images and running AI processing in parallel.

---

### Database Schema V4

Both branches read/write to the same SQLite V4 schema:
* **`sessions`**: Manages session metadata, file counts, and processing states.
* **`files`**: Stores EXIF tags (ExposureTime, Iso, Aperture, FocusDistance).
* **`previews`**: Holds aesthetic scores, Florence captions, and HED edge maps.

---

### Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| ExifTool not found | Binary missing from PATH | Run `installer.bat` (Win) or `sudo apt install exiftool` (Linux). |
| CUDA out of memory | Batch size too large | Reduce `score_batch_size` or select `sdpa` instead of `eager` in the Batchline UI. |
| Database is locked | Concurrent connections | Close any open SQLite viewers. Ensure only one instance of LVS is running. |

---

### License
**AGPLv3** — GNU Affero General Public License v3
Copyright (C) 2026 ArcticWinter
```
This program is free software: you can redistribute it and/or modify
it under the terms of the GNU Affero General Public License as published
by the Free Software Foundation, either version 3 of the License.
```

---

### Recent Changelog
* **Improved Scheduler**: Dynamic queue handling with live calibration and performance re-derivation.
* **Image Orientation Fix**: Corrected EXIF orientation handling for extracted previews.
