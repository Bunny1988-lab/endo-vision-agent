# EndoVision AI

Semi-autonomous, agentic Computer Vision Engineering platform for spatiotemporal lesion detection and segmentation in endoscopic video streams.

> **Disclaimer:** EndoVision AI is a research and engineering prototype, not an autonomous clinical diagnostic device.

## Architecture

1. **Frontend (`apps/dashboard`)**: React + Vite + Tailwind CSS engineering dashboard with live health diagnostics and LangGraph workflow approval controls.
2. **Backend & Agents (`apps/backend`, `agents/orchestrator`)**: FastAPI REST API + LangGraph `StateGraph` orchestrator with `MemorySaver` state checkpoints and low-risk / high-risk approval gating.
3. **Computer Vision Engine (`vision_engine`, `ml`)**: Scheduled for Phases 2–5 (dataset preprocessing, spatial detection/segmentation, temporal tracking, and ONNX/TensorRT optimization).

## Phase 1 Status

Implemented:
- Python virtual environment (`.venv`) and FastAPI backend (`apps/backend/main.py`)
- Runtime, PyTorch, and NVIDIA GPU diagnostics (`apps/backend/system_info.py`)
- LangGraph semi-autonomous orchestrator (`agents/orchestrator/graph.py`, `state.py`)
- React + Vite + Tailwind CSS dashboard (`apps/dashboard`)
- Unit, integration, and hardware-gated Pytest suite (`tests/`)

Upcoming (Phases 2–6):
- Literature research, dataset ingestion & DVC (Kvasir-SEG, CVC-ClinicDB, SUN-SEG)
- Spatial CNN/YOLO detection & U-Net segmentation
- Temporal ConvLSTM / 3D CNN & cross-frame tracking
- Mixed precision, quantization, ONNX Runtime & TensorRT benchmarking
- PostgreSQL & MLflow integration

## Setup & Commands

### 1. Python Environment

```powershell
python -m venv .venv --system-site-packages
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Run Backend

```powershell
.\.venv\Scripts\python.exe -m uvicorn apps.backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Health check: `http://127.0.0.1:8000/api/health`

### 3. Run Dashboard

```powershell
cd apps/dashboard
npm install
npm run dev
```

Dashboard URL: `http://127.0.0.1:5173` (proxies `/api` requests to `http://127.0.0.1:8000`).

### 4. Run Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
