# TrafficAI

TrafficAI is a FastAPI smart-city traffic monitoring prototype with a browser dashboard and real video-analysis route.

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# Starts the dashboard and upload API
pip install -r requirements-server.txt
pip install pytest
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000`, upload a video, optionally draw restricted zones, and run analysis.

On Windows, run `start_traffical.bat` from File Explorer (not by opening it in an editor). It starts the current application at `http://127.0.0.1:8001`, avoiding conflicts with an old server on port 8000. Keep its command window open; it prints any backend failure details. The launcher intentionally does not use Uvicorn reload mode because an upload changes the project files and would interrupt the request.

For actual YOLO/ByteTrack video analysis (rather than the safe Demo Mode), also install the optional AI stack:

```powershell
pip install -r requirements.txt
```

The analyzer uses a 320px YOLO inference size and processes every eighth source frame. This keeps 4K footage practical on a CPU while preserving real detector/tracker output and source-video timestamps. Evidence is a resized copy of the real annotated video frame.

## Phase 1 safety and calibration

- Uploads accept MP4, AVI, MOV, MKV, and WebM files up to 500 MB. The API validates the extension, media content type, normalized restricted-zone polygons, numeric detector settings, and decodes an initial frame before queuing analysis. Uploads are rejected if OpenCV validation support is unavailable.
- Restricted-zone coordinates are normalized (`0`–`1`) polygon points. Each zone needs 3–100 distinct points; up to 32 zones are supported.
- Evidence is served only from the analysis result directory; path traversal requests are rejected.
- CORS defaults to local dashboard origins only. Set `TRAFFICAI_ALLOWED_ORIGINS` to a comma-separated deployment allowlist; never use `*` for an authenticated deployment.
- Wrong-way alerts compare a tracked trajectory against the camera's configured lane vector using cosine similarity. They require meaningful displacement and consecutive contrary observations, then emit one alert for a continuous track.
- Parking and emergency-delay timers are derived from observation timestamps. A vehicle moving, leaving a zone, or disappearing beyond a short tracking grace period resets its active timer. Emergency priority uses the greatest currently observed waiting duration, not a fixed waiting-time constant.

Run the deterministic rule/API validation tests without YOLO weights or a GPU:

```powershell
pytest -q
python -m compileall app
```

## Detection design

- **Wrong-way:** compares ByteTrack trajectory displacement against the configured northbound traffic direction (adjust the sign in `app/analyzer.py` for each camera).
- **Illegal parking:** tests a tracked centroid against user polygons and marks it stationary after the configured duration.
- **Emergency priority:** uses observed density, recognized emergency vehicle presence, and observed waiting time to create a clearly labelled *simulated* signal-priority score.

YOLOv8n COCO recognizes generic road vehicles but not ambulance, fire truck, or police as dedicated classes. Supply a custom Ultralytics model whose labels use `ambulance`, `fire truck`, `police`, etc. in the Custom emergency model field. If dependencies or weights cannot run, the dashboard enters **Demo Mode** and does not fabricate detections.

Future live CCTV integrations can call the same analysis pipeline with an RTSP stream adapter; no traffic-control command is implemented.

## Current limitations

The default COCO model does not label emergency vehicles; use a custom compatible model for those alerts. Detection quality, lane calibration, and stationary thresholds remain camera-dependent and should be validated on representative footage. Jobs are stored in memory and therefore do not survive a server restart.
