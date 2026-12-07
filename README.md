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

## Phase 2 traffic intelligence

- **Tracking and trajectories:** YOLOv8 output is associated by Ultralytics ByteTrack (`tracker="bytetrack.yaml"`), which already uses Kalman prediction and data association. TrafficAI does not add a second association tracker. `TrajectoryManager` records each ByteTrack ID's observed center, filtered velocity (pixels/second), direction and bounded path. Its independent constant-velocity `[x, y, vx, vy]` filter is only a reporting aid for short missed samples; those points are explicitly `detected: false` and never become vehicle detections or incident-rule input.
- **Kalman parameters:** `ConstantVelocityKalman` has configurable process noise (default `4.0`) and measurement noise (default `16.0`). It performs prediction, covariance propagation, measurement correction and covariance update. Tests demonstrate correction and brief missed-observation prediction.
- **Congestion:** each sampled frame records the observed vehicle count, congestion category and mean track speed proxy. Default configurable category boundaries are Moderate at 6, High at 12 and Severe at 20 vehicles; lower values are Low. The dashboard calls this a camera-view occupancy proxy, not physical density, because neither road area nor distance calibration is supplied. Speed is labelled pixels/second for the same reason.
- **Forecast:** a transparent least-squares linear trend forecasts configurable future sampled-frame counts (default 3) after at least three historical observations. It returns unavailable rather than inventing a prediction when history is insufficient. It is a baseline, not a production forecast or an accuracy claim.
- **Evaluation:** `app/evaluation.py` provides held-out density forecast MAE/RMSE helpers and offline IoU-0.5 detection precision/recall, mAP50/mAP50-95, MOTA and ID-switch metrics when complete annotations are supplied. It returns unavailable rather than scores when they are absent or malformed. Required JSON frame format: `{ "frame_index": 1, "objects": [{"track_id": 7, "label": "car", "bbox_xyxy": [10,20,80,100]}] }`; predictions use the same format with optional `confidence`. Evaluation is independent of the dashboard/live pipeline. When evaluating forecasts, generate predictions from past observations only and compare them with held-out future observations.

## Phase 3 finalization: dashboard, reports, and evaluation

The dashboard renders lightweight SVG charts from the completed analysis only: observed vehicle count over video time, average speed proxy in pixels/second, and recorded screen-coordinate trajectories. Empty series render an unavailable state. These visualizations do not imply physical density or calibrated speed.

Completed jobs expose reproducible, downloadable reports without exposing filesystem paths:

- `GET /api/jobs/{job_id}/report.json` — complete report envelope with model/video metadata, incidents, congestion, forecast, trajectories, simulation output, evaluation status, and limitations.
- `GET /api/jobs/{job_id}/incidents.csv` — incident rows including evidence filenames.
- `GET /api/jobs/{job_id}/congestion.csv` — sampled vehicle-count, speed-proxy, and congestion rows.

The JSON report button in the dashboard calls the first endpoint. CSV endpoints can be opened after a completed job or fetched by an integration. PDF export is deliberately not included: JSON/CSV preserve the actual data reliably without introducing a rendering dependency or a misleading fixed-layout artifact.

### Offline evaluation API

`POST /api/evaluate` accepts JSON only, validates every frame/object before scoring, and never loads YOLO weights or reads arbitrary files. Example payload:

```json
{
  "ground_truth": [{"frame_index": 1, "objects": [{"track_id": 7, "label": "car", "bbox_xyxy": [10, 20, 80, 100]}]}],
  "predictions": [{"frame_index": 1, "objects": [{"track_id": 14, "label": "car", "bbox_xyxy": [10, 20, 80, 100], "confidence": 0.93}]}],
  "require_identities": true,
  "forecast_actual": [8, 10],
  "forecast_predicted": [7, 11]
}
```

Bounding boxes use `[x1, y1, x2, y2]` with positive area. Detection matching uses IoU 0.5; mAP50 and mAP50-95 are class-averaged interpolated AP values. MOTA and ID switches are only meaningful when persistent integer `track_id` values exist in both data sets. Forecast MAE/RMSE must receive held-out future actual values, not observations used to fit the forecast.

## Architecture and demonstration workflow

- `app/main.py`: FastAPI validation, upload jobs, report downloads, and offline evaluation endpoint.
- `app/analyzer.py`: YOLOv8/ByteTrack video loop and incident orchestration.
- `app/detection_modules.py`: model-independent wrong-way, parking, and emergency rules.
- `app/traffic_intelligence.py`: trajectories, Kalman reporting filter, congestion series, and forecast baseline.
- `app/evaluation.py`: annotation validation and offline metrics.
- `app/reporting.py`: JSON report and CSV serialization.

For a demonstration, start the server, upload a readable video, configure camera-specific thresholds, run analysis, review the evidence/charts, and export the resulting report. To demonstrate accuracy, separately provide a held-out annotated video data set to `/api/evaluate`; this repository does not include one and therefore makes no measured accuracy claim.

## Current limitations

The default COCO model does not label emergency vehicles; use a custom compatible model for those alerts. Detection quality, ByteTrack ID continuity, lane calibration, congestion boundaries and stationary thresholds remain camera-dependent and should be validated on representative footage. Pixel speed and count-based congestion cannot establish real-world speed or physical density without camera/road calibration. The baseline forecast needs representative historical data and held-out validation. Metrics depend on complete, correctly aligned annotations. Jobs are stored in memory and therefore do not survive a server restart.
