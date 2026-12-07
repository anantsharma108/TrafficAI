from __future__ import annotations

import json
import logging
import os
import re
import uuid
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from .analyzer import AnalysisConfig, analyze_video
from .evaluation import AnnotationValidationError, evaluate_detection_tracking, regression_metrics, validate_annotation_frames
from .reporting import build_report, congestion_csv, incidents_csv

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
RESULT_DIR = DATA_DIR / "results"
for directory in (UPLOAD_DIR, RESULT_DIR):
    directory.mkdir(parents=True, exist_ok=True)

DEFAULT_ALLOWED_ORIGINS = "http://127.0.0.1:8000,http://localhost:8000,http://127.0.0.1:8001,http://localhost:8001"
ALLOWED_ORIGINS = [origin.strip() for origin in os.getenv("TRAFFICAI_ALLOWED_ORIGINS", DEFAULT_ALLOWED_ORIGINS).split(",") if origin.strip()]

app = FastAPI(title="TrafficAI", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["GET", "POST"], allow_headers=["Content-Type"], allow_credentials=False)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
JOBS: dict[str, dict[str, Any]] = {}
logger = logging.getLogger("traffical")
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MAX_UPLOAD_BYTES = 500 * 1024 * 1024
JOB_ID_PATTERN = re.compile(r"^[a-f0-9]{12}$")


def validate_zones(value: Any) -> list[list[list[float]]]:
    """Validate normalized polygon coordinates before detector construction."""
    if not isinstance(value, list):
        raise ValueError("Restricted zones must be a JSON array of polygons.")
    if len(value) > 32:
        raise ValueError("At most 32 restricted zones are supported.")
    validated: list[list[list[float]]] = []
    for zone in value:
        if not isinstance(zone, list) or not 3 <= len(zone) <= 100:
            raise ValueError("Each restricted zone must contain 3 to 100 points.")
        polygon: list[list[float]] = []
        for point in zone:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise ValueError("Each polygon point must contain exactly two coordinates.")
            x, y = point
            if isinstance(x, bool) or isinstance(y, bool):
                raise ValueError("Polygon coordinates must be numeric.")
            try:
                x, y = float(x), float(y)
            except (TypeError, ValueError) as exc:
                raise ValueError("Polygon coordinates must be numeric.") from exc
            if not (0 <= x <= 1 and 0 <= y <= 1):
                raise ValueError("Polygon coordinates must be normalized between 0 and 1.")
            polygon.append([x, y])
        if len({tuple(point) for point in polygon}) < 3:
            raise ValueError("A restricted zone needs three distinct points.")
        validated.append(polygon)
    return validated


def _is_readable_video(path: Path) -> bool:
    """Decode one frame; reject uploads when no decoder is available."""
    try:
        import cv2
    except ImportError:
        return False
    capture = cv2.VideoCapture(str(path))
    readable = capture.isOpened() and capture.read()[0]
    capture.release()
    return readable


@app.get("/")
def dashboard() -> FileResponse:
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ready"}


@app.post("/api/analyze")
async def upload_and_analyze(
    background_tasks: BackgroundTasks,
    video: UploadFile = File(...),
    restricted_zones: str = Form("[]"),
    stationary_threshold: int = Form(30),
    model_path: str = Form(""),
    lane_direction: str = Form("up"),
    min_displacement: float = Form(48.0),
    persistence_frames: int = Form(3),
    direction_cosine: float = Form(-0.5),
    density_reference: int = Form(12),
    waiting_reference: int = Form(30),
    priority_weights: str = Form("[0.25,0.55,0.20]"),
    priority_threshold: float = Form(0.65),
    congestion_thresholds: str = Form("[6,12,20]"),
    forecast_horizon: int = Form(3),
) -> dict[str, Any]:
    # Direct unit-test callers omit new form values and receive FastAPI's Form
    # marker object rather than its resolved default.
    if not isinstance(congestion_thresholds, str):
        congestion_thresholds = "[6,12,20]"
    if not isinstance(forecast_horizon, int):
        forecast_horizon = 3
    suffix = Path(video.filename or "").suffix.lower()
    if not video.filename or suffix not in ALLOWED_VIDEO_EXTENSIONS or not (video.content_type or "").startswith("video/"):
        raise HTTPException(400, "Upload a video file in MP4, AVI, MOV, MKV, or WebM format.")
    if stationary_threshold < 1 or stationary_threshold > 3600:
        raise HTTPException(400, "Stationary threshold must be between 1 and 3600 seconds.")
    if not (1 <= min_displacement <= 5000 and 1 <= persistence_frames <= 120 and 1 <= density_reference <= 500 and 1 <= waiting_reference <= 3600 and -1 <= direction_cosine < 0 and 0 < priority_threshold <= 1 and 1 <= forecast_horizon <= 60):
        raise HTTPException(400, "One or more detection settings are outside their supported range.")
    try:
        zones = validate_zones(json.loads(restricted_zones))
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "Restricted zones must be valid JSON polygon data.") from exc
    except (ValueError, TypeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    try:
        weights = tuple(float(value) for value in json.loads(priority_weights))
        if len(weights) != 3 or any(value < 0 for value in weights) or sum(weights) == 0:
            raise ValueError
    except (ValueError, TypeError, json.JSONDecodeError):
        raise HTTPException(400, "Priority weights must contain three non-negative numbers.")
    try:
        thresholds = tuple(int(value) for value in json.loads(congestion_thresholds))
        if len(thresholds) != 3 or any(value < 0 for value in thresholds) or tuple(sorted(thresholds)) != thresholds:
            raise ValueError
    except (ValueError, TypeError, json.JSONDecodeError):
        raise HTTPException(400, "Congestion thresholds must contain three ascending non-negative vehicle counts.")

    try:
        job_id = uuid.uuid4().hex[:12]
        source = UPLOAD_DIR / f"{job_id}{suffix}"
        with source.open("wb") as destination:
            total_bytes = 0
            while chunk := await video.read(1024 * 1024):
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    destination.close()
                    source.unlink(missing_ok=True)
                    raise HTTPException(413, "Video exceeds the 500 MB upload limit.")
                destination.write(chunk)
        if not _is_readable_video(source):
            source.unlink(missing_ok=True)
            raise HTTPException(400, "The uploaded video is corrupted, cannot be decoded, or video validation support is unavailable.")
        config = AnalysisConfig(
            zones=zones,
            stationary_threshold_seconds=stationary_threshold,
            model_path=model_path.strip() or None,
            output_dir=RESULT_DIR / job_id,
            expected_flow={"up": (0.0, -1.0), "down": (0.0, 1.0), "left": (-1.0, 0.0), "right": (1.0, 0.0)}.get(lane_direction, (0.0, -1.0)),
            minimum_displacement_px=min_displacement,
            persistence_frames=persistence_frames,
            opposite_cosine_threshold=direction_cosine,
            density_reference=density_reference,
            waiting_reference_seconds=waiting_reference,
            priority_weights=weights,
            priority_threshold=priority_threshold,
            congestion_thresholds=thresholds,
            forecast_horizon_samples=forecast_horizon,
        )
        JOBS[job_id] = {"status": "queued"}
        background_tasks.add_task(run_analysis, job_id, source, config)
        return {"job_id": job_id, "status": "queued"}
    except HTTPException:
        raise
    except OSError as exc:
        logger.exception("Unable to save uploaded video")
        raise HTTPException(500, f"Unable to save the uploaded video: {exc}") from exc
    except Exception as exc:
        logger.exception("Unable to queue uploaded video")
        raise HTTPException(500, f"Unable to queue analysis: {type(exc).__name__}: {exc}") from exc


def run_analysis(job_id: str, source: Path, config: AnalysisConfig) -> None:
    JOBS[job_id] = {"status": "running"}
    try:
        result = analyze_video(source, config)
        result["job_id"] = job_id
        JOBS[job_id] = {"status": "complete", "result": result}
    except Exception as exc:
        # The UI receives a JSON diagnostic; it never attempts to manufacture a report.
        JOBS[job_id] = {"status": "failed", "detail": str(exc)}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str) -> dict[str, Any]:
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "Analysis job not found. Restarted servers discard in-memory jobs.")
    return job


def completed_result(job_id: str) -> dict[str, Any]:
    if not JOB_ID_PATTERN.fullmatch(job_id) or job_id not in JOBS or JOBS[job_id].get("status") != "complete":
        raise HTTPException(404, "Completed analysis job not found.")
    return JOBS[job_id]["result"]


@app.get("/api/jobs/{job_id}/report.json")
def report_json(job_id: str) -> dict[str, Any]:
    return build_report(completed_result(job_id))


@app.get("/api/jobs/{job_id}/incidents.csv")
def report_incidents_csv(job_id: str) -> Response:
    return Response(incidents_csv(completed_result(job_id)), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="traffical-{job_id}-incidents.csv"'})


@app.get("/api/jobs/{job_id}/congestion.csv")
def report_congestion_csv(job_id: str) -> Response:
    return Response(congestion_csv(completed_result(job_id)), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="traffical-{job_id}-congestion.csv"'})


@app.post("/api/evaluate")
def evaluate(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    """Offline only: accepts annotations; does not load YOLO or access files."""
    try:
        ground_truth = validate_annotation_frames(payload.get("ground_truth"), require_identities=bool(payload.get("require_identities", False)))
        predictions = validate_annotation_frames(payload.get("predictions"), require_identities=bool(payload.get("require_identities", False)))
    except AnnotationValidationError as exc:
        raise HTTPException(422, str(exc)) from exc
    result = {"detection_tracking": evaluate_detection_tracking(ground_truth, predictions)}
    if "forecast_actual" in payload or "forecast_predicted" in payload:
        result["forecast"] = regression_metrics(payload.get("forecast_actual"), payload.get("forecast_predicted"))
    return result


@app.get("/evidence/{job_id}/{filename}")
def evidence(job_id: str, filename: str) -> FileResponse:
    if not JOB_ID_PATTERN.fullmatch(job_id) or Path(filename).name != filename or Path(filename).suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        raise HTTPException(404, "Evidence image not found.")
    result_root = RESULT_DIR.resolve()
    job_directory = (RESULT_DIR / job_id).resolve()
    path = (job_directory / filename).resolve()
    if result_root not in job_directory.parents or path.parent != job_directory or not path.is_file():
        raise HTTPException(404, "Evidence image not found.")
    return FileResponse(path)
