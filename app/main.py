from __future__ import annotations

import json
import logging
import shutil
import uuid
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .analyzer import AnalysisConfig, analyze_video

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
RESULT_DIR = DATA_DIR / "results"
for directory in (UPLOAD_DIR, RESULT_DIR):
    directory.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="TrafficAI", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
JOBS: dict[str, dict[str, Any]] = {}
logger = logging.getLogger("traffical")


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
) -> dict[str, Any]:
    if not video.filename or not (video.content_type or "").startswith("video/"):
        raise HTTPException(400, "Upload a valid video file.")
    if stationary_threshold < 1 or stationary_threshold > 3600:
        raise HTTPException(400, "Stationary threshold must be between 1 and 3600 seconds.")
    if not (1 <= persistence_frames <= 120 and 1 <= density_reference <= 500 and 1 <= waiting_reference <= 3600 and -1 <= direction_cosine < 0 and 0 < priority_threshold <= 1):
        raise HTTPException(400, "One or more detection settings are outside their supported range.")
    try:
        zones = json.loads(restricted_zones)
        if not isinstance(zones, list):
            raise ValueError
    except ValueError:
        raise HTTPException(400, "Restricted zones must be a JSON array of polygons.")
    try:
        weights = tuple(float(value) for value in json.loads(priority_weights))
        if len(weights) != 3 or any(value < 0 for value in weights) or sum(weights) == 0:
            raise ValueError
    except (ValueError, TypeError, json.JSONDecodeError):
        raise HTTPException(400, "Priority weights must contain three non-negative numbers.")

    try:
        job_id = uuid.uuid4().hex[:12]
        suffix = Path(video.filename).suffix.lower() or ".mp4"
        source = UPLOAD_DIR / f"{job_id}{suffix}"
        with source.open("wb") as destination:
            shutil.copyfileobj(video.file, destination, length=1024 * 1024)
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
        )
        JOBS[job_id] = {"status": "queued"}
        background_tasks.add_task(run_analysis, job_id, source, config)
        return {"job_id": job_id, "status": "queued"}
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


@app.get("/evidence/{job_id}/{filename}")
def evidence(job_id: str, filename: str) -> FileResponse:
    path = RESULT_DIR / job_id / filename
    if not path.is_file() or path.parent != RESULT_DIR / job_id:
        raise HTTPException(404, "Evidence image not found.")
    return FileResponse(path)
