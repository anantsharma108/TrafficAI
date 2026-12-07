from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

from .detection_modules import EmergencyPriorityDetector, RestrictedParkingDetector, RuleIncident, TrackObservation, WrongWayDetector
from .traffic_intelligence import CongestionAnalyzer, TrajectoryManager, forecast_density

VEHICLE_CLASS_IDS = {2, 3, 5, 7}  # COCO: car, motorcycle, bus, truck
EMERGENCY_LABELS = {"ambulance", "fire truck", "firetruck", "police", "police car", "police_vehicle"}


@dataclass
class AnalysisConfig:
    zones: list[list[list[float]]]
    stationary_threshold_seconds: int
    model_path: str | None
    output_dir: Path
    expected_flow: tuple[float, float] = (0.0, -1.0)
    minimum_displacement_px: float = 48.0
    persistence_frames: int = 3
    opposite_cosine_threshold: float = -0.5
    stationary_tolerance_px: float = 12.0
    density_reference: int = 12
    waiting_reference_seconds: int = 30
    priority_weights: tuple[float, float, float] = (0.25, 0.55, 0.20)
    priority_threshold: float = 0.65
    frame_stride: int = 8
    inference_size: int = 320
    congestion_thresholds: tuple[int, int, int] = (6, 12, 20)
    forecast_horizon_samples: int = 3


def clock(seconds: float) -> str:
    return str(timedelta(seconds=round(seconds))).zfill(8)


def unavailable_result(reason: str) -> dict[str, Any]:
    return {"mode": "demo", "reason": reason, "metrics": {"total_vehicles": 0, "wrong_way": 0, "illegal_parking": 0, "emergency_vehicles": 0, "stuck_emergencies": 0, "critical_alerts": 0}, "emergency_priority": {"score": 0, "decision": "ANALYSIS UNAVAILABLE", "density": 0, "waiting_seconds": 0}, "congestion": {"series": [], "latest": {"vehicle_count": 0, "average_speed_px_per_second": None, "congestion_level": "Low"}, "measurement_note": "No analysis data is available."}, "forecast": {"available": False, "reason": "No density observations are available.", "predicted_density_values": [], "predicted_congestion_level": None}, "trajectories": [], "incidents": [], "notes": ["Demo Mode: no detection data is shown or fabricated.", "Install the AI dependencies and provide a readable video to run analysis."]}


def annotate_evidence(frame: Any, bbox: tuple[int, int, int, int], observation: TrackObservation, finding: RuleIncident) -> Any:
    """Add a clear forensic label to a real annotated video frame."""
    import cv2

    x1, y1, x2, y2 = bbox
    critical = finding.severity == "critical"
    color = (30, 60, 255) if critical else (0, 145, 255)  # BGR: red / orange
    height, width = frame.shape[:2]
    panel_height = min(118, max(84, height // 6))
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, panel_height), (8, 20, 36), -1)
    cv2.addWeighted(overlay, 0.90, frame, 0.10, 0, frame)

    # Make the responsible track unambiguous, even when other vehicle boxes exist in frame.
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 5)
    label_y = max(panel_height + 28, y1 - 12)
    cv2.rectangle(frame, (x1, max(panel_height, label_y - 27)), (min(width - 1, x1 + 210), label_y + 5), color, -1)
    cv2.putText(frame, f"OFFENDING VEHICLE #{observation.track_id}", (x1 + 7, label_y - 7), cv2.FONT_HERSHEY_SIMPLEX, .58, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.putText(frame, "VIOLATION DETECTED", (22, 32), cv2.FONT_HERSHEY_SIMPLEX, .72, color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"Rule: {finding.rule}", (22, 62), cv2.FONT_HERSHEY_SIMPLEX, .66, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Vehicle ID: #{observation.track_id} ({observation.label})   Time: {clock(finding.timestamp_seconds)}", (22, 91), cv2.FONT_HERSHEY_SIMPLEX, .54, (210, 225, 240), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Severity: {finding.severity.upper()}", (22, min(panel_height - 8, 114)), cv2.FONT_HERSHEY_SIMPLEX, .48, color, 1, cv2.LINE_AA)
    return frame


def analyze_video(source: Path, config: AnalysisConfig) -> dict[str, Any]:
    try:
        import cv2
        from ultralytics import YOLO
    except ImportError:
        return unavailable_result("AI dependencies are not installed. Install requirements.txt to enable real AI analysis.")

    try:
        model = YOLO(config.model_path or "yolov8n.pt")
    except Exception as error:
        return unavailable_result(f"Could not load the requested model ({error}). No incidents were generated.")
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError("OpenCV could not open the uploaded video.")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()

    wrong_way = WrongWayDetector(expected_flow=config.expected_flow, min_displacement_px=config.minimum_displacement_px, persistence_frames=config.persistence_frames, opposite_cosine_threshold=config.opposite_cosine_threshold)
    parking = RestrictedParkingDetector(config.zones, config.stationary_threshold_seconds, size, stationary_tolerance_px=config.stationary_tolerance_px)
    emergency = EmergencyPriorityDetector(density_reference=config.density_reference, waiting_reference_seconds=config.waiting_reference_seconds, weights=config.priority_weights, priority_threshold=config.priority_threshold)
    trajectories = TrajectoryManager(max_gap_seconds=max(2.0, config.frame_stride / fps * 3))
    congestion = CongestionAnalyzer(config.congestion_thresholds)
    vehicle_ids: set[int] = set()
    incidents: list[dict[str, Any]] = []
    config.output_dir.mkdir(parents=True, exist_ok=True)

    # `tracker=bytetrack.yaml` explicitly selects Ultralytics' ByteTrack tracker.
    # Use a bounded model input and sampled frames for practical CPU processing of 4K footage.
    # These are real model detections—not generated values—and timestamps are adjusted to source frames.
    for processed_index, result in enumerate(model.track(source=str(source), stream=True, persist=True, tracker="bytetrack.yaml", imgsz=config.inference_size, vid_stride=config.frame_stride, verbose=False), start=1):
        frame_index = (processed_index - 1) * config.frame_stride + 1
        timestamp_seconds = frame_index / fps
        emergency.advance_time(timestamp_seconds)
        frame = result.orig_img.copy()
        boxes = result.boxes
        vehicle_count = 0
        if boxes is None or boxes.id is None:
            emergency.record_density(0)
            trajectories.advance(timestamp_seconds, set())
            congestion.record(timestamp_seconds, 0, [])
            continue
        labels = result.names
        detections: list[tuple[TrackObservation, tuple[int, int, int, int]]] = []
        observed_ids: set[int] = set()
        for xyxy, class_id, track_id in zip(boxes.xyxy.cpu().numpy(), boxes.cls.cpu().numpy().astype(int), boxes.id.cpu().numpy().astype(int)):
            label = str(labels[int(class_id)]).strip().lower()
            is_emergency = label in EMERGENCY_LABELS
            if int(class_id) not in VEHICLE_CLASS_IDS and not is_emergency:
                continue
            vehicle_count += 1
            vehicle_ids.add(int(track_id))
            observed_ids.add(int(track_id))
            x1, y1, x2, y2 = map(int, xyxy)
            observation = TrackObservation(int(track_id), label, ((x1 + x2) / 2, (y1 + y2) / 2), frame_index, timestamp_seconds, is_emergency)
            detections.append((observation, (x1, y1, x2, y2)))
        emergency.record_density(vehicle_count)

        speeds: list[float] = []
        for observation, (x1, y1, x2, y2) in detections:
            trajectory = trajectories.update(observation.track_id, observation.label, observation.center, timestamp_seconds)
            velocity = trajectory.filter.velocity
            speeds.append((velocity[0] ** 2 + velocity[1] ** 2) ** .5)
            # Each independent module receives every verified ByteTrack observation.
            findings = [item for item in (wrong_way.update(observation), parking.update(observation), emergency.update(observation)) if item]
            color = (255, 190, 50)
            if findings:
                color = (30, 60, 255) if any(item.severity == "critical" for item in findings) else (0, 145, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{observation.label} #{observation.track_id}", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2)
            for finding in findings:
                image_name = f"{len(incidents) + 1:03d}_{finding.rule.lower().replace(' ', '_')}.jpg"
                # Evidence remains a real annotated source frame; only its saved size is reduced.
                evidence_frame = annotate_evidence(frame.copy(), (x1, y1, x2, y2), observation, finding)
                scale = min(1.0, 1280 / max(evidence_frame.shape[1], 1))
                evidence_frame = cv2.resize(evidence_frame, None, fx=scale, fy=scale) if scale < 1 else evidence_frame
                evidence_path = config.output_dir / image_name
                if not cv2.imwrite(str(evidence_path), evidence_frame):
                    raise RuntimeError(f"Could not write evidence image {image_name}.")
                incidents.append(incident_payload(finding, image_name))
        trajectories.advance(timestamp_seconds, observed_ids)
        congestion.record(timestamp_seconds, vehicle_count, speeds)

    metrics = {"total_vehicles": len(vehicle_ids), "wrong_way": sum(item["type"] == "Wrong-way driving" for item in incidents), "illegal_parking": sum(item["type"] == "Illegal parking" for item in incidents), "emergency_vehicles": len(emergency.emergency_ids), "stuck_emergencies": len(emergency.stuck_ids), "critical_alerts": sum(item["severity"] == "critical" for item in incidents)}
    congestion_payload = congestion.summary()
    forecast = forecast_density(congestion_payload["series"], horizon_samples=config.forecast_horizon_samples)
    if forecast["available"]:
        forecast["predicted_congestion_level"] = congestion.category(forecast["predicted_density_values"][-1])
    return {"mode": "live_ai", "model": Path(config.model_path or "yolov8n.pt").name, "video": {"fps": round(fps, 2), "frames": total_frames, "duration_seconds": round(total_frames / fps, 2), "resolution": f"{size[0]}×{size[1]}"}, "metrics": metrics, "emergency_priority": emergency.priority(), "congestion": congestion_payload, "forecast": forecast, "trajectories": trajectories.payload(), "incidents": incidents, "notes": ["Results come from YOLOv8n detections tracked by ByteTrack; ByteTrack supplies its own Kalman-based association.", "Trajectory-only predictions bridge short missed observations and are never treated as detections or supplied to incident rules.", "Vehicle count is a camera-view occupancy proxy, not physical density; speed is pixels/second without camera distance calibration.", "Forecast is an explainable least-squares trend baseline, not a production accuracy claim.", "Wrong-way detection uses a calibrated reference vector, minimum displacement and multi-observation confirmation.", "Emergency detection is enabled only for custom model class names: ambulance, fire truck, or police.", "Traffic signal priority is simulated; no physical signal is controlled."]}


def incident_payload(finding: RuleIncident, evidence: str) -> dict[str, Any]:
    return {"type": finding.rule, "vehicle_id": finding.track_id, "timestamp": clock(finding.timestamp_seconds), "details": finding.details, "evidence": evidence, "severity": finding.severity}
# End of module.
