"""Independent, model-agnostic traffic incident rules fed by real model tracks."""
from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass


@dataclass(frozen=True)
class TrackObservation:
    track_id: int
    label: str
    center: tuple[float, float]
    frame_index: int
    timestamp_seconds: float
    is_emergency: bool


@dataclass(frozen=True)
class RuleIncident:
    rule: str
    track_id: int
    timestamp_seconds: float
    details: str
    severity: str


class WrongWayDetector:
    def __init__(self, expected_flow: tuple[float, float] = (0.0, -1.0), min_displacement_px: float = 48.0, persistence_frames: int = 3, opposite_cosine_threshold: float = -0.5) -> None:
        magnitude = math.hypot(*expected_flow)
        self.expected_flow = (expected_flow[0] / magnitude, expected_flow[1] / magnitude)
        self.min_displacement_px = min_displacement_px
        self.persistence_frames = persistence_frames
        self.opposite_cosine_threshold = opposite_cosine_threshold
        self.history: dict[int, deque[TrackObservation]] = defaultdict(lambda: deque(maxlen=40))
        self.candidate_counts: dict[int, int] = defaultdict(int)
        self.reported: set[int] = set()

    def update(self, observation: TrackObservation) -> RuleIncident | None:
        history = self.history[observation.track_id]
        history.append(observation)
        if observation.track_id in self.reported or len(history) < 10:
            return None
        first = history[0]
        dx, dy = observation.center[0] - first.center[0], observation.center[1] - first.center[1]
        distance = math.hypot(dx, dy)
        if distance < self.min_displacement_px:
            return None
        cosine = (dx / distance) * self.expected_flow[0] + (dy / distance) * self.expected_flow[1]
        opposite = cosine < self.opposite_cosine_threshold
        if not opposite:
            self.candidate_counts[observation.track_id] = 0
            return None
        self.candidate_counts[observation.track_id] += 1
        if self.candidate_counts[observation.track_id] < self.persistence_frames:
            return None
        self.reported.add(observation.track_id)
        return RuleIncident("Wrong-way driving", observation.track_id, observation.timestamp_seconds, f"Motion cosine {cosine:.2f} opposed the calibrated lane direction for {self.candidate_counts[observation.track_id]} observations.", "critical")


class RestrictedParkingDetector:
    def __init__(self, zones: list[list[list[float]]], threshold_seconds: int, frame_size: tuple[int, int]) -> None:
        self.zones, self.threshold_seconds, self.frame_size = zones, threshold_seconds, frame_size
        self.history: dict[int, deque[TrackObservation]] = defaultdict(lambda: deque(maxlen=180))
        self.stationary_since: dict[int, float] = {}
        self.reported: set[int] = set()

    def _inside_zone(self, point: tuple[float, float]) -> bool:
        import cv2
        import numpy as np
        width, height = self.frame_size
        for zone in self.zones:
            if len(zone) < 3:
                continue
            polygon = np.asarray([(x * width, y * height) for x, y in zone], dtype=np.float32)
            if cv2.pointPolygonTest(polygon, point, False) >= 0:
                return True
        return False

    def update(self, observation: TrackObservation) -> RuleIncident | None:
        history = self.history[observation.track_id]
        history.append(observation)
        if not self._inside_zone(observation.center):
            self.stationary_since.pop(observation.track_id, None)
            return None
        reference = next((item for item in history if observation.timestamp_seconds - item.timestamp_seconds >= 3), None)
        stationary = reference is not None and math.dist(observation.center, reference.center) < 12
        if not stationary:
            self.stationary_since.pop(observation.track_id, None)
            return None
        self.stationary_since.setdefault(observation.track_id, reference.timestamp_seconds)
        elapsed = observation.timestamp_seconds - self.stationary_since[observation.track_id]
        if elapsed < self.threshold_seconds or observation.track_id in self.reported:
            return None
        self.reported.add(observation.track_id)
        return RuleIncident("Illegal parking", observation.track_id, observation.timestamp_seconds, f"Stationary in a restricted zone for {elapsed:.0f}s.", "warning")


class EmergencyPriorityDetector:
    def __init__(self, density_reference: int = 12, waiting_reference_seconds: int = 30, weights: tuple[float, float, float] = (0.25, 0.55, 0.20), priority_threshold: float = 0.65) -> None:
        self.history: dict[int, deque[TrackObservation]] = defaultdict(lambda: deque(maxlen=240))
        self.emergency_ids: set[int] = set()
        self.stuck_ids: set[int] = set()
        self.reported: set[int] = set()
        self.density_samples: list[int] = []
        self.density_reference = max(1, density_reference)
        self.waiting_reference_seconds = max(1, waiting_reference_seconds)
        total_weight = sum(weights)
        self.weights = tuple(weight / total_weight for weight in weights) if total_weight else (0.25, 0.55, 0.20)
        self.priority_threshold = priority_threshold

    def record_density(self, vehicle_count: int) -> None:
        self.density_samples.append(vehicle_count)

    def update(self, observation: TrackObservation) -> RuleIncident | None:
        if not observation.is_emergency:
            return None
        self.emergency_ids.add(observation.track_id)
        history = self.history[observation.track_id]
        history.append(observation)
        reference = next((item for item in history if observation.timestamp_seconds - item.timestamp_seconds >= 8), None)
        if reference is None or math.dist(observation.center, reference.center) >= 25:
            return None
        self.stuck_ids.add(observation.track_id)
        if observation.track_id in self.reported:
            return None
        self.reported.add(observation.track_id)
        return RuleIncident("Emergency vehicle delayed", observation.track_id, observation.timestamp_seconds, "Custom-class emergency vehicle moved less than 25px over 8 seconds.", "critical")

    def priority(self) -> dict[str, float | str]:
        density_count = sum(self.density_samples) / len(self.density_samples) if self.density_samples else 0.0
        density = min(density_count / self.density_reference, 1.0)
        wait_seconds = 8.0 if self.stuck_ids else 0.0
        waiting = min(wait_seconds / self.waiting_reference_seconds, 1.0)
        emergency = 1.0 if self.emergency_ids else 0.0
        score = self.weights[0] * density + self.weights[1] * emergency + self.weights[2] * waiting
        return {"score": round(score * 100, 1), "decision": "PRIORITY GREEN (SIMULATED)" if score >= self.priority_threshold else "MONITOR (SIMULATED)", "density": round(density, 2), "waiting_seconds": wait_seconds, "weights": {"density": self.weights[0], "emergency": self.weights[1], "waiting": self.weights[2]}}
