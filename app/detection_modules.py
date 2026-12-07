"""Model-agnostic traffic incident rules fed by real ByteTrack observations."""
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


def _point_in_polygon(point: tuple[float, float], polygon: list[tuple[float, float]]) -> bool:
    """Return whether a point is inside (or on an edge of) a simple polygon."""
    x, y = point
    inside = False
    for index, (x1, y1) in enumerate(polygon):
        x2, y2 = polygon[(index + 1) % len(polygon)]
        cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
        if min(y1, y2) <= y <= max(y1, y2) and abs(cross) < 1e-7 and min(x1, x2) <= x <= max(x1, x2):
            return True
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


class WrongWayDetector:
    def __init__(self, expected_flow: tuple[float, float] = (0.0, -1.0), min_displacement_px: float = 48.0, persistence_frames: int = 3, opposite_cosine_threshold: float = -0.5, observation_window_frames: int = 8) -> None:
        magnitude = math.hypot(*expected_flow)
        if magnitude == 0:
            raise ValueError("expected_flow cannot be the zero vector")
        if min_displacement_px <= 0 or persistence_frames < 1 or not -1 <= opposite_cosine_threshold < 0:
            raise ValueError("Invalid wrong-way detector configuration")
        self.expected_flow = (expected_flow[0] / magnitude, expected_flow[1] / magnitude)
        self.min_displacement_px = min_displacement_px
        self.persistence_frames = persistence_frames
        self.opposite_cosine_threshold = opposite_cosine_threshold
        self.observation_window_frames = max(1, observation_window_frames)
        self.history: dict[int, deque[TrackObservation]] = defaultdict(lambda: deque(maxlen=60))
        self.candidate_counts: dict[int, int] = defaultdict(int)
        self.last_confirmation_frame: dict[int, int] = {}
        self.reported: set[int] = set()

    def update(self, observation: TrackObservation) -> RuleIncident | None:
        history = self.history[observation.track_id]
        history.append(observation)
        reference = next((item for item in reversed(history) if observation.frame_index - item.frame_index >= self.observation_window_frames), None)
        if reference is None or observation.track_id in self.reported:
            return None
        dx, dy = observation.center[0] - reference.center[0], observation.center[1] - reference.center[1]
        distance = math.hypot(dx, dy)
        if distance < self.min_displacement_px:
            self.candidate_counts[observation.track_id] = 0
            self.last_confirmation_frame.pop(observation.track_id, None)
            return None
        cosine = (dx * self.expected_flow[0] + dy * self.expected_flow[1]) / distance
        if cosine >= self.opposite_cosine_threshold:
            self.candidate_counts[observation.track_id] = 0
            self.last_confirmation_frame.pop(observation.track_id, None)
            return None
        last_confirmation = self.last_confirmation_frame.get(observation.track_id)
        if last_confirmation is not None and observation.frame_index - last_confirmation < self.observation_window_frames:
            return None
        self.candidate_counts[observation.track_id] += 1
        self.last_confirmation_frame[observation.track_id] = observation.frame_index
        if self.candidate_counts[observation.track_id] < self.persistence_frames:
            return None
        self.reported.add(observation.track_id)
        return RuleIncident("Wrong-way driving", observation.track_id, observation.timestamp_seconds, f"Motion cosine {cosine:.2f} opposed the calibrated lane direction for {self.candidate_counts[observation.track_id]} consecutive observations.", "critical")


class RestrictedParkingDetector:
    def __init__(self, zones: list[list[list[float]]], threshold_seconds: int, frame_size: tuple[int, int], stationary_tolerance_px: float = 12.0, observation_window_seconds: float = 3.0, tracking_grace_seconds: float = 5.0) -> None:
        if threshold_seconds < 1 or stationary_tolerance_px <= 0:
            raise ValueError("Invalid restricted-parking detector configuration")
        self.zones = [[(float(x), float(y)) for x, y in zone] for zone in zones]
        self.threshold_seconds, self.frame_size = threshold_seconds, frame_size
        self.stationary_tolerance_px = stationary_tolerance_px
        self.observation_window_seconds = observation_window_seconds
        self.tracking_grace_seconds = tracking_grace_seconds
        self.history: dict[int, deque[TrackObservation]] = defaultdict(lambda: deque(maxlen=240))
        self.stationary_since: dict[int, float] = {}
        self.zone_by_track: dict[int, int] = {}
        self.last_seen: dict[int, float] = {}
        self.reported: set[int] = set()

    def _zone_index(self, point: tuple[float, float]) -> int | None:
        width, height = self.frame_size
        normalized = (point[0] / width, point[1] / height) if width and height else (-1.0, -1.0)
        for index, zone in enumerate(self.zones):
            if _point_in_polygon(normalized, zone):
                return index
        return None

    def _reset(self, track_id: int) -> None:
        self.stationary_since.pop(track_id, None)
        self.zone_by_track.pop(track_id, None)
        self.reported.discard(track_id)

    def update(self, observation: TrackObservation) -> RuleIncident | None:
        previous_seen = self.last_seen.get(observation.track_id)
        self.last_seen[observation.track_id] = observation.timestamp_seconds
        if previous_seen is not None and observation.timestamp_seconds - previous_seen > self.tracking_grace_seconds:
            self._reset(observation.track_id)
            self.history[observation.track_id].clear()
        zone_index = self._zone_index(observation.center)
        if zone_index is None:
            self._reset(observation.track_id)
            self.history[observation.track_id].clear()
            return None
        if self.zone_by_track.get(observation.track_id) not in (None, zone_index):
            self._reset(observation.track_id)
            self.history[observation.track_id].clear()
        self.zone_by_track[observation.track_id] = zone_index
        history = self.history[observation.track_id]
        history.append(observation)
        reference = next((item for item in history if observation.timestamp_seconds - item.timestamp_seconds >= self.observation_window_seconds), None)
        if reference is None:
            return None
        if math.dist(observation.center, reference.center) >= self.stationary_tolerance_px:
            self._reset(observation.track_id)
            self.zone_by_track[observation.track_id] = zone_index
            return None
        self.stationary_since.setdefault(observation.track_id, reference.timestamp_seconds)
        elapsed = observation.timestamp_seconds - self.stationary_since[observation.track_id]
        if elapsed < self.threshold_seconds or observation.track_id in self.reported:
            return None
        self.reported.add(observation.track_id)
        return RuleIncident("Illegal parking", observation.track_id, observation.timestamp_seconds, f"Stationary in restricted zone {zone_index + 1} for {elapsed:.0f}s.", "warning")


class EmergencyPriorityDetector:
    def __init__(self, density_reference: int = 12, waiting_reference_seconds: int = 30, weights: tuple[float, float, float] = (0.25, 0.55, 0.20), priority_threshold: float = 0.65, stationary_tolerance_px: float = 25.0, stationary_window_seconds: float = 3.0, delay_alert_seconds: float = 8.0, tracking_grace_seconds: float = 5.0) -> None:
        self.history: dict[int, deque[TrackObservation]] = defaultdict(lambda: deque(maxlen=240))
        self.emergency_ids: set[int] = set()
        self.stuck_ids: set[int] = set()
        self.stationary_since: dict[int, float] = {}
        self.waiting_seconds: dict[int, float] = {}
        self.last_seen: dict[int, float] = {}
        self.reported: set[int] = set()
        self.density_samples: list[int] = []
        self.density_reference = max(1, density_reference)
        self.waiting_reference_seconds = max(1, waiting_reference_seconds)
        self.stationary_tolerance_px = stationary_tolerance_px
        self.stationary_window_seconds = stationary_window_seconds
        self.delay_alert_seconds = delay_alert_seconds
        self.tracking_grace_seconds = tracking_grace_seconds
        total_weight = sum(weights)
        self.weights = tuple(weight / total_weight for weight in weights) if total_weight else (0.25, 0.55, 0.20)
        self.priority_threshold = priority_threshold

    def record_density(self, vehicle_count: int) -> None:
        self.density_samples.append(max(0, vehicle_count))

    def _reset_waiting(self, track_id: int) -> None:
        self.stationary_since.pop(track_id, None)
        self.waiting_seconds.pop(track_id, None)
        self.stuck_ids.discard(track_id)
        self.reported.discard(track_id)

    def advance_time(self, timestamp_seconds: float) -> None:
        """Expire active waits for emergency tracks that have stopped being observed."""
        stale_ids = [track_id for track_id, last_seen in self.last_seen.items() if timestamp_seconds - last_seen > self.tracking_grace_seconds]
        for track_id in stale_ids:
            self._reset_waiting(track_id)
            self.history.pop(track_id, None)
            self.last_seen.pop(track_id, None)

    def update(self, observation: TrackObservation) -> RuleIncident | None:
        self.advance_time(observation.timestamp_seconds)
        if not observation.is_emergency:
            return None
        self.emergency_ids.add(observation.track_id)
        previous_seen = self.last_seen.get(observation.track_id)
        self.last_seen[observation.track_id] = observation.timestamp_seconds
        if previous_seen is not None and observation.timestamp_seconds - previous_seen > self.tracking_grace_seconds:
            self._reset_waiting(observation.track_id)
            self.history[observation.track_id].clear()
        history = self.history[observation.track_id]
        history.append(observation)
        reference = next((item for item in history if observation.timestamp_seconds - item.timestamp_seconds >= self.stationary_window_seconds), None)
        if reference is None:
            return None
        if math.dist(observation.center, reference.center) >= self.stationary_tolerance_px:
            self._reset_waiting(observation.track_id)
            return None
        self.stationary_since.setdefault(observation.track_id, reference.timestamp_seconds)
        elapsed = observation.timestamp_seconds - self.stationary_since[observation.track_id]
        self.waiting_seconds[observation.track_id] = elapsed
        if elapsed < self.delay_alert_seconds:
            return None
        self.stuck_ids.add(observation.track_id)
        if observation.track_id in self.reported:
            return None
        self.reported.add(observation.track_id)
        return RuleIncident("Emergency vehicle delayed", observation.track_id, observation.timestamp_seconds, f"Emergency vehicle stationary for {elapsed:.1f}s based on tracked observations.", "critical")

    def priority(self) -> dict[str, float | str | dict[str, float]]:
        density_count = sum(self.density_samples) / len(self.density_samples) if self.density_samples else 0.0
        density = min(density_count / self.density_reference, 1.0)
        wait_seconds = max(self.waiting_seconds.values(), default=0.0)
        waiting = min(wait_seconds / self.waiting_reference_seconds, 1.0)
        emergency = 1.0 if self.emergency_ids else 0.0
        score = self.weights[0] * density + self.weights[1] * emergency + self.weights[2] * waiting
        return {"score": round(score * 100, 1), "decision": "PRIORITY GREEN (SIMULATED)" if score >= self.priority_threshold else "MONITOR (SIMULATED)", "density": round(density, 2), "waiting_seconds": round(wait_seconds, 1), "weights": {"density": self.weights[0], "emergency": self.weights[1], "waiting": self.weights[2]}}
