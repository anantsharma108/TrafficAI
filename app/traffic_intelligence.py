"""Model-independent traffic intelligence primitives.

ByteTrack remains responsible for detection-to-track association in the live
pipeline.  The Kalman filter here only maintains a reporting trajectory for an
already assigned ByteTrack ID; predicted points are never treated as detected
vehicles or fed to incident rules.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from statistics import mean


def _matmul(left: list[list[float]], right: list[list[float]]) -> list[list[float]]:
    return [[sum(left[i][k] * right[k][j] for k in range(len(right))) for j in range(len(right[0]))] for i in range(len(left))]


def _transpose(matrix: list[list[float]]) -> list[list[float]]:
    return [list(column) for column in zip(*matrix)]


def _inverse_2(matrix: list[list[float]]) -> list[list[float]]:
    determinant = matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]
    if abs(determinant) < 1e-12:
        raise ValueError("Kalman innovation covariance is singular")
    return [[matrix[1][1] / determinant, -matrix[0][1] / determinant], [-matrix[1][0] / determinant, matrix[0][0] / determinant]]


class ConstantVelocityKalman:
    """A configurable x/y constant-velocity filter with state [x, y, vx, vy]."""

    def __init__(self, x: float, y: float, *, process_noise: float = 4.0, measurement_noise: float = 16.0) -> None:
        if process_noise <= 0 or measurement_noise <= 0:
            raise ValueError("Kalman noise parameters must be positive")
        self.state = [float(x), float(y), 0.0, 0.0]
        self.covariance = [[100.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
        self.process_noise, self.measurement_noise = process_noise, measurement_noise

    def predict(self, dt: float) -> tuple[float, float]:
        if dt < 0:
            raise ValueError("dt cannot be negative")
        transition = [[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]]
        self.state = [row[0] for row in _matmul(transition, [[value] for value in self.state])]
        # White-noise acceleration model.  This lets uncertainty grow during gaps.
        q, dt2, dt3, dt4 = self.process_noise, dt * dt, dt ** 3, dt ** 4
        noise = [[dt4 / 4, 0, dt3 / 2, 0], [0, dt4 / 4, 0, dt3 / 2], [dt3 / 2, 0, dt2, 0], [0, dt3 / 2, 0, dt2]]
        propagated = _matmul(_matmul(transition, self.covariance), _transpose(transition))
        self.covariance = [[propagated[i][j] + q * noise[i][j] for j in range(4)] for i in range(4)]
        return self.position

    def correct(self, x: float, y: float) -> tuple[float, float]:
        measurement = [float(x), float(y)]
        innovation = [measurement[0] - self.state[0], measurement[1] - self.state[1]]
        s = [[self.covariance[0][0] + self.measurement_noise, self.covariance[0][1]], [self.covariance[1][0], self.covariance[1][1] + self.measurement_noise]]
        gain = _matmul([[self.covariance[i][0], self.covariance[i][1]] for i in range(4)], _inverse_2(s))
        self.state = [self.state[i] + gain[i][0] * innovation[0] + gain[i][1] * innovation[1] for i in range(4)]
        identity_minus_kh = [[(1.0 if i == j else 0.0) - (gain[i][j] if j < 2 else 0.0) for j in range(4)] for i in range(4)]
        self.covariance = _matmul(identity_minus_kh, self.covariance)
        return self.position

    @property
    def position(self) -> tuple[float, float]:
        return (self.state[0], self.state[1])

    @property
    def velocity(self) -> tuple[float, float]:
        return (self.state[2], self.state[3])


@dataclass
class TrajectoryPoint:
    timestamp_seconds: float
    position: tuple[float, float]
    detected: bool


@dataclass
class VehicleTrajectory:
    track_id: int
    label: str
    filter: ConstantVelocityKalman
    last_timestamp: float
    last_observed_timestamp: float
    points: deque[TrajectoryPoint] = field(default_factory=lambda: deque(maxlen=120))
    missed_samples: int = 0

    def observe(self, position: tuple[float, float], timestamp: float) -> None:
        dt = max(0.0, timestamp - self.last_timestamp)
        if dt:
            self.filter.predict(dt)
        self.filter.correct(*position)
        self.last_timestamp = timestamp
        self.last_observed_timestamp = timestamp
        self.missed_samples = 0
        self.points.append(TrajectoryPoint(timestamp, position, True))

    def predict_gap(self, timestamp: float) -> None:
        dt = max(0.0, timestamp - self.last_timestamp)
        if not dt:
            return
        position = self.filter.predict(dt)
        self.last_timestamp = timestamp
        self.missed_samples += 1
        self.points.append(TrajectoryPoint(timestamp, position, False))


class TrajectoryManager:
    """Retains bounded trajectories and explicitly labelled short-gap predictions."""

    def __init__(self, *, max_gap_seconds: float = 2.0, track_expiry_seconds: float | None = None, process_noise: float = 4.0, measurement_noise: float = 16.0) -> None:
        if max_gap_seconds <= 0:
            raise ValueError("max_gap_seconds must be positive")
        self.max_gap_seconds = max_gap_seconds
        self.track_expiry_seconds = track_expiry_seconds if track_expiry_seconds is not None else max(15.0, max_gap_seconds * 5)
        if self.track_expiry_seconds < self.max_gap_seconds:
            raise ValueError("track_expiry_seconds cannot be shorter than max_gap_seconds")
        self.process_noise, self.measurement_noise = process_noise, measurement_noise
        self.tracks: dict[int, VehicleTrajectory] = {}

    def update(self, track_id: int, label: str, position: tuple[float, float], timestamp: float) -> VehicleTrajectory:
        track = self.tracks.get(track_id)
        if track is None:
            track = VehicleTrajectory(track_id, label, ConstantVelocityKalman(*position, process_noise=self.process_noise, measurement_noise=self.measurement_noise), timestamp, timestamp)
            track.points.append(TrajectoryPoint(timestamp, position, True))
            self.tracks[track_id] = track
        else:
            track.observe(position, timestamp)
        return track

    def advance(self, timestamp: float, observed_ids: set[int]) -> None:
        expired_ids = []
        for track_id, track in self.tracks.items():
            age_since_observation = timestamp - track.last_observed_timestamp
            if age_since_observation > self.track_expiry_seconds:
                expired_ids.append(track_id)
            elif track_id not in observed_ids and age_since_observation <= self.max_gap_seconds:
                track.predict_gap(timestamp)
        for track_id in expired_ids:
            self.tracks.pop(track_id, None)

    def payload(self, limit: int = 25) -> list[dict]:
        items = []
        for track in list(self.tracks.values())[-limit:]:
            vx, vy = track.filter.velocity
            speed = math.hypot(vx, vy)
            direction = math.degrees(math.atan2(vy, vx)) if speed else None
            items.append({"track_id": track.track_id, "label": track.label, "position": [round(value, 1) for value in track.filter.position], "velocity_px_per_second": round(speed, 2), "direction_degrees": round(direction, 1) if direction is not None else None, "trajectory": [{"timestamp_seconds": round(point.timestamp_seconds, 2), "position": [round(value, 1) for value in point.position], "detected": point.detected} for point in track.points]})
        return items


class CongestionAnalyzer:
    """Counts observed vehicles; this is not physical area density without calibration."""

    def __init__(self, thresholds: tuple[int, int, int] = (6, 12, 20)) -> None:
        if len(thresholds) != 3 or any(value < 0 for value in thresholds) or list(thresholds) != sorted(thresholds):
            raise ValueError("Congestion thresholds must be three ascending non-negative values")
        self.thresholds = thresholds
        self.samples: list[dict] = []

    def category(self, count: float) -> str:
        low, moderate, high = self.thresholds
        return "Low" if count < low else "Moderate" if count < moderate else "High" if count < high else "Severe"

    def record(self, timestamp_seconds: float, vehicle_count: int, speeds_px_per_second: list[float]) -> dict:
        sample = {"timestamp_seconds": round(timestamp_seconds, 2), "vehicle_count": max(0, vehicle_count), "average_speed_px_per_second": round(mean(speeds_px_per_second), 2) if speeds_px_per_second else None}
        sample["congestion_level"] = self.category(sample["vehicle_count"])
        self.samples.append(sample)
        return sample

    def summary(self) -> dict:
        latest = self.samples[-1] if self.samples else {"vehicle_count": 0, "average_speed_px_per_second": None, "congestion_level": "Low"}
        return {"series": self.samples, "latest": latest, "thresholds": {"moderate_at": self.thresholds[0], "high_at": self.thresholds[1], "severe_at": self.thresholds[2]}, "measurement_note": "Vehicle count per sampled frame is a camera-view occupancy proxy, not physical density. Speed is pixels/second because no distance calibration was supplied."}


def forecast_density(samples: list[dict], *, horizon_samples: int = 3, minimum_history: int = 3) -> dict:
    """Explainable least-squares trend forecast over observations already seen."""
    if horizon_samples < 1:
        raise ValueError("horizon_samples must be positive")
    counts = [float(item["vehicle_count"]) for item in samples]
    if len(counts) < minimum_history:
        return {"available": False, "reason": f"At least {minimum_history} observations are required; received {len(counts)}.", "predicted_density_values": [], "predicted_congestion_level": None}
    x_mean, y_mean = (len(counts) - 1) / 2, mean(counts)
    denominator = sum((index - x_mean) ** 2 for index in range(len(counts)))
    slope = sum((index - x_mean) * (value - y_mean) for index, value in enumerate(counts)) / denominator
    intercept = y_mean - slope * x_mean
    values = [max(0.0, intercept + slope * (len(counts) + step)) for step in range(horizon_samples)]
    return {"available": True, "method": "linear_trend_least_squares", "horizon_samples": horizon_samples, "predicted_density_values": [round(value, 2) for value in values], "predicted_congestion_level": None}
