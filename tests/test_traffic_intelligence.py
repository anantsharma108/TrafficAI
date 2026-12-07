import pytest

from app.evaluation import evaluate_detection_tracking, regression_metrics
from app.traffic_intelligence import CongestionAnalyzer, ConstantVelocityKalman, TrajectoryManager, forecast_density


def test_kalman_prediction_and_measurement_correction():
    filter_ = ConstantVelocityKalman(0, 0, process_noise=1, measurement_noise=1)
    filter_.correct(10, 0)
    before = filter_.predict(1)[0]
    after = filter_.correct(20, 0)[0]
    assert before > 0
    assert before < 20
    assert after > before
    assert after <= 20


def test_trajectory_gap_is_predicted_but_not_reported_as_detection():
    manager = TrajectoryManager(max_gap_seconds=3)
    manager.update(1, "car", (0, 0), 0)
    manager.update(1, "car", (10, 0), 1)
    manager.advance(2, set())
    points = manager.payload()[0]["trajectory"]
    assert points[-1]["detected"] is False
    assert points[-1]["position"][0] >= 10


def test_trajectory_prediction_stops_after_last_actual_observation_gap():
    manager = TrajectoryManager(max_gap_seconds=2, track_expiry_seconds=10)
    manager.update(1, "car", (0, 0), 0)
    manager.update(1, "car", (10, 0), 1)
    manager.advance(2, set())
    manager.advance(3, set())
    manager.advance(4, set())
    points = manager.payload()[0]["trajectory"]
    assert [point["timestamp_seconds"] for point in points] == [0, 1, 2, 3]
    assert all(point["detected"] is False for point in points[2:])


def test_stale_trajectory_is_expired_to_bound_track_retention():
    manager = TrajectoryManager(max_gap_seconds=1, track_expiry_seconds=3)
    manager.update(1, "car", (0, 0), 0)
    manager.advance(3.1, set())
    assert manager.tracks == {}


def test_trajectory_velocity_is_available_after_observations():
    manager = TrajectoryManager()
    manager.update(3, "bus", (0, 0), 0)
    manager.update(3, "bus", (20, 0), 2)
    data = manager.payload()[0]
    assert data["velocity_px_per_second"] > 0
    assert data["direction_degrees"] == pytest.approx(0, abs=10)


def test_congestion_series_classification_and_speed_proxy():
    analyzer = CongestionAnalyzer((2, 4, 6))
    analyzer.record(0, 1, [4, 6])
    sample = analyzer.record(1, 6, [8])
    summary = analyzer.summary()
    assert sample["congestion_level"] == "Severe"
    assert summary["series"][0]["average_speed_px_per_second"] == 5
    assert "not physical density" in summary["measurement_note"]


def test_forecast_handles_insufficient_and_sufficient_history():
    assert forecast_density([{"vehicle_count": 2}], minimum_history=3)["available"] is False
    forecast = forecast_density([{"vehicle_count": 1}, {"vehicle_count": 3}, {"vehicle_count": 5}], horizon_samples=2)
    assert forecast["available"] is True
    assert forecast["predicted_density_values"] == [7.0, 9.0]


def test_regression_metrics_and_ground_truth_unavailable_behaviour():
    metrics = regression_metrics([1, 3], [2, 1])
    assert metrics["mae"] == 1.5
    assert metrics["rmse"] == pytest.approx((2.5) ** .5)
    assert regression_metrics(None, None)["available"] is False
    unavailable = evaluate_detection_tracking(None, [])
    assert unavailable["available"] is False
    assert "required_format" in unavailable


def test_annotation_based_detection_and_tracking_metrics():
    truth = [{"frame_index": 1, "objects": [{"track_id": 1, "label": "car", "bbox_xyxy": [0, 0, 10, 10]}]}]
    predicted = [{"frame_index": 1, "objects": [{"track_id": 8, "label": "car", "bbox_xyxy": [0, 0, 10, 10], "confidence": .9}]}]
    metrics = evaluate_detection_tracking(truth, predicted)
    assert metrics["available"] is True
    assert metrics["precision"] == metrics["recall"] == 1
    assert metrics["tracking"]["mota"] == 1
