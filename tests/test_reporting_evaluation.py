import pytest

from app.evaluation import AnnotationValidationError, evaluate_detection_tracking, regression_metrics, validate_annotation_frames
from app.reporting import build_report, congestion_csv, incidents_csv


def frame(index, objects):
    return {"frame_index": index, "objects": objects}


def obj(track_id, box, label="car", confidence=.9):
    return {"track_id": track_id, "label": label, "bbox_xyxy": box, "confidence": confidence}


def test_evaluation_reports_perfect_missing_and_incorrect_predictions():
    truth = [frame(1, [obj(1, [0, 0, 10, 10])])]
    perfect = evaluate_detection_tracking(truth, [frame(1, [obj(4, [0, 0, 10, 10])])])
    missing = evaluate_detection_tracking(truth, [frame(1, [])])
    incorrect = evaluate_detection_tracking(truth, [frame(1, [obj(4, [30, 30, 40, 40])])])
    assert perfect["precision"] == perfect["recall"] == perfect["mAP50"] == 1
    assert missing["recall"] == 0 and missing["tracking"]["false_negatives"] == 1
    assert incorrect["precision"] == 0 and incorrect["tracking"]["false_positives"] == 1


def test_tracking_id_switch_and_malformed_annotations_are_handled():
    truth = [frame(1, [obj(1, [0, 0, 10, 10])]), frame(2, [obj(1, [1, 0, 11, 10])])]
    predicted = [frame(1, [obj(5, [0, 0, 10, 10])]), frame(2, [obj(6, [1, 0, 11, 10])])]
    assert evaluate_detection_tracking(truth, predicted)["tracking"]["id_switches"] == 1
    with pytest.raises(AnnotationValidationError):
        validate_annotation_frames([{"frame_index": 1, "objects": [{"label": "car", "bbox_xyxy": [5, 0, 1, 2]}]}])


def test_forecast_metrics_and_report_formats_only_use_actual_result_fields():
    assert regression_metrics([2, 4], [1, 7])["mae"] == 2
    assert regression_metrics([2], [])["available"] is False
    result = {"metrics": {"total_vehicles": 2}, "incidents": [{"type": "Wrong-way driving", "vehicle_id": 8, "timestamp": "00:00:02", "severity": "critical", "details": "verified", "evidence": "001.jpg"}], "congestion": {"series": [{"timestamp_seconds": 2, "vehicle_count": 2, "average_speed_px_per_second": None, "congestion_level": "Low"}]}}
    report = build_report(result)
    assert report["evaluation"]["available"] is False
    assert "Wrong-way driving" in incidents_csv(result)
    assert "vehicle_count" in congestion_csv(result)
