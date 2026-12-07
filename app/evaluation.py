"""Offline evaluation helpers. They never invent labels or scores."""
from __future__ import annotations

import math
from statistics import mean


class AnnotationValidationError(ValueError):
    pass


def validate_annotation_frames(frames: object, *, require_identities: bool = False) -> list[dict]:
    """Validate an annotation payload before metrics are calculated."""
    if not isinstance(frames, list):
        raise AnnotationValidationError("Annotations must be a list of frame records.")
    validated: list[dict] = []
    for frame in frames:
        if not isinstance(frame, dict) or not isinstance(frame.get("frame_index"), int) or frame["frame_index"] < 0 or not isinstance(frame.get("objects"), list):
            raise AnnotationValidationError("Each frame needs a non-negative integer frame_index and objects list.")
        objects = []
        for object_ in frame["objects"]:
            if not isinstance(object_, dict) or not isinstance(object_.get("label"), str) or not object_["label"].strip():
                raise AnnotationValidationError("Each object needs a non-empty string label.")
            box = object_.get("bbox_xyxy")
            if not isinstance(box, list) or len(box) != 4 or any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in box) or box[2] <= box[0] or box[3] <= box[1]:
                raise AnnotationValidationError("bbox_xyxy must be four numeric values with x2>x1 and y2>y1.")
            if require_identities and not isinstance(object_.get("track_id"), int):
                raise AnnotationValidationError("Tracking evaluation requires integer track_id values.")
            if "confidence" in object_ and (not isinstance(object_["confidence"], (int, float)) or not 0 <= object_["confidence"] <= 1):
                raise AnnotationValidationError("confidence must be between 0 and 1.")
            objects.append(dict(object_))
        validated.append({"frame_index": frame["frame_index"], "objects": objects})
    return validated


def regression_metrics(actual: list[float] | None, predicted: list[float] | None) -> dict:
    if actual is None or predicted is None:
        return {"available": False, "reason": "Ground-truth observations were not supplied."}
    if not actual or len(actual) != len(predicted):
        return {"available": False, "reason": "Actual and predicted observations must be non-empty and have equal length."}
    errors = [float(prediction) - float(target) for target, prediction in zip(actual, predicted)]
    return {"available": True, "mae": sum(abs(error) for error in errors) / len(errors), "rmse": math.sqrt(sum(error * error for error in errors) / len(errors)), "observations": len(errors)}


def unavailable_detection_tracking_metrics() -> dict:
    return {"available": False, "reason": "Bounding-box and identity annotations are required to calculate precision, recall, mAP, MOTA, or ID switches.", "required_format": {"frame_index": 1, "objects": [{"track_id": 7, "label": "car", "bbox_xyxy": [10, 20, 80, 100]}]}}


def _iou(first: list[float], second: list[float]) -> float:
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    union = (first[2] - first[0]) * (first[3] - first[1]) + (second[2] - second[0]) * (second[3] - second[1]) - intersection
    return intersection / union if union > 0 else 0.0


def _objects(frames: list[dict]) -> list[dict]:
    return [{**object_, "frame_index": frame["frame_index"]} for frame in frames for object_ in frame.get("objects", [])]


def _average_precision(ground_truth: list[dict], predictions: list[dict], label: str, threshold: float) -> float:
    targets = [item for item in ground_truth if item["label"] == label]
    candidates = sorted((item for item in predictions if item["label"] == label), key=lambda item: float(item.get("confidence", 1.0)), reverse=True)
    if not targets:
        return 0.0
    matched: set[tuple[int, int]] = set()
    true_positive, false_positive, curve = 0, 0, []
    for candidate in candidates:
        options = [(index, item) for index, item in enumerate(targets) if item["frame_index"] == candidate["frame_index"] and (candidate["frame_index"], index) not in matched]
        best = max(options, key=lambda pair: _iou(candidate["bbox_xyxy"], pair[1]["bbox_xyxy"]), default=None)
        if best and _iou(candidate["bbox_xyxy"], best[1]["bbox_xyxy"]) >= threshold:
            matched.add((candidate["frame_index"], best[0])); true_positive += 1
        else:
            false_positive += 1
        curve.append((true_positive / (true_positive + false_positive), true_positive / len(targets)))
    # Interpolated area under precision-recall curve.
    return sum(max((precision for precision, recall in curve if recall >= point), default=0.0) for point in (index / 100 for index in range(101))) / 101


def evaluate_detection_tracking(ground_truth: list[dict] | None, predictions: list[dict] | None) -> dict:
    if not ground_truth or predictions is None:
        return unavailable_detection_tracking_metrics()
    try:
        targets, candidates = _objects(validate_annotation_frames(ground_truth)), _objects(validate_annotation_frames(predictions))
        if not targets or any("bbox_xyxy" not in item or "label" not in item for item in targets + candidates):
            raise ValueError
    except (KeyError, TypeError, ValueError, AnnotationValidationError):
        return {"available": False, "reason": "Annotations must contain frame_index, label and bbox_xyxy for each object.", "required_format": unavailable_detection_tracking_metrics()["required_format"]}
    labels = sorted({item["label"] for item in targets})
    ap50 = {label: _average_precision(targets, candidates, label, .5) for label in labels}
    map5095 = mean(_average_precision(targets, candidates, label, threshold) for label in labels for threshold in (0.5 + index * .05 for index in range(10)))
    # Greedy per-frame IoU matching for standard count-based MOTA components.
    matched_targets: set[tuple[int, int]] = set(); false_positives = 0; id_switches = 0; prior_ids: dict[int, int] = {}
    for candidate in candidates:
        options = [(index, item) for index, item in enumerate(targets) if item["frame_index"] == candidate["frame_index"] and item["label"] == candidate["label"] and (candidate["frame_index"], index) not in matched_targets]
        best = max(options, key=lambda pair: _iou(candidate["bbox_xyxy"], pair[1]["bbox_xyxy"]), default=None)
        if not best or _iou(candidate["bbox_xyxy"], best[1]["bbox_xyxy"]) < .5:
            false_positives += 1; continue
        matched_targets.add((candidate["frame_index"], best[0]))
        if "track_id" in candidate and "track_id" in best[1]:
            truth_id, predicted_id = best[1]["track_id"], candidate["track_id"]
            if truth_id in prior_ids and prior_ids[truth_id] != predicted_id:
                id_switches += 1
            prior_ids[truth_id] = predicted_id
    true_positives = len(matched_targets); false_negatives = len(targets) - true_positives
    return {"available": True, "iou_matching_threshold": 0.5, "precision": true_positives / max(1, true_positives + false_positives), "recall": true_positives / len(targets), "mAP50": mean(ap50.values()), "mAP50_95": map5095, "tracking": {"mota": 1 - (false_negatives + false_positives + id_switches) / len(targets), "id_switches": id_switches, "false_negatives": false_negatives, "false_positives": false_positives}, "annotation_format": unavailable_detection_tracking_metrics()["required_format"]}
