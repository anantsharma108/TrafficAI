import asyncio
import sys
from io import BytesIO

import pytest
from fastapi import BackgroundTasks, HTTPException, UploadFile

from app.detection_modules import EmergencyPriorityDetector, RestrictedParkingDetector, TrackObservation, WrongWayDetector
from app.main import ALLOWED_ORIGINS, _is_readable_video, upload_and_analyze, validate_zones


def observation(frame: int, x: float, y: float, *, track_id: int = 9, emergency: bool = False) -> TrackObservation:
    return TrackObservation(track_id, "ambulance" if emergency else "car", (x, y), frame, float(frame), emergency)


def events(detector, observations):
    return [event for event in (detector.update(item) for item in observations) if event]


def test_wrong_way_requires_sustained_opposite_motion_and_deduplicates():
    detector = WrongWayDetector(expected_flow=(0, -1), min_displacement_px=10, persistence_frames=2, observation_window_frames=2)
    result = events(detector, [observation(frame, 50, 100 + frame * 6) for frame in range(9)])
    assert [item.rule for item in result] == ["Wrong-way driving"]


def test_wrong_way_confirmations_use_non_overlapping_observation_windows():
    detector = WrongWayDetector(expected_flow=(0, -1), min_displacement_px=10, persistence_frames=3, observation_window_frames=3)
    assert not events(detector, [observation(frame, 50, 100 + frame * 6) for frame in range(8)])
    assert len(events(detector, [observation(frame, 50, 100 + frame * 6) for frame in range(8, 11)])) == 1


def test_wrong_way_ignores_permitted_stationary_and_noisy_motion():
    detector = WrongWayDetector(min_displacement_px=15, persistence_frames=2, observation_window_frames=2)
    normal = [observation(frame, 10, 100 - frame * 8) for frame in range(8)]
    stationary = [observation(frame + 20, 20 + (frame % 2), 50) for frame in range(8)]
    assert not events(detector, normal + stationary)


def test_wrong_way_requires_consecutive_confirmation_and_is_per_track():
    detector = WrongWayDetector(min_displacement_px=10, persistence_frames=3, observation_window_frames=2)
    first = [observation(frame, 10, 20 + frame * 7, track_id=1) for frame in range(3)]
    permitted = [observation(frame + 3, 10, 27 - frame * 7, track_id=1) for frame in range(4)]
    second = [observation(frame + 7, 20, 30 + frame * 8, track_id=2) for frame in range(8)]
    assert not events(detector, first + permitted)
    assert [item.track_id for item in events(detector, second)] == [2]


def test_parking_handles_multiple_zones_exit_movement_and_deduplication():
    zones = [[[0, 0], [.4, 0], [.4, 1], [0, 1]], [[.6, 0], [1, 0], [1, 1], [.6, 1]]]
    detector = RestrictedParkingDetector(zones, threshold_seconds=4, frame_size=(100, 100), observation_window_seconds=2)
    parked = [observation(frame, 20, 50) for frame in range(7)]
    assert len(events(detector, parked)) == 1
    assert not detector.update(observation(8, 50, 50))  # exits: state and incident dedupe reset
    moved = [observation(frame, 107 + frame * 3, 50) for frame in range(9, 14)]
    assert not events(detector, moved)
    parked_again = [observation(frame, 80, 50) for frame in range(14, 22)]
    assert len(events(detector, parked_again)) == 1


def test_parking_ignores_outside_zone_and_tracking_gap():
    detector = RestrictedParkingDetector([[[0, 0], [1, 0], [1, 1], [0, 1]]], threshold_seconds=4, frame_size=(100, 100), observation_window_seconds=2, tracking_grace_seconds=3)
    assert not events(detector, [observation(frame, 120, 50) for frame in range(8)])
    before_gap = [observation(frame, 50, 50) for frame in range(3)]
    after_gap = [observation(frame, 50, 50) for frame in range(10, 14)]
    assert not events(detector, before_gap + after_gap)


def test_emergency_priority_uses_observed_wait_and_resets_on_movement():
    detector = EmergencyPriorityDetector(waiting_reference_seconds=20, stationary_window_seconds=2, delay_alert_seconds=4)
    detector.record_density(6)
    result = events(detector, [observation(frame, 40, 40, emergency=True) for frame in range(7)])
    assert len(result) == 1
    assert detector.priority()["waiting_seconds"] == 6.0
    assert detector.update(observation(7, 90, 40, emergency=True)) is None
    assert detector.priority()["waiting_seconds"] == 0.0
    assert 9 not in detector.stuck_ids


def test_emergency_gap_does_not_fabricate_waiting_time():
    detector = EmergencyPriorityDetector(stationary_window_seconds=2, delay_alert_seconds=4, tracking_grace_seconds=3)
    events(detector, [observation(frame, 40, 40, emergency=True) for frame in range(3)])
    assert detector.update(observation(12, 40, 40, emergency=True)) is None
    assert detector.priority()["waiting_seconds"] == 0.0


def test_emergency_wait_expires_without_a_new_emergency_observation():
    detector = EmergencyPriorityDetector(stationary_window_seconds=2, delay_alert_seconds=4, tracking_grace_seconds=3)
    events(detector, [observation(frame, 40, 40, emergency=True) for frame in range(7)])
    assert detector.priority()["waiting_seconds"] == 6.0
    detector.advance_time(10)
    assert detector.priority()["waiting_seconds"] == 0.0


@pytest.mark.parametrize("value", ["{}", "[[[0, 0], [1, 1]]]", "[[[0, 0], [1.2, 0], [0, 1]]]", "[[[0, 0], [0, 0], [0, 0]]]"])
def test_invalid_restricted_polygons_are_rejected(value):
    import json

    with pytest.raises(ValueError):
        validate_zones(json.loads(value))


def test_valid_multiple_restricted_polygons_are_accepted():
    zones = validate_zones([[[0, 0], [1, 0], [0, 1]], [[.2, .2], [.8, .2], [.5, .8]]])
    assert len(zones) == 2


def test_api_rejects_invalid_upload_type_and_configuration_before_queuing():
    invalid_upload = UploadFile(BytesIO(b"not a video"), filename="incident.txt", headers={"content-type": "text/plain"})
    with pytest.raises(HTTPException, match="MP4") as error:
        asyncio.run(upload_and_analyze(BackgroundTasks(), invalid_upload))
    assert error.value.status_code == 400


def test_video_validation_fails_closed_without_opencv_and_cors_is_not_wildcard(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)
    assert _is_readable_video(tmp_path / "unverified.mp4") is False
    assert "*" not in ALLOWED_ORIGINS

    malformed_zone_upload = UploadFile(BytesIO(b"not reached"), filename="incident.mp4", headers={"content-type": "video/mp4"})
    with pytest.raises(HTTPException, match="Restricted zones") as error:
        asyncio.run(upload_and_analyze(BackgroundTasks(), malformed_zone_upload, restricted_zones="{", stationary_threshold=30, model_path="", lane_direction="up", min_displacement=48.0, persistence_frames=3, direction_cosine=-0.5, density_reference=12, waiting_reference=30, priority_weights="[0.25,0.55,0.20]", priority_threshold=0.65))
    assert error.value.status_code == 400
