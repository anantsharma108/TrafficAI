from app.detection_modules import EmergencyPriorityDetector, RestrictedParkingDetector, TrackObservation, WrongWayDetector


def observation(frame: int, x: float, y: float, emergency: bool = False) -> TrackObservation:
    return TrackObservation(9, "ambulance" if emergency else "car", (x, y), frame, frame / 10, emergency)


def test_wrong_way_requires_real_sustained_opposite_motion():
    detector = WrongWayDetector(expected_flow=(0, -1), min_displacement_px=20)
    events = [detector.update(observation(frame, 100, 100 + frame * 4)) for frame in range(12)]
    assert [event.rule for event in events if event] == ["Wrong-way driving"]


def test_parking_requires_zone_and_elapsed_stationary_time():
    detector = RestrictedParkingDetector([[[0, 0], [1, 0], [1, 1], [0, 1]]], threshold_seconds=3, frame_size=(100, 100))
    events = [detector.update(observation(frame, 50, 50)) for frame in range(80)]
    assert [event.rule for event in events if event] == ["Illegal parking"]


def test_emergency_priority_needs_custom_emergency_observation():
    detector = EmergencyPriorityDetector()
    for frame in range(100):
        detector.record_density(4)
        detector.update(observation(frame, 40, 40, emergency=True))
    assert detector.emergency_ids == {9}
    assert detector.stuck_ids == {9}
    assert detector.priority()["score"] > 0
