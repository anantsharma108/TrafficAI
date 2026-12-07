# Changelog

## Phase 2 - Core Traffic Analysis and Intelligence Enhancements

- Retained Ultralytics ByteTrack as the sole live association tracker and documented its Kalman role.
- Added modular bounded trajectories with position, filtered pixel velocity, direction and explicitly labelled short-gap predictions that do not feed rules.
- Added configurable observed-vehicle congestion categories, time series, correctly labelled pixel-speed proxy and explainable least-squares congestion forecast.
- Added independent evaluation helpers for forecast MAE/RMSE plus explicit unavailable responses and annotation format for detection/tracking metrics without ground truth.
- Added dashboard congestion, forecast and trajectory summaries, plus deterministic tests for filtering, gaps, congestion, forecasts and evaluation safeguards.

## Phase 1 - Stabilization

- Consolidated evidence annotation into one renderer with vehicle ID, bounding box, incident, timestamp, and severity.
- Replaced fixed emergency waiting time with timestamp-based stationary observations and reset handling.
- Hardened wrong-way and restricted-parking rules with trajectory windows, noise thresholds, persistence, zones, gaps, and incident deduplication.
- Validated video uploads, detector configuration, restricted polygons, corrupt videos, and evidence paths.
- Added deterministic pytest coverage that does not require YOLO weights or a GPU.
- Required independent wrong-way confirmation windows, expiry of unseen emergency waits, fail-closed video decoding validation, and a configurable CORS allowlist.
