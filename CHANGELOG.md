# Changelog

## Phase 3 - Finalization, Evaluation & Reporting

- Added dashboard SVG analytics for observed vehicle counts, pixel-speed proxy, and recorded trajectories with explicit unavailable states.
- Added completed-job JSON reports and CSV exports for incidents and congestion observations.
- Added validation-first offline evaluation API with malformed-annotation errors, IoU matching, precision/recall, mAP50/mAP50-95, MOTA, ID switches, and held-out forecast MAE/RMSE support.
- Added reporting and evaluation regression coverage for perfect, missing, incorrect, malformed, and ID-switch cases.
- Documented final architecture, Windows workflow, report endpoints, annotation schema, metric interpretation, and limitations.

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
