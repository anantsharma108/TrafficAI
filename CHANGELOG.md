# Changelog

## Phase 1 - Stabilization

- Consolidated evidence annotation into one renderer with vehicle ID, bounding box, incident, timestamp, and severity.
- Replaced fixed emergency waiting time with timestamp-based stationary observations and reset handling.
- Hardened wrong-way and restricted-parking rules with trajectory windows, noise thresholds, persistence, zones, gaps, and incident deduplication.
- Validated video uploads, detector configuration, restricted polygons, corrupt videos, and evidence paths.
- Added deterministic pytest coverage that does not require YOLO weights or a GPU.
- Required independent wrong-way confirmation windows, expiry of unseen emergency waits, fail-closed video decoding validation, and a configurable CORS allowlist.
