"""Portable reports derived only from completed analysis results."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
from io import StringIO
from typing import Any


def build_report(result: dict[str, Any]) -> dict[str, Any]:
    """Create a stable report envelope without inventing unavailable values."""
    return {
        "project": "TrafficAI",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "analysis": result,
        "evaluation": result.get("evaluation", {"available": False, "reason": "No ground-truth evaluation has been performed for this analysis."}),
        "limitations": [
            "Vehicle count is a camera-view occupancy proxy, not physical road density.",
            "Speed is pixels/second unless camera distance calibration is supplied.",
            "Forecasts are an explainable baseline and require held-out validation.",
            "Detection and tracking metrics require user-provided ground-truth annotations.",
        ],
    }


def incidents_csv(result: dict[str, Any]) -> str:
    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=["type", "vehicle_id", "timestamp", "severity", "details", "evidence"])
    writer.writeheader()
    writer.writerows(result.get("incidents", []))
    return output.getvalue()


def congestion_csv(result: dict[str, Any]) -> str:
    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=["timestamp_seconds", "vehicle_count", "average_speed_px_per_second", "congestion_level"])
    writer.writeheader()
    writer.writerows(result.get("congestion", {}).get("series", []))
    return output.getvalue()
