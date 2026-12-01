"""Pure production-KPI calculations used by the dashboard API."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable


def overlap_hours(
    event_start: datetime,
    event_end: datetime,
    period_start: datetime,
    period_end: datetime,
) -> float:
    """Return only the part of an event inside the selected period."""
    overlap_start = max(event_start, period_start)
    overlap_end = min(event_end, period_end)
    return max(0.0, (overlap_end - overlap_start).total_seconds() / 3600.0)


def state_hours(
    samples: Iterable[tuple[datetime, float]],
    period_start: datetime,
    period_end: datetime,
    max_gap_seconds: float = 5.0,
) -> tuple[float | None, float | None]:
    """Accumulate only continuously observed machine-state intervals."""
    ordered = sorted(samples, key=lambda item: item[0])
    if not ordered or period_end <= period_start:
        return None, None

    idle_seconds = 0.0
    operating_seconds = 0.0
    for index, (timestamp, state) in enumerate(ordered[:-1]):
        interval_start = max(timestamp, period_start)
        next_timestamp = ordered[index + 1][0]
        interval_end = min(next_timestamp, period_end)
        seconds = max(0.0, (interval_end - interval_start).total_seconds())
        if seconds > max_gap_seconds:
            continue
        if state == 1:
            idle_seconds += seconds
        else:
            operating_seconds += seconds

    return idle_seconds / 3600.0, operating_seconds / 3600.0


def production_window_state_hours(
    samples: Iterable[tuple[datetime, float]],
    *,
    max_gap_seconds: float = 15.0,
) -> tuple[float, float]:
    """Return idle/running hours only inside observed mode-3 production."""
    ordered = sorted(samples, key=lambda item: item[0])
    active_indexes = [index for index, (_, state) in enumerate(ordered) if state == 3]
    if not active_indexes:
        return 0.0, 0.0

    first_active = active_indexes[0]
    last_active = active_indexes[-1]
    idle_seconds = 0.0
    running_seconds = 0.0
    for index in range(first_active, min(last_active + 1, len(ordered) - 1)):
        timestamp, state = ordered[index]
        next_timestamp = ordered[index + 1][0]
        seconds = max(0.0, (next_timestamp - timestamp).total_seconds())
        if seconds > max_gap_seconds:
            continue
        if state == 1:
            idle_seconds += seconds
        elif state == 3:
            running_seconds += seconds

    return idle_seconds / 3600.0, running_seconds / 3600.0


def calculate_summary_metrics(
    *,
    total_cycles: int,
    ready_cycles: int,
    normal_cycles: int,
    flagged_cycles: int,
    operating_time_h: float | None,
    available_time_h: float | None,
    downtime_h: float,
    downtime_events: int,
) -> dict[str, float | None]:
    """Calculate only KPIs whose required inputs are available."""
    scored_cycles = normal_cycles + flagged_cycles
    availability = None
    if available_time_h is not None and available_time_h > 0:
        availability = 100.0 * (available_time_h - downtime_h) / available_time_h
        availability = min(100.0, max(0.0, availability))

    utilization = None
    if (
        operating_time_h is not None
        and available_time_h is not None
        and available_time_h > 0
    ):
        utilization = 100.0 * operating_time_h / available_time_h
        utilization = min(100.0, max(0.0, utilization))

    return {
        "data_quality_ready_percent": (
            100.0 * ready_cycles / total_cycles if total_cycles else None
        ),
        "anomaly_rate_percent": (
            100.0 * flagged_cycles / scored_cycles if scored_cycles else None
        ),
        "cycles_per_operating_hour": (
            total_cycles / operating_time_h
            if total_cycles and operating_time_h is not None and operating_time_h > 0
            else None
        ),
        "availability_percent": availability,
        "utilization_percent": utilization,
        "mtbf_h": (
            operating_time_h / downtime_events
            if downtime_events and operating_time_h is not None
            else None
        ),
        "mttr_h": downtime_h / downtime_events if downtime_events else None,
    }
