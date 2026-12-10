"""Freeze-event definitions used by the processed station-year inputs."""

import hashlib
from datetime import date, timedelta


ONE_DAY = timedelta(days=1)
PROTOCOLS = {
    "band_0p2_run_7": (0.2, 7),
    "band_0p1_run_7": (0.1, 7),
    "band_0p5_run_7": (0.5, 7),
    "band_0p2_run_14": (0.2, 14),
}


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def date_range(start, end):
    return [start + n * ONE_DAY for n in range((end - start).days + 1)]


def freeze_event(year, daily, band, run):
    start, end = date(year, 9, 1), date(year + 1, 1, 31)
    window = date_range(start, end)
    report = {
        "observed_days_in_autumn_window": sum(day in daily for day in window),
        "last_warm_date": None, "persistent_cold_start": None,
        "transition_days": None, "near_zero_days": None,
        "cold_days_before_persistent_run": None, "cold_start_days_since_sep1": None,
    }
    if not report["observed_days_in_autumn_window"]:
        return {**report, "temperature_status": "no_autumn_temperature"}
    earlier_gap, last_warm, consecutive = False, None, 0
    for day in window:
        if day not in daily:
            earlier_gap = True
            consecutive = 0
            continue
        value = daily[day]
        if value > band:
            last_warm = day
        consecutive = consecutive + 1 if value < -band else 0
        if consecutive == run:
            if earlier_gap:
                return {**report, "temperature_status": "gap_before_confirmed_cold_run"}
            if last_warm is None:
                return {**report, "temperature_status": "no_warm_anchor_after_august"}
            cold = day - timedelta(days=run - 1)
            interval = date_range(last_warm + ONE_DAY, cold - ONE_DAY)
            near_zero = sum(abs(daily[d]) <= band for d in interval)
            return {
                **report, "last_warm_date": last_warm, "persistent_cold_start": cold,
                "transition_days": len(interval), "near_zero_days": near_zero,
                "cold_days_before_persistent_run": len(interval) - near_zero,
                "cold_start_days_since_sep1": (cold - start).days,
                "temperature_status": "observed_transition",
            }
    return {**report, "temperature_status": "no_confirmed_run_by_jan31"}
