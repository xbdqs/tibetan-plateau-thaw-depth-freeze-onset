"""Compare ERA5-Land summer water to Tibet-Obs wetness without freezing-event selection."""

import argparse
import calendar
from collections import defaultdict
from pathlib import Path
import runpy

import numpy as np


ROOT = Path(__file__).resolve().parent
PROCESSING = ROOT.parents[1]
LAYERS = ("0-7", "7-28")
QC_EXCLUSION = ("Maqu", "CST05", 2011)


def pair_records(observed, grid, cells, names):
    daily, monthly, seasonal = [], [], []
    for key, dates in sorted(observed.items()):
        if key not in grid:
            raise ValueError(f"No gridded water data for the qualified observation season {key}")
        n, station, year = key
        coord = cells[n, station]
        base = {"network": n, "subnetwork": names[n, station], "station": station, "year": year,
                "grid_lat": coord[0], "grid_lon": coord[1]}
        grid_days = grid[key]
        if not set(dates) <= set(grid_days):
            raise ValueError(f"Some valid observations lack corresponding grid dates: {key}")
        for layer in LAYERS:
            for d, (_, vwc) in sorted(dates.items()):
                daily.append({**base, "layer": layer, "date": d, "grid_calendar": "matched_dates",
                              "observed_vwc": vwc, "era5_vwc": grid_days[d][layer], "n_valid_days": 1})
            for month in (6, 7, 8):
                days = [d for d in dates if int(d[5:7]) == month]
                minimum = (3 * calendar.monthrange(year, month)[1] + 3) // 4
                if len(days) >= minimum:
                    monthly.append({**base, "layer": layer, "month": month, "grid_calendar": "matched_dates",
                                    "observed_vwc": float(np.mean([dates[d][1] for d in days])),
                                    "era5_vwc": float(np.mean([grid_days[d][layer] for d in days])),
                                    "n_valid_days": len(days)})
            observed_mean = float(np.mean([v[1] for v in dates.values()]))
            for grid_name, days in (("matched_dates", dates), ("full_calendar_jja", grid_days)):
                seasonal.append({**base, "layer": layer, "grid_calendar": grid_name, "observed_vwc": observed_mean,
                                 "era5_vwc": float(np.mean([grid_days[d][layer] for d in days])),
                                 "n_valid_days": len(dates), "n_grid_days": len(days)})
    return daily, monthly, seasonal


def pearson(x, y):
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def summarize(records):
    by_site = defaultdict(list)
    for i, r in enumerate(records):
        by_site[r["network"], r["station"]].append(i)
    observed = np.array([r["observed_vwc"] for r in records])
    era5 = np.array([r["era5_vwc"] for r in records])
    error = era5 - observed
    observed_centered = observed.copy()
    era5_centered = era5.copy()
    for idx in by_site.values():
        observed_centered[idx] -= observed[idx].mean()
        era5_centered[idx] -= era5[idx].mean()
    return {"n_pairs": len(records), "n_sites": len(by_site),
            "n_station_years": len({(r["network"], r["station"], r["year"]) for r in records}),
            "n_grid_cells": len({(r["grid_lat"], r["grid_lon"]) for r in records}),
            "pooled_bias_m3_m3": float(error.mean()), "pooled_mae_m3_m3": float(np.abs(error).mean()),
            "pooled_rmse_m3_m3": float(np.sqrt(np.square(error).mean())),
            "equal_site_bias_m3_m3": float(np.mean([error[idx].mean() for idx in by_site.values()])),
            "equal_site_mae_m3_m3": float(np.mean([np.abs(error[idx]).mean() for idx in by_site.values()])),
            "equal_site_rmse_m3_m3": float(np.sqrt(np.mean([np.square(error[idx]).mean() for idx in by_site.values()]))),
            "pooled_r": pearson(observed, era5), "within_site_centered_r": pearson(observed_centered, era5_centered)}


def score(pairs):
    aggregate, sites = [], []
    for timescale, rows in zip(("daily", "monthly", "jja"), pairs):
        groups, site_groups = defaultdict(list), defaultdict(list)
        for row in rows:
            key = row["layer"], row["grid_calendar"]
            groups[(*key, "all")].append(row)
            groups[(*key, row["subnetwork"])].append(row)
            site_groups[(*key, row["subnetwork"], row["network"], row["station"])].append(row)
        for grouping, output, names in (
            (groups, aggregate, ("layer", "grid_calendar", "subnetwork")),
            (site_groups, sites, ("layer", "grid_calendar", "subnetwork", "network", "station")),
        ):
            for key, selected in sorted(grouping.items()):
                output.append({"timescale": timescale, **dict(zip(names, key)), **summarize(selected)})
    return aggregate, sites


def shared_cell_spread(observed, grid, cells):
    colocated = defaultdict(list)
    for key in observed:
        colocated[(*cells[key[:2]], key[2])].append(key)
    output, daily_ranges = [], []
    for (lat, lon, year), keys in sorted(colocated.items()):
        if len(keys) < 2:
            continue
        by_day = defaultdict(list)
        for key in keys:
            for day, (_, vwc) in observed[key].items():
                by_day[day].append(vwc)
            for day, layer in grid[key].items():
                if layer != grid[keys[0]][day]:
                    raise ValueError(f"Gridded daily series differ within shared cell: {key}/{day}")
        comparisons = [max(v) - min(v) for v in by_day.values() if len(v) >= 2]
        daily_ranges.extend(comparisons)
        shared = set.intersection(*(set(observed[k]) for k in keys))
        site_means = [np.mean([observed[k][d][1] for d in shared]) for k in keys] if len(shared) >= 69 else []
        output.append({"grid_lat": lat, "grid_lon": lon, "year": year, "n_sites": len(keys),
                       "sites": " | ".join("/".join(k[:2]) for k in keys),
                       "days_with_two_or_more_observations": len(comparisons),
                       "days_observed_by_all_sites": len(shared),
                       "median_daily_range_m3_m3": float(np.median(comparisons)) if comparisons else None,
                       "max_daily_range_m3_m3": float(max(comparisons)) if comparisons else None,
                       "same_days_jja_observed_range_m3_m3": float(max(site_means) - min(site_means)) if site_means else None})
    return output, daily_ranges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "calibration_v1")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out == ROOT or not out.is_relative_to(ROOT) or out.exists():
        parser.error("Select a new output directory below ERA5TibetObs")

    daily_path = PROCESSING / "FreezeUp/TibetObs/network_v1/daily_layer_qc.csv"
    era5_path = ROOT / "era5_jja_daily.csv"
    freeze_path = ROOT.parent / "Freeze/evaluate_freeze_transfer.py"
    legacy = runpy.run_path(str(PROCESSING / "FreezeUp/evaluate_zhao_freezeup.py"))
    shallow = runpy.run_path(str(PROCESSING / "FreezeUp/TibetObs/evaluate_tibet_obs_shallow.py"))
    freeze = runpy.run_path(str(freeze_path))
    read, sha256 = legacy["read"], legacy["sha256"]
    fingerprints = {p: sha256(p) for p in (daily_path, era5_path, freeze_path)}
    names = {(r["network"], r["station"]): r["subnetwork"] for r in read(era5_path)}
    observation = freeze["load_daily"](daily_path)
    all_years = {key: dates for key, dates in observation.items() if 2008 <= key[2] <= 2018}
    qualified = {key: dates for key, dates in all_years.items() if len(dates) >= 69 and key != QC_EXCLUSION}
    if not qualified or {k[:2] for k in qualified} - set(names):
        raise ValueError("Missing grid metadata for qualified observations")
    grid, grid_cells = freeze["load_grid"](era5_path, tuple(qualified), names)
    pairs = pair_records(qualified, grid, grid_cells, names)
    aggregate, sites = score(pairs)
    spread, spread_daily = shared_cell_spread(qualified, grid, grid_cells)
    if any(sha256(p) != digest for p, digest in fingerprints.items()):
        raise RuntimeError("A calibration input changed during comparison")
    counts = {
        "qualification": "Independent of the occurrence or observability of freezing. At least 69 of 92 JJA dates at 10 cm passed the same valid positive observed soil temperature and VWC quality screens used for the freeze experiments. The previously flagged CST05 replacement season (station year 2011) was excluded.",
        "dates": "Monthly means require 75% daily coverage in the month. The primary comparison uses exactly the observed dates within a retained season at daily, monthly and JJA resolutions. The JJA sensitivity averages ERA5-Land across all 92 days with unchanged observed means and season IDs.",
        "metric_definitions": "All errors are ERA5-Land minus observed. Equal-site RMSE is the root of the mean of site-level MSEs. Pooled and within-site centered correlation are computed separately. The latter residualizes each variable by the mean of each site prior to pooling; daily and monthly correlations can still reflect the seasonal cycle.",
        "cell_spread": "For a same-grid, same-year group of two or more stations, daily ranges use dates available simultaneously at two or more stations and the JJA range uses station means on all-site common dates, requiring at least 69 such dates.",
        "n_station_years_with_any_positive_temp_and_vwc": len(all_years),
        "n_station_years_with_69_valid_days": sum(len(d) >= 69 for d in all_years.values()),
        "n_after_excluding_replacement": len(qualified),
        "n_sites": len(grid_cells), "n_grid_cells": len(set(grid_cells.values())),
        "n_valid_observation_days": sum(len(d) for d in qualified.values()),
        "n_shared_cell_years": len(spread),
        "n_unique_shared_cells": len({(r["grid_lat"], r["grid_lon"]) for r in spread}),
        "n_shared_cell_days_with_at_least_two_stations": len(spread_daily),
        "shared_cell_daily_range_median_m3_m3": float(np.median(spread_daily)),
        "shared_cell_daily_range_max_m3_m3": float(max(spread_daily)),
        "inputs_sha256": {str(p): digest for p, digest in fingerprints.items()},
    }
    shallow["publish"](out, {"calibration_scores.csv": aggregate, "station_scores.csv": sites,
                            "monthly_pairs.csv": pairs[1], "jja_pairs.csv": pairs[2],
                            "same_cell_spread.csv": spread}, counts, legacy["write_csv"])
    print(f"Retained {len(qualified)} non-event-selected seasons at {len(grid_cells)} sites after the quality screen.")
    for row in aggregate:
        if row["timescale"] == "jja" and row["grid_calendar"] == "matched_dates" and row["layer"] == "7-28":
            print(row["subnetwork"], row["n_pairs"],
                  *(round(row[k], 4) if row[k] is not None else "NA" for k in
                    ("pooled_bias_m3_m3", "pooled_mae_m3_m3", "pooled_rmse_m3_m3", "pooled_r", "within_site_centered_r")))


if __name__ == "__main__":
    main()
