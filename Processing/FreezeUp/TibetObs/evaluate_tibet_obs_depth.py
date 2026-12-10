"""Compare 10 cm and deeper Tibet-Obs freezing on the same station-years."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from screen_zhao_freezeup import PROTOCOLS as ZHAO_PROTOCOLS, sha256

YEARS = range(2008, 2019)
PROTOCOLS = {**ZHAO_PROTOCOLS, "band_1p0_run_7": (1.0, 7)}


SITE = ["network", "station"]
UNIT = [*SITE, "year"]
LAYER = [*UNIT, "depth_cm"]
SCORE_BANDS = ["band_0p2_run_7", "band_1p0_run_7"]
COMPLETE_EVENT = "observed_transition"
MIN_AUG_DAYS = 24


def common_august(daily, warm_threshold):
    is_august = daily.day.dt.month.eq(8) & daily.day.dt.year.isin(YEARS)
    usable = daily.loc[is_august & daily.paired_st_c.gt(warm_threshold)].dropna(subset=["paired_sm_vwc"])
    usable = usable.loc[~(usable.station.eq("CST05") & usable.day.dt.year.eq(2011) & usable.depth_cm.eq(10))]
    keys = [*SITE, "day"]
    shallow = usable.loc[usable.depth_cm.eq(10), [*keys, "paired_sm_vwc"]]
    pairs = usable.loc[usable.depth_cm.ne(10)].merge(
        shallow, on=keys, validate="many_to_one", suffixes=("_deep", "_10cm")
    )
    pairs["year"] = pairs.day.dt.year
    exposure = pairs.groupby(LAYER).agg(
        common_thawed_august_days=("day", "size"),
        vwc_deep=("paired_sm_vwc_deep", "mean"),
        vwc_10cm=("paired_sm_vwc_10cm", "mean"),
    ).reset_index()
    exposure = exposure.loc[exposure.common_thawed_august_days.ge(MIN_AUG_DAYS)].copy()
    exposure["vwc_deep_minus_10cm"] = exposure.vwc_deep - exposure.vwc_10cm
    return exposure


def with_endpoints(exposure, cohorts):
    endpoints = ["temperature_status", "cold_start_days_since_sep1", "near_zero_days"]
    event_key = [*UNIT, "protocol"]
    upper = cohorts.loc[cohorts.depth_cm.eq(10), [*event_key, *endpoints]]
    deeper = cohorts.loc[cohorts.depth_cm.ne(10), [*LAYER, "protocol", *endpoints]]
    rows = exposure.merge(deeper, on=LAYER, validate="one_to_many").merge(
        upper, on=event_key, validate="many_to_one", suffixes=("_deep", "_10cm")
    )
    if len(rows) != len(exposure) * len(PROTOCOLS):
        raise ValueError("August exposure has no matching protocol row")
    rows["both_events"] = rows.temperature_status_deep.eq(COMPLETE_EVENT) & rows.temperature_status_10cm.eq(COMPLETE_EVENT)
    rows["deep_no_run_complete_window"] = rows.temperature_status_deep.eq("no_run_full_window")
    rows["deep_lag_days"] = rows.cold_start_days_since_sep1_deep - rows.cold_start_days_since_sep1_10cm
    rows["near_zero_delta_days"] = rows.near_zero_days_deep - rows.near_zero_days_10cm
    return rows


def common_protocol_rows(rows, protocols):
    rows = rows.loc[rows.both_events & rows.protocol.isin(protocols)].copy()
    overlap = rows.groupby(LAYER)["protocol"].transform("nunique").eq(len(protocols))
    return rows.loc[overlap].copy()


def describe(rows):
    out = []
    for (depth, protocol), group in rows.groupby(["depth_cm", "protocol"]):
        for label, sample in [("All", group), *group.groupby("subnetwork")]:
            site_lags = sample.groupby(SITE).deep_lag_days.median()
            site_zero = sample.groupby(SITE).near_zero_delta_days.median()
            out.append({
                "depth_cm": depth, "protocol": protocol, "subnetwork": label,
                "station_years": len(sample), "stations": len(site_lags),
                "deep_lag_median_days": sample.deep_lag_days.median(),
                "deep_lag_positive_rows": sample.deep_lag_days.gt(0).sum(),
                "site_median_deep_lag_days": site_lags.median(),
                "extra_near_zero_median_days": sample.near_zero_delta_days.median(),
                "extra_near_zero_positive_rows": sample.near_zero_delta_days.gt(0).sum(),
                "site_median_extra_near_zero_days": site_zero.median(),
            })
    return pd.DataFrame(out)


def model_terms(sample, weather_window, fixed_station):
    weather = sample[[f"{weather_window}_air_temp_c", f"{weather_window}_precip_mm"]].to_numpy(dtype=float, copy=True)
    weather[:, 1] /= 100
    water = sample.vwc_deep_minus_10cm.to_numpy() * 10
    site = sample.site_id.to_numpy()
    intercept = (site[:, None] == np.unique(site)).astype(float) if fixed_station else np.ones((len(sample), 1))
    baseline = np.column_stack((intercept, weather))
    return baseline, np.column_stack((baseline, water))


def regress(sample, x, target):
    n_by_site = sample.groupby("site_id").site_id.transform("size").to_numpy()
    w = 1 / np.sqrt(n_by_site)
    beta, _, rank, _ = np.linalg.lstsq(w[:, None] * x, w * sample[target].to_numpy(), rcond=None)
    return beta if rank == x.shape[1] else None


def fold_scores(samples, grid, target, weather_window):
    # Fit on the same rows for both bands and both water-model specifications.
    predictions = {protocol: [] for protocol in SCORE_BANDS}
    levels = sorted(samples[SCORE_BANDS[0]][grid].unique())
    for test_label in levels:
        fold = {}
        for protocol, sample in samples.items():
            test = sample[grid].eq(test_label).to_numpy()
            base, full = model_terms(sample, weather_window, fixed_station=False)
            baseline = regress(sample.loc[~test], base[~test], target)
            estimated = regress(sample.loc[~test], full[~test], target)
            if baseline is not None and estimated is not None:
                fold[protocol] = pd.DataFrame({
                    "site_id": sample.loc[test, "site_id"].to_numpy(),
                    "base_mse": (base[test] @ baseline - sample.loc[test, target].to_numpy()) ** 2,
                    "water_mse": (full[test] @ estimated - sample.loc[test, target].to_numpy()) ** 2,
                })
        if len(fold) == len(samples):
            for protocol, test in fold.items():
                predictions[protocol].append(test)
    for protocol, folds in predictions.items():
        if not folds:
            continue
        error = pd.concat(folds, ignore_index=True)
        by_station = error.groupby("site_id")[["base_mse", "water_mse"]].mean()
        yield {
            "protocol": protocol,
            "test_unit": grid, "test_folds": len(folds), "total_folds": len(levels),
            "test_station_years": len(error), "test_stations": len(by_station),
            "rmse_base_pooled": np.sqrt(error.base_mse.mean()), "rmse_water_pooled": np.sqrt(error.water_mse.mean()),
            "rmse_base_equal_station": np.sqrt(by_station.base_mse.mean()),
            "rmse_water_equal_station": np.sqrt(by_station.water_mse.mean()),
        }


def diagnostic_models(rows):
    fixed40 = common_protocol_rows(rows.loc[rows.depth_cm.eq(40)], SCORE_BANDS)
    samples = {band: fixed40.loc[fixed40.protocol.eq(band)] for band in SCORE_BANDS}
    if not all(len(sample) for sample in samples.values()):
        raise ValueError("No shared 10–40 cm cohort across bands")
    out = []
    for target in ["deep_lag_days", "near_zero_delta_days"]:
        for window in ["son", "aug"]:
            coefficients = {}
            for band, sample in samples.items():
                _, design = model_terms(sample, window, fixed_station=True)
                beta = regress(sample, design, target)
                coefficients[band] = beta[-1] if beta is not None else None
            for grid in ["site_id", "grid", "subnetwork"]:
                for result in fold_scores(samples, grid, target, window):
                    out.append({
                        "depth_cm": 40, "outcome": target, "weather_window": window, **result,
                        "within_site_slope_days_per_0p1_vwc": coefficients[result["protocol"]],
                    })
    return pd.DataFrame(out)


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--screening-dir", type=Path, required=True)
    arg.add_argument("--weather-dir", type=Path, required=True)
    arg.add_argument("--output-dir", type=Path, required=True)
    args = arg.parse_args()
    parent = Path(__file__).resolve().parent
    output = args.output_dir.resolve()
    if output == parent or not output.is_relative_to(parent) or output.exists():
        arg.error("Use a new directory under Processing/FreezeUp/TibetObs")
    source = args.screening_dir
    daily_path, pair_path = (source / name for name in ("daily_layer_qc.csv", "freeze_up_pairs.csv"))
    weather_path = args.weather_dir / "tibet_obs_climate.csv"
    map_path = args.weather_dir / "tibet_obs_climate_checks.json"
    hashes = {path: sha256(path) for path in (daily_path, pair_path, weather_path, map_path)}
    daily = pd.read_csv(daily_path, parse_dates=["day"])
    cohorts = pd.read_csv(pair_path)
    weather = pd.read_csv(weather_path)
    station_map = pd.DataFrame(json.loads(map_path.read_text(encoding="utf-8"))["station_cells"])
    station_map["grid"] = station_map.grid_lat_index_0b.astype(str) + "_" + station_map.grid_lon_index_0b.astype(str)
    base = common_august(daily, 0)
    warmer = common_august(daily, 1)
    comparisons = with_endpoints(base, cohorts)
    keys_warm = warmer[LAYER].assign(pass_august_above_1c=True)
    comparisons = comparisons.merge(keys_warm, on=LAYER, how="left", validate="many_to_one")
    comparisons["pass_august_above_1c"] = comparisons.pass_august_above_1c.eq(True)
    comparisons = comparisons.merge(station_map[[*SITE, "subnetwork", "grid"]], on=SITE, how="left", validate="many_to_one")
    comparisons = comparisons.merge(weather, on=UNIT, how="left", validate="many_to_one")
    if comparisons[["subnetwork", "grid", "son_air_temp_c", "aug_air_temp_c"]].isna().any().any():
        raise ValueError("Depth comparison includes unmapped stations")
    comparisons["site_id"] = comparisons.network + "/" + comparisons.station
    coverage = comparisons.groupby(["subnetwork", "depth_cm", "protocol"]).agg(
        august_common_rows=("station", "size"), august_common_stations=("station", "nunique"),
        both_events=("both_events", "sum"), deep_no_run_complete_window=("deep_no_run_complete_window", "sum"),
    ).reset_index()
    all_rules = common_protocol_rows(comparisons, list(PROTOCOLS))
    descriptives = describe(all_rules)
    scores = diagnostic_models(comparisons)
    if any(sha256(path) != digest for path, digest in hashes.items()):
        raise RuntimeError("An input changed during evaluation")
    output.mkdir(parents=True, exist_ok=False)
    for table, name in ((comparisons, "depth_contrast_pairs"), (coverage, "depth_contrast_coverage"),
                        (descriptives, "depth_contrast_common_support"), (scores, "depth_contrast_models")):
        table.to_csv(output / f"{name}.csv", mode="x", index=False)
    checks = {
        "minimum_common_warm_august_days": MIN_AUG_DAYS,
        "descriptives_require_all_protocols": list(PROTOCOLS),
        "modeled_deeper_depth_cm": 40,
        "model_protocols": SCORE_BANDS,
        "matched_exposure_rows_before_temperature_screen": len(base),
        "matched_exposure_rows_using_both_daily_temperatures_above_1c": len(warmer),
        "source_sha256_before_and_after": {str(path): digest for path, digest in hashes.items()},
    }
    with (output / "checks.json").open("x", encoding="utf-8") as stream:
        json.dump(checks, stream, ensure_ascii=False, indent=2)
    print(descriptives.loc[descriptives.subnetwork.eq("All")].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
