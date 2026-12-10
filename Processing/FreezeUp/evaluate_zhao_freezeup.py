"""Compare autumn weather and measured antecedent soil water for direct freeze-up endpoints."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


PRIMARY = "band_0p2_run_7"
TARGETS = ("near_zero_days", "cold_start_days_since_sep1")
CASES = ("shallow_10cm", "shallow_all", "shallow_10cm_without_QT09", "middle_august")
FIRST_TEST_YEAR = 2010


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def data_for_case(screen, weather, case, protocol):
    records = []
    for row in screen:
        if row["paired"] != "True" or row["protocol"] != protocol:
            continue
        if row["analysis"] != ("middle_august" if case == "middle_august" else "shallow_jja"):
            continue
        if "10cm" in case and int(row["depth_cm"]) != 10:
            continue
        if case.endswith("without_QT09") and row["station"] == "QT09":
            continue
        year, station = int(row["year"]), row["station"]
        atmospheric = weather[station, year]
        records.append({
            "station": station, "year": year, "depth_cm": int(row["depth_cm"]),
            "vwc_m3_m3": float(row["vwc_m3_m3"]), "son_t_c": float(atmospheric["son_air_temp_c"]),
            "son_p_mm": float(atmospheric["son_precip_mm"]),
            **{field: int(row[field]) for field in TARGETS},
        })
    if len({(r["station"], r["year"]) for r in records}) != len(records):
        raise ValueError(f"Duplicate pair in {case} {protocol}")
    return {key: np.array([row[key] for row in records]) for key in records[0]}


def fit(data, target, train, test, station_effects):
    sites = data["station"]
    if station_effects:
        intercepts = (sites[:, None] == np.unique(sites[train])).astype(float)
        if not np.all(intercepts[test].sum(axis=1) == 1):
            raise ValueError("Unknown test site in station-effect validation")
    else:
        intercepts = np.ones((len(sites), 1))
    counts = Counter(sites[train])
    weights = np.sqrt([1 / counts[site] for site in sites[train]])
    y = data[target][train] * weights
    standardized = np.column_stack((data["son_t_c"], data["son_p_mm"] / 100, data["vwc_m3_m3"] * 10))
    # Each site's training observations jointly contribute one site's worth of weight.
    results = {}
    for name, terms in (("reference", 0), ("weather", 2), ("weather_water", 3)):
        design = np.column_stack((intercepts, standardized[:, :terms]))
        coefficients, _, rank, _ = np.linalg.lstsq(design[train] * weights[:, None], y, rcond=None)
        if rank != design.shape[1]:
            return None
        estimate = np.maximum(0, design[test] @ coefficients)
        results[name] = estimate
        if name == "weather_water":
            results["vwc_slope_days_per_0p1_m3_m3"] = float(coefficients[-1])
    return results


def holdouts(data, regime):
    sites, years = data["station"], data["year"]
    if regime == "unseen_station":
        for station in np.unique(sites):
            test = sites == station
            yield str(station), ~test, test
    else:
        for year in range(FIRST_TEST_YEAR, int(max(years)) + 1):
            previous = years < year
            eligible_sites = [site for site, n in Counter(sites[previous]).items() if n >= 2]
            eligible = np.isin(sites, eligible_sites)
            test = (years == year) & eligible
            if test.any():
                yield str(year), previous & eligible, test


def analyze(data, case, target, regimes):
    sites = data["station"]
    all_rows = np.ones(len(sites), dtype=bool)
    no_test = ~all_rows
    base = fit(data, target, all_rows, no_test, True)
    if base is None:
        raise ValueError(f"Rank-deficient full-record model in {case}")
    influence = []
    for station in np.unique(sites):
        subset = sites != station
        result = fit(data, target, subset, no_test, True)
        if result is not None:
            influence.append(result["vwc_slope_days_per_0p1_m3_m3"])
    coefficients = {
        "case": case, "outcome": target, "paired_rows": len(sites), "paired_sites": len(set(sites)),
        "within_site_slope_days_per_0p1_m3_m3": base["vwc_slope_days_per_0p1_m3_m3"],
        "leave_one_station_slope_min": min(influence, default=None),
        "leave_one_station_slope_max": max(influence, default=None),
    }
    predictions = []
    for regime in regimes:
        for label, train, test in holdouts(data, regime):
            result = fit(data, target, train, test, regime == "forward_known_station")
            if result is None:
                continue
            for index, i in enumerate(np.flatnonzero(test)):
                predictions.append({
                    "case": case, "outcome": target, "regime": regime, "fold": label,
                    "station": sites[i], "year": int(data["year"][i]), "n_train": int(train.sum()),
                    "observed": int(data[target][i]),
                    **{name: float(result[name][index]) for name in ("reference", "weather", "weather_water")},
                })
    return coefficients, predictions


def score(prediction_rows):
    output = []
    for case, outcome, regime in sorted({(r["case"], r["outcome"], r["regime"]) for r in prediction_rows}):
        rows = [r for r in prediction_rows if (r["case"], r["outcome"], r["regime"]) == (case, outcome, regime)]
        if len(rows) != len({(r["station"], r["year"]) for r in rows}):
            raise ValueError("Duplicate validation rows")
        sites = np.array([row["station"] for row in rows])
        record = {"case": case, "outcome": outcome, "regime": regime, "n_test": len(rows), "n_sites": len(set(sites))}
        for model in ("reference", "weather", "weather_water"):
            errors = np.array([row[model] - row["observed"] for row in rows])
            record[f"{model}_pooled_rmse_days"] = float(np.sqrt(np.mean(errors**2)))
            group_mse = [np.mean(errors[sites == site] ** 2) for site in np.unique(sites)]
            record[f"{model}_equal_station_rmse_days"] = float(np.sqrt(np.mean(group_mse)))
        record["rmse_gain_from_water_days"] = record["weather_pooled_rmse_days"] - record["weather_water_pooled_rmse_days"]
        output.append(record)
    return output


def write_csv(path, records):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=root)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if not output.is_relative_to(root):
        parser.error("Output must be under Processing/FreezeUp")
    output.mkdir(parents=True, exist_ok=True)
    paths = [output / name for name in ("freeze_up_coefficients.csv", "freeze_up_holdout_predictions.csv", "freeze_up_scores.csv", "freeze_up_evaluation_checks.json")]
    if any(path.exists() for path in paths):
        raise FileExistsError("Specify a new output directory to preserve existing results")
    prepanel, atmosphere = root / "zhao_freeze_up_pairs.csv", root / "zhao_autumn_weather.csv"
    hashes = {path: sha256(path) for path in (prepanel, atmosphere)}
    screen, source = read(prepanel), read(atmosphere)
    weather = {(r["station"], int(r["year"])): r for r in source}
    if len(source) != len(weather):
        raise ValueError("Repeated weather keys")
    estimates, predictions = [], []
    protocols = sorted({row["protocol"] for row in screen})
    for case in CASES:
        for protocol in protocols:
            sample = data_for_case(screen, weather, case, protocol)
            regimes = ()
            if protocol == PRIMARY:
                regimes = ("forward_known_station", "unseen_station") if case == "shallow_10cm" else ("forward_known_station",)
            for target in TARGETS:
                summary, rows = analyze(sample, case, target, regimes)
                estimates.append({"protocol": protocol, **summary})
                predictions.extend(rows)
    scores = score(predictions)
    if any(sha256(path) != value for path, value in hashes.items()):
        raise RuntimeError("Read-only input changed during evaluation")
    for path, rows in zip(paths, (estimates, predictions, scores)):
        write_csv(path, rows)
    checks = {"source_sha256": {str(path): value for path, value in hashes.items()}, "main_protocol": PRIMARY,
              "prediction_rows": len(predictions), "score_rows": len(scores), "coefficient_rows": len(estimates),
              "year_only_forward_begins": FIRST_TEST_YEAR, "min_prior_site_years": 2}
    with paths[-1].open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
