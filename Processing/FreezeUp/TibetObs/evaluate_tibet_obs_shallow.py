"""Evaluate transfer of the Zhao 10 cm freeze-up models to the Tibet-Obs network."""

import argparse
import json
import os
import runpy
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


BANDS = ("band_0p2_run_7", "band_1p0_run_7")
WINDOWS = {"son_retro": ("son_air_temp_c", "son_precip_mm"), "aug_antecedent": ("aug_air_temp_c", "aug_precip_mm")}
SUBNETWORKS = ("Ali", "Maqu", "Naqu", "Shiquanhe")
MODELS = ("reference", "weather", "weather_water")


def station_year(row):
    return row["network"], row["station"], int(row["year"])


def paired_data(soil, weather_rows, cell_rows, targets, windows=WINDOWS):
    weather = {station_year(row): row for row in weather_rows}
    cells = {(row["network"], row["station"]): row for row in cell_rows}
    if len(weather) != len(weather_rows) or len(cells) != len(cell_rows):
        raise ValueError("Duplicate weather or TPMFD cell metadata keys")
    by_band = {band: {} for band in BANDS}
    screened = {band: Counter() for band in BANDS}
    seen = set()
    for row in soil:
        band = row["protocol"]
        if int(row["depth_cm"]) != 10 or band not in BANDS:
            continue
        key = station_year(row)
        if (band, key) in seen:
            raise ValueError(f"Duplicate soil row {band}, {key}")
        seen.add((band, key))
        if key not in weather or key[:2] not in cells:
            raise ValueError(f"Missing station weather or grid metadata for {key}")
        region = cells[key[:2]]["subnetwork"]
        if region not in SUBNETWORKS:
            raise ValueError(f"Unknown subnetwork {region}")
        screened[band][region] += 1
        if row["matched_jja"] == "True":
            if row["temperature_status"] != "observed_transition":
                raise ValueError(f"Eligible row has no observed temperature transition: {key}")
            by_band[band][key] = row
        elif row["matched_jja"] != "False":
            raise ValueError(f"Unrecognized JJA eligibility flag: {key}")

    keys = sorted(set.intersection(*(set(rows) for rows in by_band.values())))
    if not keys:
        raise ValueError("No common 10 cm station-years across the two temperature bands")
    sites = np.array([f"{n}/{s}" for n, s, _ in keys])
    years = np.array([year for _, _, year in keys])
    regions = np.array([cells[key[:2]]["subnetwork"] for key in keys])
    climate_cells = np.array([f"{cells[key[:2]]['grid_lat_index_0b']}:{cells[key[:2]]['grid_lon_index_0b']}" for key in keys])
    weather_terms = {field: np.array([float(weather[key][field]) for key in keys])
                     for fields in windows.values() for field in fields}
    for field, values in weather_terms.items():
        if not np.isfinite(values).all() or (field.endswith("_mm") and (values < 0).any()):
            raise ValueError(f"Invalid weather values in {field}")
    data = {}
    for band, rows in by_band.items():
        water = np.array([float(rows[key]["jja_vwc_m3_m3"]) for key in keys])
        if not np.isfinite(water).all() or ((water < 0) | (water > 1)).any():
            raise ValueError(f"Invalid JJA volumetric water content: {band}")
        outcomes = {target: np.array([float(rows[key][target]) for key in keys]) for target in targets}
        for target, values in outcomes.items():
            if not np.isfinite(values).all() or (values < 0).any() or not np.equal(values, np.floor(values)).all():
                raise ValueError(f"Invalid daily endpoint in {band}: {target}")
        for window, (temperature, precipitation) in windows.items():
            data[band, window] = {"station": sites, "year": years, "vwc_m3_m3": water,
                                  "son_t_c": weather_terms[temperature], "son_p_mm": weather_terms[precipitation], **outcomes}
    if not np.array_equal(*(data[band, "son_retro"]["vwc_m3_m3"] for band in BANDS)):
        raise ValueError("JJA soil water differs between bands on the common sample")
    support = {band: {region: {"screen_rows": screened[band][region],
                               "matched_jja_rows": sum(cells[key[:2]]["subnetwork"] == region for key in by_band[band]),
                               "common_rows": int((regions == region).sum()),
                               "common_sites": len(set(sites[regions == region]))}
                       for region in SUBNETWORKS} for band in BANDS}
    return keys, sites, years, regions, climate_cells, data, support


def make_folds(sites, years, regions, climate_cells, forward_holdouts):
    for regime, groups, labels in (
        ("unseen_station", sites, sorted(set(sites))),
        ("unseen_subnetwork", regions, SUBNETWORKS),
        ("unseen_tpmfd_cell", climate_cells, sorted(set(climate_cells))),
    ):
        for label in labels:
            test = groups == label
            yield regime, str(label), ~test, test
    for label, train, test in forward_holdouts({"station": sites, "year": years}, "forward_known_station"):
        yield "forward_known_station", label, train, test


def evaluate(sample, targets, fit, forward_holdouts):
    keys, sites, years, regions, climate_cells, data, _ = sample
    predictions, assessed = [], []
    for regime, fold, train, test in make_folds(sites, years, regions, climate_cells, forward_holdouts):
        known_station = regime == "forward_known_station"
        train_sites, test_sites = set(sites[train]), set(sites[test])
        train_cells = set(climate_cells[train])
        if (train & test).any() or (not known_station and train_sites & test_sites):
            raise ValueError(f"Training rows or stations overlap test group: {regime}/{fold}")
        if regime == "unseen_subnetwork" and set(regions[train]) & set(regions[test]):
            raise ValueError(f"Held-out subnetwork leaks into training: {fold}")
        if regime == "unseen_tpmfd_cell" and train_cells & set(climate_cells[test]):
            raise ValueError(f"Held-out grid cell leaks into training: {fold}")
        if known_station and (test_sites - train_sites or years[train].max() >= years[test].min()):
            raise ValueError(f"Invalid known-station chronological split: {fold}")

        details = {"regime": regime, "fold": fold, "n_train": int(train.sum()), "n_train_sites": len(train_sites),
                   "n_test": int(test.sum()), "n_test_sites": len(test_sites),
                   "n_test_rows_sharing_training_cell": int(np.isin(climate_cells[test], list(train_cells)).sum())}
        if not train.any() or not test.any():
            assessed.append({**details, "status": "no_train_rows" if test.any() else "no_eligible_test_rows"})
            continue
        fitted = {(band, window, target): fit(terms, target, train, test, known_station)
                  for (band, window), terms in data.items() for target in targets}
        failed = ["/".join(key) for key, model in fitted.items() if model is None]
        if failed:
            assessed.append({**details, "status": "rank_deficient_shared_exclusion", "failed_model_sets": failed})
            continue
        assessed.append({**details, "status": "scored"})
        for (band, window, target), model in fitted.items():
            for j, i in enumerate(np.flatnonzero(test)):
                n, station, year = keys[i]
                estimates = {name: float(model[name][j]) for name in MODELS}
                if not all(np.isfinite(value) for value in estimates.values()):
                    raise ValueError(f"Nonfinite prediction: {regime}/{fold}/{band}/{window}/{target}")
                predictions.append({"protocol": band, "climate_window": window, "outcome": target,
                                    "regime": regime, "fold": fold, "network": n, "subnetwork": str(regions[i]),
                                    "station": station, "year": year, "tpmfd_cell": str(climate_cells[i]),
                                    "observed_days": int(data[band, window][target][i]), **estimates})
    return predictions, assessed


def summarize(predictions, by_fold):
    groups = defaultdict(list)
    columns = ("protocol", "climate_window", "outcome", "regime") + (("fold",) if by_fold else ())
    for row in predictions:
        groups[tuple(row[field] for field in columns)].append(row)
    summaries, validation_keys = [], {}
    for group, rows in sorted(groups.items()):
        sites = np.array([f"{r['network']}/{r['station']}" for r in rows])
        keys = {(site, row["year"], row["fold"]) for site, row in zip(sites, rows)}
        if len(keys) != len(rows):
            raise ValueError(f"Duplicate held-out predictions: {group}")
        if keys != validation_keys.setdefault(group[3:], keys):
            raise ValueError(f"Unequal held-out support across model comparisons: {group}")
        distinct = np.unique(sites)
        record = {**dict(zip(columns, group)), "n_test": len(rows), "n_sites": len(distinct),
                  "n_years": len({r["year"] for r in rows}), "n_folds": len({r["fold"] for r in rows}),
                  "small_test_sample": len(distinct) < 5 or len(rows) < 20}
        for model in MODELS:
            error_sq = np.array([(item[model] - item["observed_days"]) ** 2 for item in rows])
            record[f"{model}_pooled_rmse_days"] = float(np.sqrt(np.mean(error_sq)))
            record[f"{model}_equal_station_rmse_days"] = float(np.sqrt(np.mean([np.mean(error_sq[sites == s]) for s in distinct])))
        for metric in ("pooled", "equal_station"):
            record[f"water_gain_{metric}_rmse_days"] = record[f"weather_{metric}_rmse_days"] - record[f"weather_water_{metric}_rmse_days"]
        summaries.append(record)
    return summaries


def publish(out, tables, checks, write_csv):
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="shallow-transfer-", dir=out) as scratch:
        stage = Path(scratch)
        for name, rows in tables.items():
            write_csv(stage / name, rows)
        checks_name = "checks.json"
        (stage / checks_name).write_text(json.dumps(checks, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        linked = []
        try:
            for name in (*tables, checks_name):
                os.link(stage / name, out / name)
                linked.append(name)
        except OSError:
            for name in linked:
                target = out / name
                if target.exists() and os.path.samefile(target, stage / name):
                    target.unlink()
            raise


def main():
    here = Path(__file__).resolve().parent
    climate = here.parent / "TibetObsClimate" / "full_v1"
    legacy_path = here.parent / "evaluate_zhao_freezeup.py"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=here / "network_v1" / "freeze_up_pairs.csv")
    parser.add_argument("--weather", type=Path, default=climate / "tibet_obs_climate.csv")
    parser.add_argument("--weather-checks", type=Path, default=climate / "tibet_obs_climate_checks.json")
    parser.add_argument("--output-dir", type=Path, default=here / "shallow_v1")
    parser.add_argument("--include-jja", action="store_true", help="Also use June–August climate controls")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out == here or not out.is_relative_to(here):
        parser.error("Output must be a subdirectory of Processing/FreezeUp/TibetObs")
    output_names = ("holdout_predictions.csv", "scores.csv", "fold_scores.csv", "checks.json")
    if any((out / name).exists() for name in output_names):
        raise FileExistsError("Use a new output directory to preserve earlier results")

    legacy = runpy.run_path(str(legacy_path))
    read, sha256, targets = (legacy[k] for k in ("read", "sha256", "TARGETS"))
    hashes = {path: sha256(path) for path in (args.pairs, args.weather, args.weather_checks, legacy_path)}
    with args.weather_checks.open(encoding="utf-8") as handle:
        cells = json.load(handle)["station_cells"]
    windows = {**WINDOWS, "jja_antecedent": ("jja_air_temp_c", "jja_precip_mm")} if args.include_jja else WINDOWS
    sample = paired_data(read(args.pairs), read(args.weather), cells, targets, windows)
    predictions, folds = evaluate(sample, targets, legacy["fit"], legacy["holdouts"])
    if not predictions:
        raise ValueError("No adequately ranked held-out validation folds")
    tables = {"holdout_predictions.csv": predictions, "scores.csv": summarize(predictions, False),
              "fold_scores.csv": summarize(predictions, True)}
    checked = Counter((row["regime"], row["status"]) for row in folds)
    keys, sites, years, regions, native_cells, _, support = sample
    if any(sha256(path) != digest for path, digest in hashes.items()):
        raise RuntimeError("An input changed during evaluation")
    checks = {
        "depth_cm": 10, "matched_common_station_years": len(keys), "matched_common_sites": len(set(sites)),
        "matched_common_years": sorted(map(int, set(years))), "matched_common_tpmfd_cells": len(set(native_cells)),
        "support_by_protocol_subnetwork": support, "protocols": BANDS, "endpoints_in_days": targets,
        "climate_windows": windows, "vwc_percentile_or_anomaly_used": False,
        "eligibility": "10 cm, both 7-day protocols, observed transition and matched JJA soil VWC on the same station-years.",
        "meteorological_timing": "August ends before the September 1 outcome window; SON can include weather after freeze-up.",
        "model": "Zhao weighted least squares routine, total training weight one per site, nonnegative predictions; site intercepts only in forward known-site evaluation.",
        "comparison": "Each assessed fold is shared by all three models, both temperature bands, both endpoints and both climate windows.",
        "water_gain": "Weather RMSE minus weather-plus-VWC RMSE, in days. Positive is smaller error with VWC.",
        "small_test_sample_rule": "Flag fewer than 5 stations or 20 held-out station-years; descriptive only.",
        "fold_counts": [{"regime": regime, "status": status, "n_folds": count} for (regime, status), count in sorted(checked.items())],
        "folds": folds, "source_sha256": {str(path.resolve()): digest for path, digest in hashes.items()},
    }
    publish(out, tables, checks, legacy["write_csv"])
    print(f"Evaluated {len(keys)} common shallow station-years at {len(set(sites))} sites; {len(predictions)} held-out predictions.")


if __name__ == "__main__":
    main()
