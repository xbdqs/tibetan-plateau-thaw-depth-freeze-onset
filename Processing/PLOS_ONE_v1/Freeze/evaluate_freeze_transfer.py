"""Freeze-onset validation by official parent network and by geographic subnetwork."""

import argparse
import csv
from collections import Counter, defaultdict
from datetime import date, timedelta
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
PROCESSING = ROOT.parents[1]
WINDOW = "jja_antecedent"
ONSET = "cold_start_days_since_sep1"
MODEL_FEATURES = {
    "reference": (),
    "weather": ("air", "rain"),
    "weather_water": ("air", "rain", "water"),
    "weather_grid": ("air", "rain", "grid"),
    "weather_soil_temp": ("air", "rain", "soil"),
    "weather_soil_temp_water": ("air", "rain", "soil", "water"),
    "weather_soil_temp_grid": ("air", "rain", "soil", "grid"),
}
TERM_LABELS = {
    "air": "summer_air_temp_c", "rain": "summer_precip_100mm",
    "water": "observed_vwc_per_0p1_m3_m3", "soil": "observed_soil_temp_c",
    "grid": "era5_land_vwc_per_0p1_m3_m3",
}
GRID_FIELDS = {"0-7": "vwc_0_7_m3_m3", "7-28": "vwc_7_28_m3_m3"}


def load_daily(path, wanted=None):
    """Read valid simultaneous positive-temperature VWC at 10 cm."""
    series = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            key = row["network"], row["station"], int(row["day"][:4])
            if (row["depth_cm"] != "10" or row["day"][5:7] not in {"06", "07", "08"}
                    or (wanted is not None and key not in wanted)):
                continue
            if not row["paired_st_c"] or not row["paired_sm_vwc"] or float(row["paired_st_c"]) <= 0:
                continue
            day = row["day"]
            if day in series[key]:
                raise ValueError(f"Duplicated observation on {key}/{day}")
            series[key][day] = float(row["paired_st_c"]), float(row["paired_sm_vwc"])
    return series


def load_grid(path, keys, subnetwork):
    """Check and average daily ERA5-Land cells for each matched JJA site-year."""
    series = defaultdict(dict)
    site_cells = {}
    wanted = set(keys)
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            key = row["network"], row["station"], int(row["year"])
            if key not in wanted:
                continue
            if row["subnetwork"] != subnetwork[key[:2]]:
                raise ValueError(f"Unexpected geographical subnetwork for {key}")
            cell = float(row["grid_lat"]), float(row["grid_lon"])
            if site_cells.setdefault(key[:2], cell) != cell:
                raise ValueError(f"The grid cell changed between dates for {key[:2]}")
            day = row["date"]
            values = {layer: float(row[field]) for layer, field in GRID_FIELDS.items()}
            if day in series[key] or not all(0 <= v <= 1 for v in values.values()):
                raise ValueError(f"Invalid or repeated grid moisture for {key}/{day}")
            series[key][day] = values
    for key in keys:
        date1 = date(key[2], 6, 1)
        expected = {(date1 + timedelta(days=i)).isoformat() for i in range(92)}
        if set(series[key]) != expected:
            raise ValueError(f"Incomplete full JJA grid calendar for {key}")
    return series, site_cells


def diagnostics(predictions, outcome, design, beta, weight, train, terms, metadata):
    """Conditional WLS diagnostics on training rows, with no causal interpretation."""
    weighted_x = design[train] * weight[:, None]
    y = outcome[train]
    weighted_error = (y - predictions) * weight
    rss = float(np.dot(weighted_error, weighted_error))
    centered_y = (y - np.average(y, weights=weight**2)) * weight
    tss = float(np.dot(centered_y, centered_y))
    df = int(train.sum()) - len(beta)
    var = rss / df
    correlation_matrix = np.linalg.pinv(weighted_x.T @ weighted_x)
    standard_error = np.sqrt(np.maximum(np.diag(correlation_matrix) * var, 0))
    radius = t.ppf(0.975, df) * standard_error
    statistic = np.divide(beta, standard_error, out=np.full_like(beta, np.nan), where=standard_error > 0)
    fit = {"df_resid": df, "condition_number": float(np.linalg.cond(weighted_x)),
           "training_r2_weighted": 1 - rss / tss if tss else None,
           "training_residual_rmse_weighted_days": float(np.sqrt(rss / np.sum(weight**2)))}
    return [
        {**metadata, **fit, "term": name, "coefficient": float(b), "model_based_se": float(se),
         "model_based_t_p": float(p) if np.isfinite(p) else None,
         "model_based_ci95_low": float(b - r), "model_based_ci95_high": float(b + r)}
        for name, b, se, r, p in zip(terms, beta, standard_error, radius, t.sf(np.abs(statistic), df) * 2)
    ]


def fit_models(sites, features, outcome, train, test, meta):
    counts = Counter(sites[train])
    weight = np.sqrt([1.0 / counts[site] for site in sites[train]])
    estimates, coefficients = {}, []
    for model, terms in MODEL_FEATURES.items():
        if any(term not in features for term in terms):
            continue
        design = np.column_stack((np.ones(len(sites)), *(features[term] for term in terms)))
        beta, _, rank, _ = np.linalg.lstsq(design[train] * weight[:, None], outcome[train] * weight, rcond=None)
        if rank != design.shape[1] or train.sum() <= rank:
            raise ValueError(f"Rank deficient or nonpositive residual df: {meta}/{model}")
        estimates[model] = np.maximum(0, design[test] @ beta)
        coefficients.extend(diagnostics(design[train] @ beta, outcome, design, beta, weight, train,
                                       ["intercept", *(TERM_LABELS[k] for k in terms)], {**meta, "model": model}))
    return estimates, coefficients


def make_evaluations(sample, bands, targets, scopes, base_features, alternative_features, reference):
    keys, sites, _, regions, cells, data, _ = sample
    parent = np.array([k[0] for k in keys])
    predictions, coefficients, fold_checks = [], [], []
    for design_name, model_mask, layer, inputs in scopes:
        for regime, holdout in (("unseen_subnetwork", regions), ("unseen_parent_network", parent)):
            for fold in sorted(set(holdout[model_mask])):
                train = (holdout != fold) & model_mask
                test = (holdout == fold) & model_mask
                if set(sites[train]) & set(sites[test]):
                    raise ValueError(f"Overlapping train/test station: {regime}/{fold}")
                overlap = set(cells[train]) & set(cells[test])
                fold_info = {"n_train": int(train.sum()), "n_train_sites": len(set(sites[train])),
                             "n_test": int(test.sum()), "n_test_sites": len(set(sites[test])),
                             "n_shared_tpmfd_cells": len(overlap)}
                metadata = {"design": design_name, "layer": layer, "regime": regime, "fold": str(fold)}
                fold_checks.append({**metadata, **fold_info})
                for band in bands:
                    feature_values = inputs if inputs is not None else base_features[band]
                    for target in targets:
                        outcome = data[band, WINDOW][target]
                        fit_metadata = {**metadata, "protocol": band, "outcome": target, **fold_info}
                        estimates, regression = fit_models(sites, feature_values, outcome, train, test, fit_metadata)
                        coefficients.extend(regression)
                        for j, i in enumerate(np.flatnonzero(test)):
                            n, s, yr = keys[i]
                            row = {**fit_metadata, "network": n, "subnetwork": str(regions[i]),
                                   "station": s, "year": yr, "observed_days": int(outcome[i])}
                            is_reference = design_name == "jja_common" and regime == "unseen_subnetwork"
                            if is_reference:
                                old = reference[band, target, n, s, yr]
                                if row["observed_days"] != int(old["observed_days"]):
                                    raise ValueError("The freeze date altered relative to Submission v1")
                                np.testing.assert_allclose(
                                    [pred[j] for name, pred in estimates.items() if name in old],
                                    [float(old[name]) for name in estimates if name in old], atol=1e-9, rtol=0)
                            for model, pred in estimates.items():
                                predictions.append({**row, "model": model, "prediction_days": float(pred[j])})
    return predictions, coefficients, fold_checks


def score_predictions(predictions):
    model_scores = defaultdict(list)
    for row in predictions:
        key = tuple(row[k] for k in ("design", "layer", "regime", "protocol", "outcome", "model"))
        model_scores[key].append(row)
    scores, index = [], {}
    for key, rows in sorted(model_scores.items()):
        metadata = dict(zip(("design", "layer", "regime", "protocol", "outcome", "model"), key))
        folds = sorted({r["fold"] for r in rows})
        subsets = [("all", "all", rows)] + [
            ("fold", f, [r for r in rows if r["fold"] == f]) for f in folds
        ]
        if len(folds) > 1:
            subsets.extend(("omit_from_scoring", f, [r for r in rows if r["fold"] != f]) for f in folds)
        for scope, group, subset in subsets:
            by_site, by_fold = defaultdict(list), defaultdict(set)
            errors = []
            for row in subset:
                key_site = row["network"], row["station"]
                error = row["prediction_days"] - row["observed_days"]
                errors.append(error)
                by_site[key_site].append(error**2)
                by_fold[row["fold"]].add(key_site)
            n = len(subset)
            if n != len({(r["network"], r["station"], r["year"]) for r in subset}):
                raise ValueError("A target occurs more than once per validation")
            site_mse = {site: np.mean(values) for site, values in by_site.items()}
            fold_mse = [np.mean([site_mse[s] for s in fold_sites]) for fold_sites in by_fold.values()]
            result = {**metadata, "scope": scope, "group": group, "n_station_years": n,
                      "n_sites": len(site_mse), "n_folds": len(by_fold),
                      "pooled_rmse_days": float(np.sqrt(np.mean(np.square(errors)))),
                      "equal_site_rmse_days": float(np.sqrt(np.mean(list(site_mse.values())))),
                      "equal_fold_rmse_days": float(np.sqrt(np.mean(fold_mse))),
                      "pooled_mae_days": float(np.mean(np.abs(errors))), "pooled_bias_days": float(np.mean(errors))}
            scores.append(result)
            index[key[:-1] + (scope, group, metadata["model"])] = result
    contrasts = []
    for row in scores:
        pairs = {"weather_water": "weather", "weather_soil_temp_water": "weather_soil_temp",
                 "weather_grid": "weather", "weather_soil_temp_grid": "weather_soil_temp"}
        if row["model"] not in pairs:
            continue
        base = pairs[row["model"]]
        fields = ("design", "layer", "regime", "protocol", "outcome", "scope", "group")
        reference = index[tuple(row[k] for k in fields) + (base,)]
        if row["n_station_years"] != reference["n_station_years"]:
            raise ValueError("Comparison changed the test sample")
        contrasts.append({
            **{k: row[k] for k in fields}, "n_station_years": row["n_station_years"],
            "n_sites": row["n_sites"], "base": base, "with_water": row["model"],
            **{f"{w}_rmse_reduction_days": reference[f"{w}_rmse_days"] - row[f"{w}_rmse_days"]
               for w in ("pooled", "equal_site", "equal_fold")},
        })
    return scores, contrasts


def data_screen(pairs, bands, cells, cohort):
    by_group = defaultdict(Counter)
    rows_10 = [r for r in pairs if r["depth_cm"] == "10" and r["protocol"] in bands]
    for row in rows_10:
        key = row["network"], row["station"], int(row["year"])
        metadata = cells[key[:2]]
        status = row["temperature_status"]
        water = bool(row["jja_vwc_m3_m3"])
        for geo in ("all", metadata["subnetwork"]):
            counts = by_group[row["protocol"], geo]
            counts["candidates"] += 1
            counts["matching_water_available"] += water
            counts[f"thermal_status_{status}"] += 1
            counts[f"water_eligible_thermal_status_{status}"] += water
            counts["event_with_water"] += row["matched_jja"] == "True"
            counts["event_without_water"] += status == "observed_transition" and not water
            counts["common_cohort"] += key in cohort
    fields = sorted({k for counts in by_group.values() for k in counts})
    output = [{"protocol": p, "region": geo, **{f: counts[f] for f in fields}}
              for (p, geo), counts in sorted(by_group.items())]
    return output


def load_elevation(path):
    """Read public station elevations derived from the source metadata workbook."""
    with path.open(encoding="utf-8", newline="") as source:
        return {(row["network"], row["station"]): float(row["station_elevation_m"])
                for row in csv.DictReader(source)}


def summarize_region(sample, bands, ground, elevation):
    keys, sites, _, regions, _, data, _ = sample
    station_elevation = np.array([elevation.get((n, s.casefold()), np.nan) for n, s, _ in keys])
    groups = []
    for region in sorted(set(regions)):
        mask = regions == region
        _, first_indices = np.unique(sites[mask], return_index=True)
        for band in bands:
            values = data[band, WINDOW]
            series = {"station_elevation_m": station_elevation[mask][first_indices],
                      "jja_air_temperature_c": values["son_t_c"][mask], "jja_precip_mm": values["son_p_mm"][mask],
                      "jja_soil_temperature_c": ground[mask], "jja_vwc_m3_m3": values["vwc_m3_m3"][mask],
                      "freeze_onset_days_since_sep1": values[ONSET][mask]}
            for field, original_values in series.items():
                metric = original_values[np.isfinite(original_values)]
                quantiles = np.quantile(metric, [.25, .5, .75]) if len(metric) else [None] * 3
                groups.append({"subnetwork": str(region), "protocol": band, "metric": field, "n": len(metric),
                               "n_missing": len(original_values) - len(metric), "median": quantiles[1],
                               "q25": quantiles[0], "q75": quantiles[2]})
    return groups


def summer_averages(series, keys, pairs):
    ground, August_ground, August_water = [], [], []
    selected = {(r["network"], r["station"], int(r["year"])): r for r in pairs
                if r["depth_cm"] == "10" and r["protocol"] == "band_0p2_run_7"}
    for k in keys:
        row = selected[k]
        dates = series[k]
        if len(dates) != int(row["jja_paired_days"]) or len(dates) < 69:
            raise ValueError(f"JJA day count changed for {k}")
        ground.append(np.mean([v[0] for v in dates.values()]))
        np.testing.assert_allclose(np.mean([v[1] for v in dates.values()]), float(row["jja_vwc_m3_m3"]), atol=1e-12, rtol=0)
        august = [value for day, value in dates.items() if day[5:7] == "08"]
        if len(august) != int(row["august_paired_days"]):
            raise ValueError(f"August day count changed for {k}")
        if row["august_vwc_m3_m3"]:
            August_ground.append(np.mean([v[0] for v in august]))
            August_water.append(float(row["august_vwc_m3_m3"]))
            np.testing.assert_allclose(np.mean([v[1] for v in august]), August_water[-1], atol=1e-12, rtol=0)
        else:
            August_ground.append(np.nan)
            August_water.append(np.nan)
    return np.array(ground), np.array(August_ground), np.array(August_water)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "observed")
    parser.add_argument("--era5-daily", type=Path, default=None)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if not out.is_relative_to(ROOT) or out == ROOT or out.exists():
        parser.error("Select a new output directory below Freeze")
    freeze = PROCESSING / "FreezeUp"
    shallow_path = freeze / "TibetObs/evaluate_tibet_obs_shallow.py"
    legacy_path = freeze / "evaluate_zhao_freezeup.py"
    previous_path = PROCESSING / "Submission_v1/FreezeRobustness/results/heldout_predictions.csv"
    pairs_path = freeze / "TibetObs/network_v1/freeze_up_pairs.csv"
    daily_path = freeze / "TibetObs/network_v1/daily_layer_qc.csv"
    screen_path = freeze / "TibetObs/network_v1/checks.json"
    climate = freeze / "TibetObsClimate/jja_v1"
    climate_path = climate / "tibet_obs_climate.csv"
    metadata_path = climate / "tibet_obs_climate_checks.json"
    archive = freeze / "TibetObs/network_v1/station_elevation.csv"
    legacy = runpy.run_path(str(legacy_path))
    shallow = runpy.run_path(str(shallow_path))
    read, sha256 = legacy["read"], legacy["sha256"]
    inputs = (shallow_path, legacy_path, previous_path, pairs_path, daily_path, screen_path,
              climate_path, metadata_path, archive)
    if args.era5_daily:
        inputs += (args.era5_daily.resolve(),)
    fingerprints = {p: sha256(p) for p in inputs}
    pairs, weather, meta = read(pairs_path), read(climate_path), json.loads(metadata_path.read_text(encoding="utf-8"))
    windows = {**shallow["WINDOWS"], WINDOW: ("jja_air_temp_c", "jja_precip_mm")}
    bands, targets = shallow["BANDS"], legacy["TARGETS"]
    sample = shallow["paired_data"](pairs, weather, meta["station_cells"], targets, windows)
    keys, sites, _, _, _, data, _ = sample
    if len(keys) != 148 or len(set(sites)) != 46:
        raise ValueError("The original 148 station-years/46 sites have changed")
    reference = {(r["protocol"], r["outcome"], r["network"], r["station"], int(r["year"])): r
                 for r in read(previous_path) if r["regime"] == "unseen_subnetwork"}
    if {k[2:] for k in reference} != set(keys):
        raise ValueError("The exact prior test cohort has changed")
    daily = load_daily(daily_path, set(keys))
    ground, aug_ground, aug_water = summer_averages(daily, keys, pairs)
    base_features = {
        band: {"air": data[band, WINDOW]["son_t_c"], "rain": data[band, WINDOW]["son_p_mm"] / 100,
               "water": data[band, WINDOW]["vwc_m3_m3"] * 10, "soil": ground}
        for band in bands
    }
    August_features = {"air": data[bands[0], "aug_antecedent"]["son_t_c"],
                       "rain": data[bands[0], "aug_antecedent"]["son_p_mm"] / 100,
                       "water": aug_water * 10, "soil": aug_ground}
    all_rows = np.ones(len(keys), dtype=bool)
    aug_rows = np.isfinite(aug_ground) & np.isfinite(aug_water)
    scopes = [("jja_common", all_rows, "", None),
              ("jja_on_august_subset", aug_rows, "", None),
              ("august_on_august_subset", aug_rows, "", August_features)]
    cells = {(r["network"], r["station"]): r for r in meta["station_cells"]}
    if args.era5_daily:
        grid_rows, _ = load_grid(args.era5_daily, keys, {k: v["subnetwork"] for k, v in cells.items()})
        for layer in GRID_FIELDS:
            grid = np.array([np.mean([v[layer] for v in grid_rows[k].values()]) for k in keys])
            scopes.append(("jja_grid_comparison", all_rows, layer, {**base_features[bands[0]], "grid": grid * 10}))
    predictions, coeff, fold_checks = make_evaluations(sample, bands, targets, scopes, base_features, None, reference)
    scores, contrasts = score_predictions(predictions)
    screening = data_screen(pairs, bands, cells, set(keys))
    regions = summarize_region(sample, bands, ground, load_elevation(archive))
    screen = json.loads(screen_path.read_text(encoding="utf-8"))
    checks = {
        "inputs_sha256": {str(p): value for p, value in fingerprints.items()},
        "freeze_cohort": {"station_years": len(keys), "sites": len(set(sites)),
                          "year_min": min(y for _, _, y in keys), "year_max": max(y for _, _, y in keys),
                          "candidate_station_years_per_protocol": screening[0]["candidates"] if screening[0]["region"] == "all" else
                          next(r["candidates"] for r in screening if r["region"] == "all")},
        "source_workbooks": screen["network_station_workbook_counts"],
        "augment": {"common_jja_and_august_rows": int(aug_rows.sum()), "sites": len(set(sites[aug_rows])),
                    "minimum_august_observed_thawed_days": 24, "latest_predictor_day": "August 31"},
        "groups": {"parent": ["Maqu", "Naqu", "Ngari"], "subnetworks": ["Ali", "Maqu", "Naqu", "Shiquanhe"]},
        "weighting": "Total training weight one per site, geographic held-out fits use a shared intercept. RMSE is pooled, site-equal, or holdout-group equal after first assigning sites equal weight within groups.",
        "conditional_wls_diagnostics": "Reported training coefficient uncertainties use the conventional WLS independent-error covariance; residual dependence and overlap across folds make them descriptive only. No statistical tests select predictors or establish cross-site transfer.",
        "selection": "Candidate rows require at least one recorded autumn ST or summer positive-ST paired VWC day. Complete no-run seasons are different from no-run seasons with missing temperature. One sensor-replacement season was flagged by source QC.",
        "grid": "ERA5-Land model covariates use full-day JJA layer means, unaided by observed water values or the positive-temperature date mask." if args.era5_daily else "Not included in this run.",
        "verification": "Original test outcome rows, all four subnetwork splits and matching v1 estimates independently reproduced.",
    }
    if any(sha256(p) != value for p, value in fingerprints.items()):
        raise RuntimeError("A source-file hash changed during validation")
    shallow["publish"](out, {
        "predictions.csv": predictions, "scores.csv": scores, "water_contrasts.csv": contrasts,
        "fold_counts.csv": fold_checks, "regression_diagnostics.csv": coeff, "sample_screening.csv": screening,
        "regional_environment.csv": regions,
    }, checks, legacy["write_csv"])
    print(f"Published {len(predictions)} held-out prediction rows for {len(keys)} common station-years in {out}")
    print(f"August common subset: {int(aug_rows.sum())} station-years across {len(set(sites[aug_rows]))} stations")


if __name__ == "__main__":
    main()
