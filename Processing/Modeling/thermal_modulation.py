"""Compare lagged-ground-temperature and monsoon-precipitation ALT models."""

import argparse
import csv
import hashlib
import json
import os
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

import numpy as np


FIRST_TEST_YEAR = 2012
LAST_TEST_YEAR = 2020
N_BLOCKS = 5
BOOTSTRAP_DRAWS = 4000
SEED = 20261203
MONSOON_TOTAL = "precip_monsoon_jun_aug_lag0_3_total_mm"
PT10 = "ground_temp_10m_c"
SPECS = (
    ("TPMFD_PT10", PT10, "TPMFD", False, None),
    ("TPMFD_PT10_on_TTOP_sites", PT10, "TPMFD", True, None),
    ("TPMFD_TTOP", "ttop_c", "TPMFD", True, None),
    ("TPMFD_PT10_without_TG2", PT10, "TPMFD", False, "TG2"),
    ("GPCC_PT10", PT10, "GPCC", False, None),
)
MODEL_NAMES = ("backbone", "ground_temp", "additive", "interaction")


def fingerprint(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def station_year_rows(path):
    rows = read_csv(path)
    indexed = {(row["site"], int(row["year"])): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate station-year key in {path}")
    return indexed


def annual_air_temperature(path):
    months = defaultdict(dict)
    for row in read_csv(path):
        key = row["Site"], int(row["Year"])
        month = int(row["Month"])
        if month in months[key]:
            raise ValueError(f"Duplicate month for {key}")
        months[key][month] = float(row["Ta_C"])
    if any(set(values) != set(range(1, 13)) for values in months.values()):
        raise ValueError("A TPMFD annual mean lacks one or more months")
    return {key: fmean(values.values()) for key, values in months.items()}


def spatial_blocks(panel, gpcc):
    stations = {}
    for (site, year), row in panel.items():
        alternate = gpcc[site, year]
        station = (
            int(row["climate_grid_lat_index_0b"]),
            int(row["climate_grid_lon_index_0b"]),
            float(alternate["gpcc_grid_latitude_deg_n"]),
            float(alternate["gpcc_grid_longitude_deg_e"]),
        )
        if stations.setdefault(site, station) != station:
            raise ValueError(f"Climate grid mapping changes over time for {site}")

    latitudes = sorted({values[2] for values in stations.values()})
    tpmfd_latitudes = defaultdict(set)
    for i, j, gpcc_lat, _ in stations.values():
        tpmfd_latitudes[i, j].add(gpcc_lat)
    cuts = [(a + b) / 2 for a, b in zip(latitudes, latitudes[1:])]
    safe_cuts = [
        cut for cut in cuts
        if all(not min(shared) < cut < max(shared) for shared in tpmfd_latitudes.values())
    ]
    if len(safe_cuts) < N_BLOCKS - 1:
        raise ValueError("Not enough latitude boundaries to keep both products' cells together")
    options = list(combinations(safe_cuts, N_BLOCKS - 1))
    station_latitudes = [values[2] for values in stations.values()]

    def imbalance(boundaries):
        groups = np.searchsorted(boundaries, station_latitudes)
        return np.sum(np.bincount(groups, minlength=N_BLOCKS) ** 2)

    boundaries = min(options, key=imbalance)
    groups = {site: int(block) for site, block in zip(stations, np.searchsorted(boundaries, station_latitudes))}
    assignment = []
    for site, (i, j, lat, lon) in sorted(stations.items()):
        assignment.append({
            "site": site,
            "spatial_block": groups[site] + 1,
            "tpmfd_lat_index_0b": i,
            "tpmfd_lon_index_0b": j,
            "gpcc_grid_latitude_deg_n": lat,
            "gpcc_grid_longitude_deg_e": lon,
        })
    for cell_slice in (slice(0, 2), slice(2, 4)):
        cell_groups = defaultdict(set)
        for site, cell in stations.items():
            cell_groups[cell[cell_slice]].add(groups[site])
        if any(len(blocks) != 1 for blocks in cell_groups.values()):
            raise ValueError("A climate cell spans multiple spatial blocks")
    return groups, boundaries, assignment


def design_inputs(spec, panel, gpcc, air, groups):
    _, thermal_field, precipitation_source, require_ttop, exclude_site = spec
    records = []
    for (site, year), current in sorted(panel.items()):
        if not current["previous_year_alt_m"] or site == exclude_site:
            continue
        previous = panel[site, year - 1]
        if require_ttop and not previous["ttop_c"]:
            continue
        if float(previous["alt_m"]) != float(current["previous_year_alt_m"]):
            raise ValueError(f"Previous ALT mismatch at {site}, {year}")
        precipitation = current if precipitation_source == "TPMFD" else gpcc[site, year]
        records.append({
            "site": site,
            "year": year,
            "block": groups[site],
            "alt": float(current["alt_m"]),
            "previous_alt": float(previous["alt_m"]),
            "ground_temperature": float(previous[thermal_field]),
            "monsoon_precipitation": float(precipitation[MONSOON_TOTAL]) / 4,
        })
    values = {field: np.array([row[field] for row in records]) for field in records[0]}
    values["air_lags"] = np.array([
        [air[row["site"], row["year"] - lag] for lag in range(16)] for row in records
    ])
    if (not np.isfinite(values["air_lags"]).all()
            or any(not np.isfinite(values[field]).all() for field in ("alt", "previous_alt", "ground_temperature", "monsoon_precipitation"))
            or np.any(values["monsoon_precipitation"] < 0)):
        raise ValueError(f"Invalid numeric input for model {spec[0]}")
    return values


def train_scale(values, train):
    means, scales = values[train].mean(axis=0), values[train].std(axis=0)
    if np.any(scales == 0):
        raise ValueError("A continuous predictor is constant in the training sample")
    return (values - means) / scales, means, scales


def fit_ols(design, train, target):
    coefficients, _, rank, _ = np.linalg.lstsq(design[train], target, rcond=None)
    if rank != design.shape[1]:
        raise ValueError("Rank-deficient design in a training fold")
    return coefficients


def fit_fold(data, train, test, site_effects):
    outcome = data["alt"][train]
    time = data["year"] - 2002
    continuous, _, _ = train_scale(np.column_stack((time, time**2, data["previous_alt"])), train)
    air, _, _ = train_scale(data["air_lags"], train)
    if site_effects:
        identifiers = np.unique(data["site"][train])
        effects = (data["site"][:, None] == identifiers).astype(float)
        if not np.all(effects[test].sum(axis=1) == 1):
            raise ValueError("Unknown site in the known-site fixed-effect test")
    else:
        if set(data["site"][test]) & set(data["site"][train]):
            raise ValueError("Held-out spatial site appears in training")
        effects = np.ones(len(time))

    fixed_design = np.column_stack((effects, continuous))
    best = None
    for lag, temperature in enumerate(air.T):
        design = np.column_stack((fixed_design, temperature))
        coefficients = fit_ols(design, train, outcome)
        residuals = outcome - design[train] @ coefficients
        bic = len(outcome) * np.log(np.mean(residuals**2)) + len(coefficients) * np.log(len(outcome))
        if best is None or bic < best[0]:
            best = bic, lag, design, coefficients
    _, lag, backbone, baseline_coefficients = best

    state_columns = np.column_stack((data["ground_temperature"], data["monsoon_precipitation"]))
    states, means, scales = train_scale(state_columns, train)
    ground, precipitation = states.T
    ground_design = np.column_stack((backbone, ground))
    additive_design = np.column_stack((ground_design, precipitation))
    interaction_design = np.column_stack((additive_design, ground * precipitation))
    designs = (backbone, ground_design, additive_design, interaction_design)
    coefficients = [baseline_coefficients, *(fit_ols(x, train, outcome) for x in designs[1:])]
    predictions = np.column_stack([x[test] @ coefficient for x, coefficient in zip(designs, coefficients)])
    ground_min, ground_max = state_columns[train, 0].min(), state_columns[train, 0].max()
    precip_min, precip_max = state_columns[train, 1].min(), state_columns[train, 1].max()
    minimum, maximum = np.array([ground_min, precip_min]), np.array([ground_max, precip_max])
    outside = (state_columns[test] < minimum) | (state_columns[test] > maximum)
    slopes = coefficients[-1]
    # Convert m ALT to mm ALT and express the precipitation contrast per 100 mm.
    physical_interaction = slopes[-1] * 100_000 / (scales[0] * scales[1])
    supported_states = np.quantile(state_columns[train, 0], [0.25, 0.75])
    p_slopes = slopes[-2] * 100_000 / scales[1] + physical_interaction * (supported_states - means[0])
    diagnostics = {
        "selected_air_temperature_lag_years": lag,
        "interaction_mm_alt_per_100mm_precip_per_c": physical_interaction,
        "training_ground_temp_q25_c": supported_states[0],
        "training_ground_temp_q75_c": supported_states[1],
        "precip_slope_at_ground_q25_mm_alt_per_100mm": p_slopes[0],
        "precip_slope_at_ground_q75_mm_alt_per_100mm": p_slopes[1],
    }
    return predictions, outside, diagnostics


def evaluate(data, analysis, regime):
    known_sites = regime == "rolling_known_sites"
    heldout = (None,) if known_sites else range(N_BLOCKS)
    prediction_rows, fold_rows = [], []
    for year in range(FIRST_TEST_YEAR, LAST_TEST_YEAR + 1):
        for block in heldout:
            train, test = data["year"] < year, data["year"] == year
            if block is not None:
                train &= data["block"] != block
                test &= data["block"] == block
            predictions, outside, diagnostics = fit_fold(data, train, test, known_sites)
            errors = predictions - data["alt"][test, None]
            rmse = np.sqrt(np.mean(errors**2, axis=0))
            fold = {
                "analysis": analysis,
                "validation": regime,
                "test_year": year,
                "heldout_spatial_block": "" if block is None else block + 1,
                "n_train": int(train.sum()),
                "n_test": int(test.sum()),
                **diagnostics,
                "ground_temp_outside_training_range_n": int(outside[:, 0].sum()),
                "precip_outside_training_range_n": int(outside[:, 1].sum()),
                **{f"rmse_{name}_m": error for name, error in zip(MODEL_NAMES, rmse)},
                "interaction_rmse_gain_mm": (rmse[2] - rmse[3]) * 1000,
            }
            fold_rows.append(fold)
            for idx, predicted in zip(np.flatnonzero(test), predictions):
                prediction_rows.append({
                    "analysis": analysis,
                    "validation": regime,
                    "site": data["site"][idx],
                    "year": year,
                    "spatial_block": int(data["block"][idx]) + 1,
                    "observed_alt_m": data["alt"][idx],
                    "previous_ground_temperature_c": data["ground_temperature"][idx],
                    "mean_monsoon_precipitation_mm": data["monsoon_precipitation"][idx],
                    **{f"predicted_{name}_m": estimate for name, estimate in zip(MODEL_NAMES, predicted)},
                })
    keys = {(row["site"], row["year"]) for row in prediction_rows}
    if len(keys) != len(prediction_rows) or len(keys) != np.count_nonzero(data["year"] >= FIRST_TEST_YEAR):
        raise ValueError(f"Incomplete or repeated holdout predictions for {analysis}, {regime}")
    return prediction_rows, fold_rows


def error_metrics(predictions, folds):
    errors = np.array([
        [row[f"predicted_{name}_m"] - row["observed_alt_m"] for name in MODEL_NAMES]
        for row in predictions
    ])
    rmse = np.sqrt(np.mean(errors**2, axis=0))
    mae = np.mean(np.abs(errors), axis=0)
    blocks = np.array([row["spatial_block"] - 1 for row in predictions])
    years = np.array([row["year"] for row in predictions])
    time_blocks = (years - FIRST_TEST_YEAR) // 3
    n_periods = len(np.unique(time_blocks))
    repeated = np.random.default_rng(SEED)
    space_weights = repeated.multinomial(N_BLOCKS, np.full(N_BLOCKS, 1 / N_BLOCKS), size=BOOTSTRAP_DRAWS)
    time_weights = repeated.multinomial(n_periods, np.full(n_periods, 1 / n_periods), size=BOOTSTRAP_DRAWS)
    weights = space_weights[:, blocks] * time_weights[:, time_blocks]
    sampled = np.sqrt((weights @ errors[:, 2:]**2) / weights.sum(axis=1)[:, None])
    lower, upper = np.quantile((sampled[:, 0] - sampled[:, 1]) * 1000, [0.025, 0.975])
    coefficients = np.array([row["interaction_mm_alt_per_100mm_precip_per_c"] for row in folds])
    return {
        "analysis": predictions[0]["analysis"],
        "validation": predictions[0]["validation"],
        "n_sites": len({row["site"] for row in predictions}),
        "n_heldout": len(predictions),
        "n_folds": len(folds),
        **{f"rmse_{name}_m": loss for name, loss in zip(MODEL_NAMES, rmse)},
        **{f"mae_{name}_m": loss for name, loss in zip(MODEL_NAMES, mae)},
        "ground_temp_rmse_gain_mm": (rmse[0] - rmse[1]) * 1000,
        "precip_rmse_gain_mm": (rmse[1] - rmse[2]) * 1000,
        "interaction_rmse_gain_mm": (rmse[2] - rmse[3]) * 1000,
        "interaction_paired_resampling_p025_mm": lower,
        "interaction_paired_resampling_p975_mm": upper,
        "interaction_positive_gain_years": int(sum(
            np.sum(errors[years == year, 2] ** 2) > np.sum(errors[years == year, 3] ** 2)
            for year in np.unique(years)
        )),
        "interaction_positive_gain_spatial_blocks": int(sum(
            np.sum(errors[blocks == block, 2] ** 2) > np.sum(errors[blocks == block, 3] ** 2)
            for block in np.unique(blocks)
        )),
        "interaction_coefficient_positive_folds": int(np.count_nonzero(coefficients > 0)),
        "interaction_coefficient_min_mm_alt_per_100mm_precip_per_c": np.min(coefficients),
        "interaction_coefficient_median_mm_alt_per_100mm_precip_per_c": np.median(coefficients),
        "interaction_coefficient_max_mm_alt_per_100mm_precip_per_c": np.max(coefficients),
        "ground_temp_outside_training_range_n": sum(row["ground_temp_outside_training_range_n"] for row in folds),
        "precip_outside_training_range_n": sum(row["precip_outside_training_range_n"] for row in folds),
    }


def publish(outdir, tables, checks):
    outdir.mkdir(parents=True, exist_ok=True)
    names = [*tables, "model_inputs.json"]
    if any((outdir / name).exists() for name in names):
        raise FileExistsError("Choose a new output directory for a repeat run")
    with TemporaryDirectory(prefix="thermal-modulation-", dir=outdir) as stage:
        staging = Path(stage)
        for name, rows in tables.items():
            with (staging / name).open("x", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        (staging / "model_inputs.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
        published = []
        try:
            for name in names:
                os.link(staging / name, outdir / name)
                published.append(name)
        except OSError:
            for name in published:
                target = outdir / name
                if target.exists() and os.path.samefile(target, staging / name):
                    target.unlink()
            raise


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--climate-root", type=Path, default=Path(__file__).resolve().parents[2] / "climate")
    parser.add_argument("--outdir", type=Path, default=here)
    args = parser.parse_args()
    output_dir = args.outdir.resolve()
    if not output_dir.is_relative_to(here):
        parser.error("Output directory must be inside Processing/Modeling")

    panel_path = here.parent / "Audit" / "site_year_panel.csv"
    baseline_path = here.parent / "Audit" / "qtec_baseline_check.json"
    gpcc_path = here / "gpcc_site_year_precip.csv"
    air_path = args.climate_root / "TPMFD_borehole_outputs" / "TPMFD_borehole_monthly_1986_2020.csv"
    inputs = {path: fingerprint(path) for path in (panel_path, baseline_path, gpcc_path, air_path)}
    panel, gpcc, air = station_year_rows(panel_path), station_year_rows(gpcc_path), annual_air_temperature(air_path)
    if not panel.keys() <= gpcc.keys():
        raise ValueError("GPCC lacks the common station-year support required for cross-product sensitivity")
    groups, boundaries, station_groups = spatial_blocks(panel, gpcc)
    all_predictions, all_folds, scores = [], [], []
    for spec in SPECS:
        data = design_inputs(spec, panel, gpcc, air, groups)
        for regime in ("rolling_known_sites", "rolling_unseen_spatial_block"):
            predictions, folds = evaluate(data, spec[0], regime)
            all_predictions.extend(predictions)
            all_folds.extend(folds)
            scores.append(error_metrics(predictions, folds))
    reference = json.loads(baseline_path.read_text(encoding="utf-8"))["rmse_m"]
    np.testing.assert_allclose(scores[0]["rmse_backbone_m"], reference, rtol=0, atol=1e-10)
    if any(fingerprint(path) != expected for path, expected in inputs.items()):
        raise RuntimeError("One or more model inputs changed during processing")

    checks = {
        "sha256_inputs": {str(path.resolve()): digest for path, digest in inputs.items()},
        "specifications": [dict(zip(("analysis", "lagged_thermal_field", "precipitation_source", "require_ttop", "excluded_site"), spec)) for spec in SPECS],
        "holdout_years": [FIRST_TEST_YEAR, LAST_TEST_YEAR],
        "group_count": N_BLOCKS,
        "gpcc_latitude_group_cuts_deg_n": list(boundaries),
        "target_year_used_in_monsoon_average": True,
        "air_temperature_lag_candidates_years": [0, 15],
        "paired_error_resampling_draws": BOOTSTRAP_DRAWS,
        "paired_error_resampling_seed": SEED,
        "rolling_backbone_agrees_with_audit": True,
    }
    tables = {
        "model_scores.csv": scores,
        "fold_diagnostics.csv": all_folds,
        "heldout_predictions.csv": all_predictions,
        "spatial_blocks.csv": station_groups,
    }
    publish(output_dir, tables, checks)
    for row in scores:
        print(row["analysis"], row["validation"], f"n={row['n_heldout']}",
              f"interaction gain {row['interaction_rmse_gain_mm']:.3f} mm")


if __name__ == "__main__":
    main()
