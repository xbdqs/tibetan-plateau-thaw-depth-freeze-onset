"""Evaluate antecedent ERA5-Land moisture as a gridded ALT sensitivity predictor."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import thermal_modulation as original
from thermal_state_decomposition import backbone


MODES = ("rolling_known_sites", "rolling_unseen_spatial_block")
MODELS = ("persistence", "backbone", "thermal_rain", "plus_water", "plus_water_interaction")
LAYERS = ((7, 28), (0, 7))


def combine_spatial_blocks(previous, era_cells):
    ranges = defaultdict(list)
    for site, cell in era_cells.items():
        ranges[cell].append(previous[site])
    cuts = [i for i in sorted(set(previous.values()))[1:]
            if all(not min(group) < i <= max(group) for group in ranges.values())]
    grouped = {site: int(np.searchsorted(cuts, block, side="right")) for site, block in previous.items()}
    for cell in ranges:
        if len({grouped[s] for s in era_cells if era_cells[s] == cell}) != 1:
            raise ValueError("A shared ERA5-Land grid cell crosses a spatial holdout")
    if len(set(grouped.values())) < 3:
        raise ValueError("Common product grid cells leave fewer than three spatial groups")
    return grouped


def load_water(path, sites):
    panel = {}
    cells = {}
    for row in original.read_csv(path):
        site, year = row["station"], int(row["year"])
        if site not in sites:
            continue
        loc = tuple(float(row[k]) for k in ("grid_lat", "grid_lon"))
        water = tuple(float(row[f"mean_vwc_{a}_{b}_m3_m3"]) for a, b in LAYERS)
        if (site, year) in panel or cells.setdefault(site, loc) != loc or row["n_jja_dates"] != "92":
            raise ValueError(f"Duplicate or inconsistent season at {site}/{year}")
        if not all(0 <= w <= 1 for w in water):
            raise ValueError(f"Soil water outside [0, 1] at {site}/{year}")
        panel[site, year] = water
    if set(cells) != sites:
        raise ValueError("The public proxy does not cover all sites")
    return panel, cells


def cross_validate(data, base_label, mode):
    known = mode == MODES[0]
    heldout = [None] if known else sorted(set(data["block"]))
    features = np.column_stack([data[k] for k in ("ground_temperature", "monsoon_precipitation", "water")])
    predictions, folds = [], []
    for year in range(original.FIRST_TEST_YEAR, original.LAST_TEST_YEAR + 1):
        for block in heldout:
            train, test = data["year"] < year, data["year"] == year
            if block is not None:
                train &= data["block"] != block
                test &= data["block"] == block
            target = data["alt"][train]
            lag, core, core_beta = backbone(data, train, test, known, target)
            state, _, _ = original.train_scale(features, train)
            temp, rain, moisture = state.T
            thermal_rain = np.column_stack((core, temp, rain))
            with_water = np.column_stack((thermal_rain, moisture))
            with_interaction = np.column_stack((with_water, rain * moisture))
            designs = (thermal_rain, with_water, with_interaction)
            fitted = [d[test] @ original.fit_ols(d, train, target) for d in designs]
            predictions_by_model = np.column_stack((data["previous_alt"][test], core[test] @ core_beta, *fitted))
            errors = predictions_by_model - data["alt"][test, None]
            outside = (features[test] < features[train].min(axis=0)) | (features[test] > features[train].max(axis=0))
            folds.append({**base_label, "validation": mode, "year": year, "heldout_block": "" if block is None else block+1,
                          "train_n": int(train.sum()), "test_n": int(test.sum()), "air_lag_years": lag,
                          "outside_moisture_training_range_n": int(outside[:, 2].sum()),
                          **{f"rmse_{m}_mm": rmse for m, rmse in zip(MODELS, 1000 * np.sqrt(np.mean(errors**2, axis=0)))}})
            for i, row in enumerate(np.flatnonzero(test)):
                predictions.append({**base_label, "validation": mode, "site": data["site"][row],
                                    "year": year, "block": int(data["block"][row]) + 1,
                                    "observed_alt_m": data["alt"][row], "prior_era5_land_jja_vwc_m3_m3": features[row, 2],
                                    "water_in_training_range": not outside[i, 2],
                                    **{f"predicted_{model}_m": value for model, value in zip(MODELS, predictions_by_model[i])}})
    keys = {(row["site"], row["year"]) for row in predictions}
    if len(predictions) != len(keys) or len(keys) != 54 * 9:
        raise ValueError("Unexpected holdout count")
    return predictions, folds


def score(rows, folds, label, validation):
    errors = np.array([[1000 * (row[f"predicted_{name}_m"] - row["observed_alt_m"]) for name in MODELS] for row in rows])
    squared = errors ** 2
    rmse = np.sqrt(squared.mean(axis=0))
    block = np.array([r["block"] - 1 for r in rows])
    years = np.array([r["year"] for r in rows])
    periods = (years - original.FIRST_TEST_YEAR) // 3
    n_blocks = len(set(block))
    rng = np.random.default_rng(original.SEED)
    spatial = rng.multinomial(n_blocks, np.full(n_blocks, 1 / n_blocks), original.BOOTSTRAP_DRAWS)
    temporal = rng.multinomial(3, np.full(3, 1 / 3), original.BOOTSTRAP_DRAWS)
    weights = spatial[:, block] * temporal[:, periods]
    sampled = np.sqrt((weights @ squared) / weights.sum(axis=1)[:, None])
    summary = {**label, "validation": validation, "n_heldout": len(rows), "n_folds": len(folds),
               "water_outside_range_n": sum(not r["water_in_training_range"] for r in rows),
               **{f"rmse_{name}_mm": value for name, value in zip(MODELS, rmse)}}
    contrasts = []
    for new, ref in ((3, 2), (4, 3), (4, 2), (4, 0)):
        lo, hi = np.quantile(sampled[:, new] - sampled[:, ref], [0.025, 0.975])
        contrasts.append({**label, "validation": validation, "candidate": MODELS[new], "reference": MODELS[ref],
                          "delta_rmse_mm": rmse[new] - rmse[ref], "bootstrap_min_mm": lo, "bootstrap_max_mm": hi,
                          "years_improving": sum(squared[years == y, new].sum() < squared[years == y, ref].sum() for y in set(years))})
    return summary, contrasts


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--climate-root", type=Path, default=Path(__file__).resolve().parents[2] / "climate")
    parser.add_argument("--output-dir", type=Path, default=here / "ERA5Land_ProxyModel_v1")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out == here or not out.is_relative_to(here) or out.exists():
        parser.error("Use a new directory under Processing/Modeling")

    panel_path = here.parent / "Audit/site_year_panel.csv"
    gpcc_path = here / "gpcc_site_year_precip.csv"
    air_path = args.climate_root / "TPMFD_borehole_outputs/TPMFD_borehole_monthly_1986_2020.csv"
    era = here / "ERA5Land_Water_v1/era5_land_jja.csv"
    manifest = era.with_name("era5_land_jja.sha256")
    reference_path = here / "model_scores.csv"
    inputs = {p: original.fingerprint(p) for p in (panel_path, gpcc_path, air_path, era, manifest, reference_path)}
    if original.fingerprint(era) != manifest.read_text(encoding="ascii").strip():
        raise ValueError("The archived ERA5-Land JJA table differs from its release checksum")
    panel, gpcc = original.station_year_rows(panel_path), original.station_year_rows(gpcc_path)
    air = original.annual_air_temperature(air_path)
    old_groups, _, assignment = original.spatial_blocks(panel, gpcc)
    water, cells = load_water(era, set(old_groups))
    groups = combine_spatial_blocks(old_groups, cells)
    for r in assignment:
        s = r["site"]
        r.update({"new_spatial_block": groups[s] + 1, "era5_land_latitude": cells[s][0], "era5_land_longitude": cells[s][1]})
    reference = {(r["analysis"], r["validation"]): r for r in original.read_csv(reference_path)}
    scores, contrasts, predictions, folds = [], [], [], []
    for product in ("TPMFD", "GPCC"):
        data = original.design_inputs((product, original.PT10, product, False, None), panel, gpcc, air, groups)
        for i, (a, b) in enumerate(LAYERS):
            data["water"] = np.array([water[s, y - 1][i] for s, y in zip(data["site"], data["year"])])
            label = {"precipitation_source": product, "era5_land_depth_cm": f"{a}-{b}"}
            for mode in MODES:
                rows, per_fold = cross_validate(data, label, mode)
                aggregate, comparisons = score(rows, per_fold, label, mode)
                if mode == MODES[0] or groups == old_groups:
                    ref = reference[f"{product}_PT10", mode]
                    np.testing.assert_allclose([aggregate["rmse_backbone_mm"], aggregate["rmse_thermal_rain_mm"]],
                                               [1000 * float(ref[k]) for k in ("rmse_backbone_m", "rmse_additive_m")], atol=1e-7, rtol=0)
                scores.append(aggregate)
                contrasts.extend(comparisons)
                predictions.extend(rows)
                folds.extend(per_fold)
    if any(original.fingerprint(p) != h for p, h in inputs.items()):
        raise RuntimeError("A source was changed during scoring")
    original.publish(out, {"scores.csv": scores, "paired_contrasts.csv": contrasts, "holdout_predictions.csv": predictions,
                           "fold_scores.csv": folds, "spatial_groups.csv": assignment},
                     {"sha256_inputs": {str(p): h for p, h in inputs.items()}, "n_era5_land_cells": len(set(cells.values())),
                      "n_spatial_groups": len(set(groups.values())), "spatial_groups_unchanged": groups == old_groups,
                      "lag": "Previous calendar year's unfiltered June-August layer-mean soil moisture",
                      "test_period": [original.FIRST_TEST_YEAR, original.LAST_TEST_YEAR],
                      "bootstrap_draws": original.BOOTSTRAP_DRAWS, "bootstrap_seed": original.SEED,
                      "target_timing": "Retrospective conditional estimation; realized target-year rain and prior ALT are available"})
    for row in scores:
        print(row)


if __name__ == "__main__":
    main()
