"""Separate site thermal normals from prior-year anomalies in the QTEC panel."""

import argparse
from pathlib import Path

import numpy as np

import thermal_modulation as original


WINDOWS = ((2001, 2010), (2001, 2005), (2006, 2010))
REGIMES = ("rolling_known_sites", "rolling_unseen_spatial_block")
MODELS = ("backbone", "absolute_interaction", "additive", "normal_interaction",
          "anomaly_interaction", "both_interactions")
CONTRASTS = (
    ("normal_interaction", "additive"),
    ("anomaly_interaction", "additive"),
    ("both_interactions", "normal_interaction"),
    ("both_interactions", "absolute_interaction"),
)


def historical_normals(panel, sites, window):
    years = range(window[0], window[1] + 1)
    return {site: np.mean([float(panel[site, year][original.PT10]) for year in years])
            for site in sites}


def backbone(data, train, test, known_sites, target):
    time = data["year"] - 2002
    values, _, _ = original.train_scale(np.column_stack((time, time**2, data["previous_alt"])), train)
    t_air, _, _ = original.train_scale(data["air_lags"], train)
    effects = np.ones(len(time))
    if known_sites:
        sites = np.unique(data["site"][train])
        effects = (data["site"][:, None] == sites).astype(float)
        if not np.all(effects[test].sum(axis=1) == 1):
            raise ValueError("A known-site holdout has no training records")
    elif set(data["site"][test]) & set(data["site"][train]):
        raise ValueError("Training and holdout share a site")

    fixed = np.column_stack((effects, values))
    best = None
    for lag, air in enumerate(t_air.T):
        design = np.column_stack((fixed, air))
        coef = original.fit_ols(design, train, target)
        bic = len(target) * np.log(np.mean((target - design[train] @ coef)**2))
        bic += len(coef) * np.log(len(target))
        if best is None or bic < best[0]:
            best = bic, lag, design, coef
    return best[1:]


def evaluate(data, metadata, regime):
    known_sites = regime == REGIMES[0]
    heldout = (None,) if known_sites else range(original.N_BLOCKS)
    raw = np.column_stack((data["ground_temperature"], data["normal"], data["anomaly"],
                           data["monsoon_precipitation"]))
    predictions, folds = [], []
    for year in range(original.FIRST_TEST_YEAR, original.LAST_TEST_YEAR + 1):
        for block in heldout:
            train, test = data["year"] < year, data["year"] == year
            if block is not None:
                train &= data["block"] != block
                test &= data["block"] == block
            target = data["alt"][train]
            lag, base, base_coef = backbone(data, train, test, known_sites, target)
            standardized, _, scales = original.train_scale(raw, train)
            absolute, normal, anomaly, rain = standardized.T
            abs_design = np.column_stack((base, absolute, rain, absolute * rain))
            # Site intercepts already absorb each site's time-invariant normal.
            additive = np.column_stack((base, rain, anomaly))
            if not known_sites:
                additive = np.column_stack((additive, normal))
            normal_design = np.column_stack((additive, normal * rain))
            anomaly_design = np.column_stack((additive, anomaly * rain))
            both_design = np.column_stack((normal_design, anomaly * rain))
            designs = (base, abs_design, additive, normal_design, anomaly_design, both_design)
            coefficients = [base_coef, *(original.fit_ols(x, train, target) for x in designs[1:])]
            fitted = np.column_stack([x[test] @ c for x, c in zip(designs, coefficients)])
            error = fitted - data["alt"][test, None]
            fold = {
                **metadata, "validation": regime, "year": year,
                "heldout_block": "" if block is None else block + 1,
                "n_train": int(train.sum()), "n_test": int(test.sum()),
                "air_lag_years": lag,
                "normal_interaction_mm_alt_per_100mm_rain_per_c": coefficients[-1][-2] * 100_000 / (scales[1] * scales[3]),
                "anomaly_interaction_mm_alt_per_100mm_rain_per_c": coefficients[-1][-1] * 100_000 / (scales[2] * scales[3]),
                "anomaly_q25_training_c": float(np.quantile(raw[train, 2], 0.25)),
                "anomaly_q75_training_c": float(np.quantile(raw[train, 2], 0.75)),
                **{f"rmse_{m}_mm": v for m, v in zip(MODELS, 1000 * np.sqrt(np.mean(error**2, axis=0)))},
            }
            folds.append(fold)
            for row, prediction in zip(np.flatnonzero(test), fitted):
                predictions.append({
                    **metadata, "validation": regime, "site": data["site"][row],
                    "year": year, "spatial_block": int(data["block"][row]) + 1,
                    "observed_alt_m": data["alt"][row], "prior_ground_temp_c": raw[row, 0],
                    "normal_c": raw[row, 1], "anomaly_c": raw[row, 2], "mean_monsoon_rain_mm": raw[row, 3],
                    **{f"predicted_{m}_m": v for m, v in zip(MODELS, prediction)},
                })
    keys = {(row["site"], row["year"]) for row in predictions}
    if len(predictions) != len(keys) or len(keys) != np.count_nonzero(data["year"] >= original.FIRST_TEST_YEAR):
        raise ValueError("Holdout predictions are duplicated or incomplete")
    return predictions, folds


def score(predictions, folds, metadata, regime):
    errors = np.array([[1000 * (r[f"predicted_{m}_m"] - r["observed_alt_m"])
                        for m in MODELS] for r in predictions])
    squares = errors**2
    rmse = np.sqrt(squares.mean(axis=0))
    mae = np.abs(errors).mean(axis=0)
    blocks = np.array([r["spatial_block"] - 1 for r in predictions])
    years = np.array([r["year"] for r in predictions])
    periods = (years - original.FIRST_TEST_YEAR) // 3
    random = np.random.default_rng(original.SEED)
    spatial_weights = random.multinomial(5, np.repeat(1 / 5, 5), original.BOOTSTRAP_DRAWS)
    temporal_weights = random.multinomial(3, np.repeat(1 / 3, 3), original.BOOTSTRAP_DRAWS)
    weights = spatial_weights[:, blocks] * temporal_weights[:, periods]
    sampled = np.sqrt((weights @ squares) / weights.sum(axis=1)[:, None])
    summary = {
        **metadata, "validation": regime, "n_sites": len({r["site"] for r in predictions}),
        "n_test": len(predictions), "n_folds": len(folds),
        **{f"rmse_{m}_mm": v for m, v in zip(MODELS, rmse)},
        **{f"mae_{m}_mm": v for m, v in zip(MODELS, mae)},
    }
    contrasts = []
    for candidate, reference in CONTRASTS:
        c, r = MODELS.index(candidate), MODELS.index(reference)
        lower, upper = np.quantile(sampled[:, c] - sampled[:, r], [0.025, 0.975])
        contrasts.append({
            **metadata, "validation": regime, "candidate": candidate, "reference": reference,
            "delta_rmse_mm_candidate_minus_reference": rmse[c] - rmse[r],
            "paired_resampling_p025_mm": lower, "paired_resampling_p975_mm": upper,
            "improved_years": sum(squares[years == y, c].sum() < squares[years == y, r].sum()
                                  for y in np.unique(years)),
            "improved_spatial_blocks": sum(squares[blocks == b, c].sum() < squares[blocks == b, r].sum()
                                           for b in np.unique(blocks)),
        })
    return summary, contrasts


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--climate-root", type=Path, default=Path(__file__).resolve().parents[2] / "climate")
    parser.add_argument("--outdir", type=Path, default=here / "ThermalStateDecomposition_v1")
    args = parser.parse_args()
    outdir = args.outdir.resolve()
    if outdir == here or not outdir.is_relative_to(here):
        parser.error("Output directory must be a new subdirectory of Processing/Modeling")

    panel_path = here.parent / "Audit" / "site_year_panel.csv"
    gpcc_path = here / "gpcc_site_year_precip.csv"
    air_path = args.climate_root / "TPMFD_borehole_outputs" / "TPMFD_borehole_monthly_1986_2020.csv"
    previous_scores = here / "model_scores.csv"
    inputs = {p: original.fingerprint(p) for p in (panel_path, gpcc_path, air_path, previous_scores)}
    panel, gpcc = original.station_year_rows(panel_path), original.station_year_rows(gpcc_path)
    air = original.annual_air_temperature(air_path)
    groups, _, assignment = original.spatial_blocks(panel, gpcc)
    old_scores = {(r["analysis"], r["validation"]): r for r in original.read_csv(previous_scores)}
    results, contrasts, all_predictions, all_folds, refs = [], [], [], [], []
    for window in WINDOWS:
        if window[1] >= original.FIRST_TEST_YEAR - 1:
            raise ValueError("Reference window extends beyond the earliest holdout antecedent")
        normals = historical_normals(panel, groups, window)
        refs.extend({"normal_start": window[0], "normal_end": window[1], "site": site,
                     "thermal_normal_c": value} for site, value in sorted(normals.items()))
        for product in ("TPMFD", "GPCC"):
            for common_sites in (False, True) if window == WINDOWS[0] else (False,):
                spec = (product, original.PT10, product, common_sites, None)
                data = original.design_inputs(spec, panel, gpcc, air, groups)
                data["normal"] = np.array([normals[site] for site in data["site"]])
                data["anomaly"] = data["ground_temperature"] - data["normal"]
                metadata = {"precipitation": product, "site_support": "TTOP_common_52" if common_sites else "all_54",
                            "normal_start": window[0], "normal_end": window[1]}
                for regime in REGIMES:
                    predictions, folds = evaluate(data, metadata, regime)
                    summary, paired = score(predictions, folds, metadata, regime)
                    base_name = f"{product}_PT10"
                    if not common_sites or product == "TPMFD":
                        old = old_scores[(f"{base_name}_on_TTOP_sites" if common_sites else base_name, regime)]
                        np.testing.assert_allclose(
                            [summary["rmse_backbone_mm"], summary["rmse_absolute_interaction_mm"]],
                            [1000 * float(old["rmse_backbone_m"]), 1000 * float(old["rmse_interaction_m"])],
                            rtol=0, atol=1e-7,
                        )
                    results.append(summary)
                    contrasts.extend(paired)
                    all_predictions.extend(predictions)
                    all_folds.extend(folds)

    if any(original.fingerprint(p) != sha for p, sha in inputs.items()):
        raise RuntimeError("An input changed during analysis")
    original.publish(outdir, {
        "model_scores.csv": results, "paired_contrasts.csv": contrasts,
        "fold_diagnostics.csv": all_folds, "heldout_predictions.csv": all_predictions,
        "site_reference_temperatures.csv": refs, "spatial_blocks.csv": assignment,
    }, {
        "sha256_inputs": {str(p): sha for p, sha in inputs.items()},
        "reference_windows": WINDOWS, "lagged_source": original.PT10,
        "test_years": [original.FIRST_TEST_YEAR, original.LAST_TEST_YEAR],
        "reference_available_at_every_test_origin": True,
        "holdout_uses_monitored_sites_past_alt_and_thermal_history": True,
        "pairwise_rmse_delta_convention": "candidate_minus_reference",
        "paired_resampling_draws": original.BOOTSTRAP_DRAWS, "paired_resampling_seed": original.SEED,
        "original_backbone_and_absolute_interaction_aggregate_rmse_verified": True,
    })
    for row in contrasts:
        if row["candidate"] == "both_interactions" and row["reference"] == "normal_interaction":
            print(row["precipitation"], row["site_support"], row["normal_start"], row["validation"],
                  f"additional anomaly interaction: {row['delta_rmse_mm_candidate_minus_reference']:+.3f} mm")


if __name__ == "__main__":
    main()
