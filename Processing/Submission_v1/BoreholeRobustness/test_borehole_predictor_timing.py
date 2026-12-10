"""Test whether the 54-borehole ALT interaction depends on predictor timing."""

import argparse
import sys
from pathlib import Path
from statistics import fmean

import numpy as np


HERE = Path(__file__).resolve().parent
PROCESSING = HERE.parents[1]
sys.path.insert(0, str(PROCESSING / "Modeling"))
import thermal_modulation as original
import thermal_state_decomposition as decomposition


WINDOW = (2001, 2010)
SUMMER = "precip_monsoon_jun_aug_mm"
POLICIES = (
    ("reproduce_v6", 0, 0),
    ("prior_rain_only", 1, 0),
    ("all_predictors_prior", 1, 1),
)


def previous_summer_average(data, rain):
    """Shift the published four-summer aggregate and check against individual summers."""
    result = []
    for site, year in zip(data["site"], data["year"], strict=True):
        shifted = float(rain[site, year - 1][original.MONSOON_TOTAL]) / 4
        if year >= 2005:
            independent = fmean(float(rain[site, y][SUMMER]) for y in range(year - 4, year))
            if not np.isclose(independent, shifted, rtol=0, atol=1e-6):
                raise ValueError(f"Previous four summers disagree at {site}/{year}")
        result.append(shifted)
    result = np.array(result)
    if not np.all(np.isfinite(result) & (result >= 0)):
        raise ValueError("Invalid antecedent June–August precipitation")
    return result


def assert_same_holdout(authoritative, predictions, same_air):
    keys = ("site", "year", "spatial_block", "observed_alt_m")
    if [tuple(r[k] for k in keys) for r in predictions] != authoritative[0]:
        raise ValueError("Predictor timing changed the cohort or fold assignment")
    if same_air:
        np.testing.assert_allclose([r["predicted_backbone_m"] for r in predictions],
                                   authoritative[1], rtol=0, atol=1e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--climate-root", type=Path, default=Path(__file__).resolve().parents[3] / "climate")
    parser.add_argument("--outdir", type=Path, default=HERE / "PredictorTiming_v1")
    args = parser.parse_args()
    outdir = args.outdir.resolve()
    if outdir == HERE or not outdir.is_relative_to(HERE) or outdir.exists():
        parser.error("Select a new output directory under BoreholeRobustness")

    panel_path = PROCESSING / "Audit/site_year_panel.csv"
    gpcc_path = PROCESSING / "Modeling/gpcc_site_year_precip.csv"
    air_path = args.climate_root / "TPMFD_borehole_outputs/TPMFD_borehole_monthly_1986_2020.csv"
    v6_scores = PROCESSING / "Modeling/ThermalStateDecomposition_v1/model_scores.csv"
    inputs = (panel_path, gpcc_path, air_path, v6_scores, Path(original.__file__), Path(decomposition.__file__))
    hashes = {p: original.fingerprint(p) for p in inputs}
    panel = original.station_year_rows(panel_path)
    gpcc = original.station_year_rows(gpcc_path)
    air = original.annual_air_temperature(air_path)
    groups, _, _ = original.spatial_blocks(panel, gpcc)
    normals = decomposition.historical_normals(panel, groups, WINDOW)
    benchmarks = {(r["precipitation"], r["validation"]): r for r in original.read_csv(v6_scores)
                  if r["site_support"] == "all_54" and (int(r["normal_start"]), int(r["normal_end"])) == WINDOW}

    scores, contrasts, focal, holdout, fold_details = [], [], [], [], []
    for product, rain in (("TPMFD", panel), ("GPCC", gpcc)):
        data = original.design_inputs((product, original.PT10, product, False, None), panel, gpcc, air, groups)
        data["normal"] = np.array([normals[s] for s in data["site"]])
        data["anomaly"] = data["ground_temperature"] - data["normal"]
        prior_rain = previous_summer_average(data, rain)
        for regime in decomposition.REGIMES:
            for policy, rain_lag, min_air in POLICIES:
                design = {**data, "air_lags": data["air_lags"][:, min_air:],
                          "monsoon_precipitation": prior_rain if rain_lag else data["monsoon_precipitation"]}
                tag = {"precipitation": product, "predictor_policy": policy,
                       "rain_minimum_lag_years": rain_lag, "rain_maximum_lag_years": rain_lag + 3,
                       "air_minimum_lag_years": min_air, "air_maximum_lag_years": 15}
                predictions, folds = decomposition.evaluate(design, tag, regime)
                for fold in folds:
                    fold["air_lag_years"] += min_air
                summary, paired = decomposition.score(predictions, folds, tag, regime)
                if summary["n_test"] != 486 or summary["n_sites"] != 54:
                    raise ValueError("Unexpected 54-borehole support")
                if policy == "reproduce_v6":
                    benchmark = benchmarks[product, regime]
                    columns = [f"rmse_{name}_mm" for name in decomposition.MODELS]
                    np.testing.assert_allclose([summary[c] for c in columns], [float(benchmark[c]) for c in columns],
                                               rtol=0, atol=1e-7)
                    authoritative = ([(r["site"], r["year"], r["spatial_block"], r["observed_alt_m"]) for r in predictions],
                                     [r["predicted_backbone_m"] for r in predictions])
                else:
                    assert_same_holdout(authoritative, predictions, min_air == 0)
                critical = next(r for r in paired if (r["candidate"], r["reference"]) == ("both_interactions", "normal_interaction"))
                focal.append({**critical, "n_test": summary["n_test"],
                              "rmse_normal_interaction_mm": summary["rmse_normal_interaction_mm"],
                              "rmse_both_interactions_mm": summary["rmse_both_interactions_mm"],
                              "delta_mae_mm_candidate_minus_reference": summary["mae_both_interactions_mm"] - summary["mae_normal_interaction_mm"],
                              "n_folds_selecting_lag_zero_air": sum(r["air_lag_years"] == 0 for r in folds)})
                scores.append(summary)
                contrasts.extend(paired)
                holdout.extend(predictions)
                fold_details.extend(folds)

    if any(original.fingerprint(p) != digest for p, digest in hashes.items()):
        raise RuntimeError("An input changed while scoring")
    original.publish(outdir, {"interaction_timing_summary.csv": focal, "model_scores.csv": scores,
                              "paired_contrasts.csv": contrasts, "holdout_predictions.csv": holdout,
                              "fold_diagnostics.csv": fold_details},
                     {"sha256_inputs": {str(p): digest for p, digest in hashes.items()},
                      "test_years": [original.FIRST_TEST_YEAR, original.LAST_TEST_YEAR],
                      "reference_window": WINDOW, "n_sites": len(groups), "n_spatial_blocks": len(set(groups.values())),
                      "strict_summer": "For target y use the existing four-summer total ending at y-1, divided by 4; checked against individual summers on all years whose four component years occur in the panels.",
                      "fixed_reference_scope": "Known before all scored years; same fixed value is applied to historical fit rows and remains conditional on access to holdout sites' historic ALT and deep temperature.",
                      "paired_resampling_draws": original.BOOTSTRAP_DRAWS, "paired_resampling_seed": original.SEED,
                      "paired_resampling_scope": "Descriptive sensitivity of fixed holdout residuals to resampling five geographic blocks and three temporal groups; no model refit.",
                      "verified_same_holdout_support_and_reproduced_v6_rmse": True})
    for r in focal:
        values = tuple(r[k] for k in ("delta_rmse_mm_candidate_minus_reference", "paired_resampling_p025_mm", "paired_resampling_p975_mm"))
        print(r["precipitation"], r["validation"], r["predictor_policy"], f"{values[0]:+.3f} [{values[1]:+.3f}, {values[2]:+.3f}] mm")


if __name__ == "__main__":
    main()
