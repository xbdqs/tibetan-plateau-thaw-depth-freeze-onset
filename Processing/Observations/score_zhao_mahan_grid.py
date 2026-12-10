"""Recompute Zhao and Mahan grid-water comparisons from archived paired seasons."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_zhao_thaw_profiles import publish, sha256
from test_zhao_figure7_moderation import FIGURE, LAG_VWC
from test_zhao_figure7_persistence import LAG_ALT, TERMS, evaluate


OBSERVED = "observed_10cm_jja_vwc_m3_m3"
LAYERS = ("mean_vwc_0_7_m3_m3", "mean_vwc_7_28_m3_m3")
KEYS = ["station", "vwc_year"]


def correlation(x, y):
    if len(x) < 3 or x.nunique() < 2 or y.nunique() < 2:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def compare(group, layer):
    usable = group.dropna(subset=[layer])
    panel = usable.assign(error=usable[layer] - usable[OBSERVED])
    station_groups = panel.groupby("station")
    by_station = []
    for station, rows in station_groups:
        by_station.append({
            "station": station, "layer": layer, "matched_station_years": len(rows),
            "first_vwc_year": int(rows.vwc_year.min()), "last_vwc_year": int(rows.vwc_year.max()),
            "observed_mean_m3_m3": float(rows[OBSERVED].mean()), "era5_land_mean_m3_m3": float(rows[layer].mean()),
            "bias_era_minus_observed_m3_m3": float(rows.error.mean()),
            "mae_m3_m3": float(rows.error.abs().mean()),
            "pearson_r": correlation(rows[layer], rows[OBSERVED]),
            "spearman_rho": correlation(rows[layer].rank(), rows[OBSERVED].rank()),
        })
    summary = {
        "layer": layer, "eligible_station_years": len(group), "matched_station_years": len(panel),
        "matched_stations": len(by_station), "unmatched_or_missing_station_years": len(group) - len(panel),
    }
    if panel.empty:
        empty_metrics = dict.fromkeys((
            "bias_era_minus_observed_m3_m3", "mae_m3_m3", "equal_station_bias_m3_m3",
            "equal_station_mae_m3_m3", "pooled_pearson_r", "within_station_centered_pearson_r",
            "mean_station_pearson_r", "mean_station_spearman_rho",
        ))
        return {**summary, **empty_metrics}, by_station
    centered = panel[[layer, OBSERVED]] - station_groups[[layer, OBSERVED]].transform("mean")
    station_metrics = pd.DataFrame(by_station)
    return {
        **summary,
        "bias_era_minus_observed_m3_m3": float(panel.error.mean()),
        "mae_m3_m3": float(panel.error.abs().mean()),
        "equal_station_bias_m3_m3": float(station_metrics.bias_era_minus_observed_m3_m3.mean()),
        "equal_station_mae_m3_m3": float(station_metrics.mae_m3_m3.mean()),
        "pooled_pearson_r": correlation(panel[layer], panel[OBSERVED]),
        "within_station_centered_pearson_r": correlation(centered[layer], centered[OBSERVED]),
        "mean_station_pearson_r": float(station_metrics.pearson_r.mean()) if station_metrics.pearson_r.notna().any() else None,
        "mean_station_spearman_rho": float(station_metrics.spearman_rho.mean()) if station_metrics.spearman_rho.notna().any() else None,
    }, by_station


def zhao_alt_sensitivity(support, paired, original_path):
    source = support.merge(paired.loc[paired.observation_source.eq("Zhao"), [*KEYS, *LAYERS]],
                           left_on=["station", "previous_figure7_year"], right_on=KEYS, validate="one_to_one")
    if len(source) != len(support) or source[list(LAYERS)].isna().any().any():
        raise ValueError("The ALT sensitivity comparison must use the full Zhao cohort")
    keys = ["regime", "fold", "station", "year"]
    cols = [f"with_prior_alt_{term}" for term in TERMS]
    original = pd.read_csv(original_path, dtype={"fold": str}).set_index(keys).sort_index()
    rows, scores = [], []
    for label, field in (("observed_10cm", LAG_VWC), ("era5_land_0_7_cm", LAYERS[0]), ("era5_land_7_28_cm", LAYERS[1])):
        predictions, _ = evaluate(source.assign(**{LAG_VWC: source[field]}))
        frame = pd.DataFrame(predictions)
        frame["fold"] = frame.fold.astype(str)
        frame = frame.set_index(keys).sort_index()
        if not frame.index.equals(original.index):
            raise ValueError(f"ALT sensitivity changed the original holdout sample for {label}")
        check = [FIGURE, LAG_ALT, *cols] if field == LAG_VWC else [FIGURE, LAG_ALT, cols[0]]
        np.testing.assert_allclose(frame[check], original[check], atol=1e-9, rtol=0)
        frame = frame[[FIGURE, LAG_ALT, *cols]].reset_index()
        rows.extend(frame.assign(water_source=label).to_dict(orient="records"))
        for regime, group in frame.groupby("regime"):
            squared = group[[LAG_ALT, *cols]].sub(group[FIGURE], axis=0)**2
            rmse = np.sqrt(squared.groupby(group.station).mean().mean()).to_numpy()
            scores.append({"regime": regime, "water_source": label, "n_heldout": len(group), "n_stations": group.station.nunique(),
                           **{f"rmse_{name}_cm": score for name, score in zip(("persistence", *TERMS), rmse)},
                           "water_minus_weather_rmse_cm": rmse[2] - rmse[1], "interaction_minus_weather_rmse_cm": rmse[3] - rmse[1]})
    return rows, scores


def main():
    home = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    output = parser.parse_args().output_dir
    matched = home / "ERA5Land_ObservedWater_v1/era5_land_station_vwc_pairs.csv"
    persistence = home / "ZhaoFigure7_Persistence_v1"
    panel = pd.read_csv(matched)
    scores, per_station = [], []
    for window, prefix in (("all_jja_dates", ""), ("valid_observation_dates", "same_dates_")):
        grid = panel if not prefix else panel.drop(columns=list(LAYERS)).rename(columns={prefix + layer: layer for layer in LAYERS})
        samples = {"all": grid, "zhao_excluding_mahan": grid.loc[grid.observation_source.eq("Zhao")],
                   "mahan_only": grid.loc[grid.observation_source.eq("Mahan")]}
        for label, group in samples.items():
            for layer in LAYERS:
                result, rows = compare(group, layer)
                scores.append({"sample": label, "grid_date_window": window, **result})
                if label == "all":
                    per_station.extend({"grid_date_window": window, **row} for row in rows)
    alt_rows, alt_scores = zhao_alt_sensitivity(pd.read_csv(persistence / "persistence_support.csv"), panel,
                                                persistence / "persistence_predictions.csv")
    output.mkdir(parents=True, exist_ok=False)
    publish(output, {"era5_land_vwc_calibration_scores.csv": scores, "era5_land_vwc_calibration_by_station.csv": per_station,
                     "zhao_alt_water_source_predictions.csv": alt_rows, "zhao_alt_water_source_scores.csv": alt_scores},
            {"paired_input_sha256": sha256(matched), "pairing": "Archived full-season and field-date-matched layer averages."})


if __name__ == "__main__":
    main()
