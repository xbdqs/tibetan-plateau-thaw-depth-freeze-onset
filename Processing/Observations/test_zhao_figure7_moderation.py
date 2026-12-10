"""Explore lagged soil water and precipitation moderation using Figure 7 approximations."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from audit_zhao_thaw_profiles import publish, sha256


FIGURE = "figure7_alt_cm_approx"
WEATHER = ["air_temp_monsoon_jun_aug_c", "precip_monsoon_jun_aug_mm"]
LAG_VWC = "previous_jja_vwc_m3_m3"
MODELS = {
    "trend": 0, "weather": 2, "weather_water": 3, "weather_water_interaction": 4,
}
MIN_PRIOR_PER_SITE = 2
MIN_RESIDUAL_DF = 3


def arrays(group):
    data = group[[*WEATHER, LAG_VWC]].to_numpy(dtype=float, copy=True)
    data[:, 1] /= 100
    data[:, 2] *= 10
    return data


def designs(group, train, calibrated_stations):
    site = group.station.to_numpy()
    year = group.year.to_numpy() - 2010
    if calibrated_stations:
        intercept = (site[:, None] == np.unique(site[train])).astype(float)
    else:
        intercept = np.ones((len(group), 1))
    data = arrays(group)
    counts = Counter(site[train])
    sample_weights = np.array([1 / counts[s] for s in site[train]])
    data -= np.average(data[train], axis=0, weights=sample_weights)
    interaction = data[:, 1] * data[:, 2]
    return np.column_stack((intercept, year, data, interaction)), np.sqrt(sample_weights)


def estimate(group, train, calibrated_stations):
    design, weight = designs(group, train, calibrated_stations)
    if train.sum() < design.shape[1] + MIN_RESIDUAL_DF:
        return {}
    y = group[FIGURE].to_numpy(dtype=float)
    result = {}
    n_common = design.shape[1] - 4
    for name, n_predictors in MODELS.items():
        terms = design[:, :n_common + n_predictors]
        weighted = terms[train] * weight[:, None]
        coefficients, _, rank, _ = np.linalg.lstsq(weighted, y[train] * weight, rcond=None)
        if rank != terms.shape[1]:
            return {}
        result[name] = terms @ coefficients
        if name == "weather_water_interaction":
            delta = np.linalg.pinv(weighted)[-1] * weight
            reading_margin = group.graphic_reading_margin_cm.to_numpy()
            result["interaction_coefficient"] = float(coefficients[-1])
            result["interaction_graphic_margin"] = float(abs(delta) @ reading_margin[train])
    return result


def splits(group):
    station, year = group.station.to_numpy(), group.year.to_numpy()
    for name in sorted(set(station)):
        test = station == name
        yield "unseen_station", name, ~test, test
    for t in sorted(set(year)):
        before = year < t
        accepted = [s for s, n in Counter(station[before]).items() if n >= MIN_PRIOR_PER_SITE]
        known = np.isin(station, accepted)
        test = (year == t) & known
        if test.any():
            yield "forward_known_station", str(t), before & known, test


def compare(group, case):
    all_rows = np.ones(len(group), dtype=bool)
    model = estimate(group, all_rows, True)
    coefs = {
        "sample": case, "station_years": len(group), "stations": group.station.nunique(),
        "interaction_cm_per_100mm_x_0p1_m3_m3": model.get("interaction_coefficient"),
        "graphic_bound_on_interaction_cm_per_100mm_x_0p1_m3_m3": model.get("interaction_graphic_margin"),
    }
    influences = []
    for site in sorted(group.station.unique()):
        current = estimate(group, group.station.ne(site).to_numpy(), True)
        if current:
            influences.append(current["interaction_coefficient"])
    coefs["one_station_removed_min"] = min(influences, default=None)
    coefs["one_station_removed_max"] = max(influences, default=None)
    predictions, skipped = [], []
    for method, fold, train, test in splits(group):
        fit = estimate(group, train, method == "forward_known_station")
        if not fit:
            skipped.append({"sample": case, "regime": method, "fold": fold, "train_rows": int(train.sum())})
            continue
        labels = group[["station", "year", FIGURE]].to_dict(orient="records")
        for i in np.flatnonzero(test):
            predictions.append({
                "sample": case, "regime": method, "fold": fold, **labels[i],
                "training_rows": int(train.sum()),
                **{name: float(fit[name][i]) for name in MODELS},
            })
    return coefs, predictions, skipped


def summarize(predictions):
    summaries = []
    for (case, regime), group in pd.DataFrame(predictions).groupby(["sample", "regime"]):
        if group.duplicated(["station", "year"]).any():
            raise ValueError(f"Overlapping test observations in {case}, {regime}")
        errors = group[list(MODELS)].sub(group[FIGURE], axis=0).pow(2)
        station_errors = errors.groupby(group.station).mean()
        summaries.append({
            "sample": case, "regime": regime, "test_station_years": len(group),
            "test_stations": len(station_errors), "folds": group.fold.nunique(),
            **{f"{name}_pooled_rmse_cm": np.sqrt(value) for name, value in errors.mean().items()},
            **{f"{name}_equal_station_rmse_cm": np.sqrt(value) for name, value in station_errors.mean().items()},
        })
    return summaries


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=here / "ZhaoFigure7_v1/figure7_same_site_evidence.csv")
    parser.add_argument("--output-dir", type=Path, default=here / "ZhaoFigure7_Pilot_v1")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out == here or not out.is_relative_to(here) or out.exists():
        parser.error("Select a new directory under Processing/Observations")
    original = sha256(args.panel)
    all_rows = pd.read_csv(args.panel)
    eligible = all_rows.dropna(subset=[FIGURE, LAG_VWC, *WEATHER])
    cases = {
        "fixed_10_cm": eligible.loc[eligible.fixed_shallow_depth_cm.eq(10)],
        "fixed_10_cm_without_ch06": eligible.loc[eligible.fixed_shallow_depth_cm.eq(10) & eligible.station.ne("Ch06")],
        "fixed_10_or_15_cm": eligible,
    }
    coefficients, predictions, skipped = [], [], []
    for label, group in cases.items():
        fit, rows, folds = compare(group.reset_index(drop=True), label)
        coefficients.append(fit)
        predictions.extend(rows)
        skipped.extend(folds)
    scores = summarize(predictions)
    if sha256(args.panel) != original:
        raise RuntimeError("Source panel changed")
    publish(out, {"figure7_pilot_scores.csv": scores, "figure7_pilot_predictions.csv": predictions,
                  "figure7_pilot_interaction.csv": coefficients}, {
        "interpretation": "Exploratory predictions using ALTs digitized from the published figure. Current JJA weather may overlap the ALT maximum.",
        "exposure": "Fixed-depth previous JJA soil water",
        "minimum_prior_station_years_in_forward_holdout": MIN_PRIOR_PER_SITE,
        "minimum_residual_degrees_of_freedom_on_training_fold": MIN_RESIDUAL_DF,
        "unscored_folds_with_rank_or_residual_df_failure": skipped,
        "source_sha256_before_and_after": {str(args.panel): original},
    })
    print(pd.DataFrame(coefficients).round(3).to_string(index=False))
    print(pd.DataFrame(scores).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
