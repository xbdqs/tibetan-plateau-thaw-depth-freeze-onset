"""Test prior-year Figure 7 ALT as a baseline on matched shallow-moisture rows."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_zhao_thaw_profiles import publish, sha256
from test_zhao_figure7_moderation import (
    FIGURE,
    LAG_VWC,
    MIN_PRIOR_PER_SITE,
    MIN_RESIDUAL_DF,
    WEATHER,
    designs,
    splits,
)


LAG_ALT = "previous_figure7_alt_cm_approx"
LAG_YEAR = "previous_figure7_year"
LAG_MARGIN = "previous_figure7_graphic_reading_margin_cm"
KEY = ["station", "year"]
REGIMES = ("forward_known_station", "unseen_station")
FAMILIES = ("without_prior_alt", "with_prior_alt")
TERMS = ("weather", "weather_water", "weather_water_interaction")


def cohort(panel, figure):
    eligible = panel.loc[panel.fixed_shallow_depth_cm.eq(10)].dropna(
        subset=[FIGURE, LAG_VWC, *WEATHER]
    )
    if eligible.empty:
        raise ValueError("No fixed 10 cm rows have ALT, previous JJA VWC, and JJA weather")
    current = eligible.merge(
        figure[[*KEY, FIGURE]], on=KEY, how="left", validate="one_to_one",
        suffixes=("", "_source"),
    )
    if not current[FIGURE].eq(current[f"{FIGURE}_source"]).all():
        raise ValueError("Panel ALT values disagree with their Figure 7 source")
    prior = figure[[*KEY, FIGURE, "graphic_reading_margin_cm"]].rename(
        columns={"year": LAG_YEAR, FIGURE: LAG_ALT, "graphic_reading_margin_cm": LAG_MARGIN}
    )
    prior["year"] = prior[LAG_YEAR] + 1
    joined = eligible.merge(prior, on=KEY, how="left", validate="one_to_one")
    retained = joined.dropna(subset=[LAG_ALT]).copy()
    if not (retained[LAG_YEAR] == retained.year - 1).all():
        raise ValueError("A predecessor is outside the preceding calendar year")
    retained[LAG_YEAR] = retained[LAG_YEAR].astype(int)
    retained = retained.sort_values(KEY).reset_index(drop=True)
    if not np.isfinite(retained[[FIGURE, LAG_ALT, LAG_VWC, *WEATHER]]).to_numpy().all():
        raise ValueError("A model variable is non-finite")
    previous_keys = set(zip(retained.station, retained[LAG_YEAR]))
    eligible_keys = set(zip(eligible.station, eligible.year))
    return retained, {
        "eligible_station_years_without_prior_alt_requirement": len(eligible),
        "station_years_with_exact_prior_alt": len(retained),
        "stations_with_exact_prior_alt": int(retained.station.nunique()),
        "station_years_excluded_without_exact_prior_alt": (
            joined.loc[joined[LAG_ALT].isna(), KEY].to_dict(orient="records")
        ),
        "retained_station_years_with_predecessor_outside_initial_eligible_sample": len(
            previous_keys - eligible_keys
        ),
    }


def fit_fold(group, train, test, calibrated_stations):
    base, root_weights = designs(group, train, calibrated_stations)
    n_weather = base.shape[1] - 2
    minimum_rows = base.shape[1] + 1 + MIN_RESIDUAL_DF
    if train.sum() < minimum_rows:
        return {}, minimum_rows, "insufficient_residual_df"
    prior_alt = group[LAG_ALT].to_numpy(dtype=float) / 10
    prior_alt -= np.average(prior_alt[train], weights=root_weights ** 2)
    with_prior = np.column_stack((base[:, :n_weather], prior_alt, base[:, n_weather:]))
    target = group.loc[train, FIGURE].to_numpy() * root_weights
    predictions = {}
    for family, matrix, width in (
        ("without_prior_alt", base, n_weather),
        ("with_prior_alt", with_prior, n_weather + 1),
    ):
        for extra, model in enumerate(TERMS):
            terms = matrix[:, :width + extra]
            train_terms = terms[train] * root_weights[:, None]
            coefficients, _, rank, _ = np.linalg.lstsq(train_terms, target, rcond=None)
            if rank != terms.shape[1]:
                return {}, minimum_rows, "rank_deficient"
            predictions[f"{family}_{model}"] = terms[test] @ coefficients
    return predictions, minimum_rows, "scored"


def evaluate(group):
    labels = group[[*KEY, FIGURE, LAG_YEAR, LAG_ALT, LAG_MARGIN]].to_dict(orient="records")
    predictions, folds = [], []
    for regime, fold, train, test in splits(group):
        is_forward = regime == "forward_known_station"
        if np.any(train & test):
            raise ValueError("Training and testing rows overlap")
        if is_forward and not (group.loc[train, "year"] < int(fold)).all():
            raise ValueError("The forward fold includes current or future training outcomes")
        if not is_forward and group.loc[train, "station"].eq(fold).any():
            raise ValueError("A held-out station appears in the training rows")
        fit, minimum_rows, status = fit_fold(group, train, test, is_forward)
        folds.append({
            "regime": regime, "fold": fold, "training_rows": int(train.sum()),
            "test_station_years": int(test.sum()), "minimum_training_rows": minimum_rows,
            "status": status,
        })
        if fit:
            for position, row_index in enumerate(np.flatnonzero(test)):
                predictions.append({
                    "regime": regime, "fold": fold, **labels[row_index],
                    **{name: float(values[position]) for name, values in fit.items()},
                })
    return predictions, folds


def summarize(predictions, folds):
    scores = []
    for regime in REGIMES:
        rows = pd.DataFrame([row for row in predictions if row["regime"] == regime])
        attempted = sum(fold["regime"] == regime for fold in folds)
        if not rows.empty and rows.duplicated(KEY).any():
            raise ValueError(f"Overlapping test observations in {regime}")
        for family in FAMILIES:
            previous_rmse = None
            for model in TERMS:
                equal_station_rmse = pooled_rmse = None
                if not rows.empty:
                    error = (rows[f"{family}_{model}"] - rows[FIGURE]) ** 2
                    pooled_rmse = float(np.sqrt(error.mean()))
                    equal_station_rmse = float(np.sqrt(error.groupby(rows.station).mean().mean()))
                scores.append({
                    "regime": regime, "baseline_family": family, "model": model,
                    "test_station_years": len(rows),
                    "test_stations": int(rows.station.nunique()) if not rows.empty else 0,
                    "folds_attempted": attempted,
                    "folds_scored": int(rows.fold.nunique()) if not rows.empty else 0,
                    "pooled_rmse_cm": pooled_rmse, "equal_station_rmse_cm": equal_station_rmse,
                    "equal_station_rmse_change_from_previous_model_cm": (
                        equal_station_rmse - previous_rmse if previous_rmse is not None else None
                    ),
                })
                previous_rmse = equal_station_rmse
    return scores


def main():
    here = Path(__file__).resolve().parent
    source = here / "ZhaoFigure7_v1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=source / "figure7_same_site_evidence.csv")
    parser.add_argument("--figure", type=Path, default=source / "figure7_alt_digitized.csv")
    parser.add_argument("--output-dir", type=Path, default=here / "ZhaoFigure7_Persistence_v1")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out == here or not out.is_relative_to(here) or out.exists():
        parser.error("Select a new directory under Processing/Observations")
    sources = {path.resolve(): sha256(path) for path in (args.panel, args.figure)}
    group, coverage = cohort(pd.read_csv(args.panel), pd.read_csv(args.figure))
    predictions, folds = evaluate(group)
    scores = summarize(predictions, folds)
    tables = {"persistence_scores.csv": scores}
    if folds:
        tables["persistence_folds.csv"] = folds
    if predictions:
        tables["persistence_predictions.csv"] = predictions
    if not group.empty:
        tables["persistence_support.csv"] = group[
            [*KEY, FIGURE, "graphic_reading_margin_cm", LAG_YEAR, LAG_ALT, LAG_MARGIN,
             *WEATHER, LAG_VWC, "fixed_shallow_depth_cm"]
        ].to_dict(orient="records")
    if any(sha256(path) != fingerprint for path, fingerprint in sources.items()):
        raise RuntimeError("An input source changed")
    out.mkdir(parents=True, exist_ok=False)
    publish(out, tables, {
        "target": "Zhao Figure 7 chart digitization. Values are approximations of a published figure.",
        "support": coverage,
        "predictors": "Linear year, JJA temperature and precipitation. Water models add previous JJA VWC at 10 cm, then centered precipitation × VWC. Prior ALT adds the same station's Figure 7 reading for t-1.",
        "folds": "Forward known-site folds use station intercepts and earlier years only. LOSO uses a common intercept and trains on all years at other sites. LOSO tests spatial transfer conditional on known prior ALT at the held-out site.",
        "weighting": "Each training station has equal total weight. Predictor centering uses training rows only. All six models score identical test rows and are withheld together if any design fails.",
        "minimum_prior_station_years_in_forward_holdout": MIN_PRIOR_PER_SITE,
        "minimum_residual_degrees_of_freedom_on_training_fold": MIN_RESIDUAL_DF,
        "source_sha256_before_and_after": {str(path): value for path, value in sources.items()},
    })
    print(pd.DataFrame(scores).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
