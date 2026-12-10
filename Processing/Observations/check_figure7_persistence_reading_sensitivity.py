"""Scenario test of Figure 7 digitization margins in the prior-ALT models."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_zhao_thaw_profiles import publish, sha256
from test_zhao_figure7_persistence import (
    FAMILIES, FIGURE, KEY, LAG_ALT, LAG_YEAR, REGIMES, TERMS, designs, splits,
)


SEED = 20261204
SCENARIOS = 2048
CONTRASTS = (
    ("weather", "weather_water"),
    ("weather_water", "weather_water_interaction"),
    ("weather", "weather_water_interaction"),
)


def scenario_values(group, figure):
    graph = figure.sort_values(KEY).set_index(KEY)
    if not graph.index.is_unique:
        raise ValueError("Figure 7 station-year keys must be unique")
    current = graph.index.get_indexer(pd.MultiIndex.from_frame(group[KEY]))
    prior_keys = pd.MultiIndex.from_arrays([group.station, group[LAG_YEAR]])
    prior = graph.index.get_indexer(prior_keys)
    if min(current.min(), prior.min()) < 0 or not group[LAG_YEAR].eq(group.year - 1).all():
        raise ValueError("The matched panel lacks an exact Figure 7 station-year key")
    central = graph[FIGURE].to_numpy(dtype=float)
    np.testing.assert_allclose(central[current], group[FIGURE], atol=0, rtol=0)
    np.testing.assert_allclose(central[prior], group[LAG_ALT], atol=0, rtol=0)
    margin = graph.graphic_reading_margin_cm.to_numpy(dtype=float)
    if not np.isfinite(margin).all() or (margin < 0).any():
        raise ValueError("Reading margins must be finite and nonnegative")
    uniform = np.random.default_rng(SEED).uniform(-1, 1, size=(SCENARIOS, len(graph)))
    deltas = np.vstack([np.zeros(len(graph)), uniform * margin])
    values = central + deltas
    return values[:, current], values[:, prior], margin[np.unique(np.r_[current, prior])]


def refit_fold(group, train, test, forward, response, predecessor):
    design, root_weight = designs(group, train, forward)
    centered_prior = predecessor / 10
    centered_prior -= np.average(centered_prior[:, train], axis=1, weights=root_weight ** 2)[:, None]
    outcome_train = response[:, train] * root_weight
    prior_train = centered_prior[:, train] * root_weight
    simultaneous_targets = np.concatenate([outcome_train.T, prior_train.T], axis=1)
    columns = design.shape[1] - 2
    predictions = {}
    for extra, model in enumerate(TERMS):
        terms = design[:, :columns + extra]
        weighted = terms[train] * root_weight[:, None]
        coefficients, _, rank, _ = np.linalg.lstsq(weighted, simultaneous_targets, rcond=None)
        if rank != terms.shape[1]:
            raise RuntimeError("The unchanged design lost rank")
        beta_outcome, beta_prior = np.split(coefficients, 2, axis=1)
        control = beta_outcome.T @ terms[test].T

        # The Frisch–Waugh–Lovell theorem gives the refit after adding the perturbed prior ALT.
        partial_prior = prior_train - beta_prior.T @ weighted.T
        partial_outcome = outcome_train - beta_outcome.T @ weighted.T
        prior_variation = np.square(partial_prior).sum(axis=1)
        if (prior_variation <= np.finfo(float).eps).any():
            raise RuntimeError("A scenario has no within-design variation in prior ALT")
        prior_slope = (partial_prior * partial_outcome).sum(axis=1) / prior_variation
        adjusted_prior = centered_prior[:, test] - beta_prior.T @ terms[test].T
        predictions[f"without_prior_alt_{model}"] = control
        predictions[f"with_prior_alt_{model}"] = control + prior_slope[:, None] * adjusted_prior
    return predictions


def summarize(group, folds, published, response, predecessor):
    scores = []
    for regime in REGIMES:
        selected = folds.loc[folds.regime.eq(regime) & folds.status.eq("scored")]
        actual = published.loc[published.regime.eq(regime)].set_index(KEY)
        if not actual.index.is_unique:
            raise ValueError(f"Stored predictions for {regime} contain duplicate test rows")
        errors = {f"{family}_{model}": [] for family in FAMILIES for model in TERMS}
        stations = []
        scored_folds = set()
        for method, fold, train, test in splits(group):
            stored = selected.loc[selected.fold.eq(fold)]
            if method != regime or stored.empty:
                continue
            if len(stored) != 1 or (
                int(stored.iloc[0].training_rows), int(stored.iloc[0].test_station_years)
            ) != (int(train.sum()), int(test.sum())):
                raise ValueError("The refit does not reproduce the stored fold")
            scores_fold = refit_fold(
                group, train, test, method == "forward_known_station", response, predecessor
            )
            test_keys = pd.MultiIndex.from_frame(group.loc[test, KEY])
            for name, predictions in scores_fold.items():
                np.testing.assert_allclose(predictions[0], actual.loc[test_keys, name], atol=1e-9, rtol=0)
                errors[name].append(np.square(predictions - response[:, test]))
            stations.extend(group.loc[test, "station"])
            scored_folds.add(fold)
        if set(selected.fold) != scored_folds or len(stations) != len(actual):
            raise ValueError("The refit does not reproduce the stored scored support")
        station = np.asarray(stations)
        station_masks = [station == name for name in np.unique(station)]
        rmse = {}
        for name, errors_by_fold in errors.items():
            joined = np.concatenate(errors_by_fold, axis=1)
            rmse[name] = np.sqrt(np.mean([joined[:, mask].mean(axis=1) for mask in station_masks], axis=0))
        for family in FAMILIES:
            for baseline, expanded in CONTRASTS:
                delta = rmse[f"{family}_{expanded}"] - rmse[f"{family}_{baseline}"]
                lower, median, upper = np.quantile(delta[1:], [0.025, 0.5, 0.975])
                scores.append({
                    "regime": regime, "baseline_family": family, "baseline": baseline,
                    "expanded": expanded, "station_years": len(stations),
                    "folds_scored": len(scored_folds), "central_delta_rmse_cm": float(delta[0]),
                    "scenario_min_cm": float(delta[1:].min()), "scenario_p025_cm": float(lower),
                    "scenario_median_cm": float(median), "scenario_p975_cm": float(upper),
                    "scenario_max_cm": float(delta[1:].max()),
                    "opposite_or_zero_sign_scenarios": int((np.sign(delta[1:]) != np.sign(delta[0])).sum()),
                })
    return scores


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=here / "ZhaoFigure7_PersistenceReadingSensitivity_v1")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out == here or not out.is_relative_to(here) or out.exists():
        parser.error("Select a new directory under Processing/Observations")
    persistence = here / "ZhaoFigure7_Persistence_v1"
    inputs = (
        persistence / "persistence_support.csv",
        here / "ZhaoFigure7_v1" / "figure7_alt_digitized.csv",
        persistence / "persistence_folds.csv",
        persistence / "persistence_predictions.csv",
    )
    fingerprints = {path: sha256(path) for path in inputs}
    group, figure, folds, predictions = (pd.read_csv(path, dtype={"fold": str}) for path in inputs)
    response, predecessor, margin = scenario_values(group, figure)
    scores = summarize(group, folds, predictions, response, predecessor)
    if any(sha256(path) != fingerprint for path, fingerprint in fingerprints.items()):
        raise RuntimeError("An input source changed")
    out.mkdir(parents=True, exist_ok=False)
    publish(out, {"persistence_reading_sensitivity.csv": scores}, {
        "estimand": "Expanded minus baseline equal-station RMSE. Negative differences favor the expanded model.",
        "scenario": "A separate bounded uniform perturbation per Figure 7 station-year using its reported pixel-reading margin. The same perturbed value is used wherever that station-year supplies the response or the prior ALT.",
        "interpretation": "Scenario quantiles and ranges are not confidence intervals, probabilities, or worst-case bounds. The scenarios do not include instrument or ALT definition uncertainty.",
        "uniform_scenarios": SCENARIOS, "random_seed": SEED,
        "unique_figure_values_used": len(margin),
        "applied_reading_margin_min_cm": float(margin.min()),
        "applied_reading_margin_max_cm": float(margin.max()),
        "unperturbed_predictions_verified_against_persistence_run": True,
        "source_sha256_before_and_after": {str(path): value for path, value in fingerprints.items()},
    })
    print(pd.DataFrame(scores).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
