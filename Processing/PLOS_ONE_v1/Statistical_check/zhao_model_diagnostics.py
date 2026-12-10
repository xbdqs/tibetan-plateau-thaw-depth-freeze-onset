"""Compare Zhao history and hydrothermal models on the archived outer test targets."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROCESSING = HERE.parents[1]
OBS = PROCESSING / "Observations"
sys.path.insert(0, str(OBS))
from audit_zhao_thaw_profiles import sha256
from test_zhao_figure7_persistence import FIGURE, KEY, LAG_ALT, TERMS, designs, splits


RIDGE_GRID = (0.01, 0.1, 1.0, 10.0)
SLOPES = ("target_year", "air_temperature_c", "precipitation_per_100_mm", "prior_alt_per_10_cm",
          "vwc_per_0p1", "precipitation_x_vwc")


def outer_folds(group, baseline_folds, joint_folds):
    for regime, fold, train, test in splits(group):
        row = baseline_folds.loc[(regime, fold)]
        if row.status == "scored":
            assert int(train.sum()) == row.training_rows and int(test.sum()) == row.test_station_years
            yield regime, fold, train, test
    for row in joint_folds.itertuples(index=False):
        train = (group.year.lt(row.year) & group.station.ne(row.station)).to_numpy()
        test = (group.year.eq(row.year) & group.station.eq(row.station)).to_numpy()
        assert int(train.sum()) == row.n_train and int(test.sum()) == 1
        yield "joint_site_time", f"{row.station}/{row.year}", train, test


def design_full(group, train, station_intercepts):
    base, root_weights = designs(group, train, station_intercepts)
    weather = base.shape[1] - 2
    prior = group[LAG_ALT].to_numpy(dtype=float) / 10
    prior -= np.average(prior[train], weights=root_weights**2)
    matrix = np.column_stack((base[:, :weather], prior, base[:, weather:]))
    intercepts = list(sorted(group.loc[train, "station"].unique())) if station_intercepts else ["all"]
    terms = [f"intercept_{site}" for site in intercepts] + list(SLOPES)
    return matrix, root_weights**2, terms, len(intercepts)


def fit(matrix, response, train, w, n_intercepts, penalty):
    weights = w / w.sum()
    columns = np.arange(matrix.shape[1]) >= n_intercepts
    # Scale each actual design term with training data only. This preserves the
    # original centred precipitation × VWC interaction and unpenalised intercepts.
    mean = np.zeros(matrix.shape[1])
    scale = np.ones(matrix.shape[1])
    mean[columns] = weights @ matrix[train][:, columns]
    scale[columns] = np.sqrt(weights @ (matrix[train][:, columns] - mean[columns])**2)
    assert (scale > 0).all()
    z = matrix / scale
    # Do not change the meaning of the intercepts: scaled slopes retain their
    # source zero (the data terms are already centred in the archived definition).
    a = z[train] * np.sqrt(weights[:, None])
    y = response[train] * np.sqrt(weights)
    if penalty:
        augmented_a = np.vstack((a, np.diag(np.sqrt(penalty * columns))))
        augmented_y = np.r_[y, np.zeros(a.shape[1])]
    else:
        augmented_a, augmented_y = a, y
    coefficients = np.linalg.lstsq(augmented_a, augmented_y, rcond=None)[0]
    residual = y - a @ coefficients
    df = len(y) - a.shape[1]
    weighted_sse = residual @ residual
    weighted_sst = weights @ (response[train] - weights @ response[train])**2
    assert np.linalg.matrix_rank(a) == a.shape[1] and df > 0 and weighted_sst > 0
    model_se = None
    if not penalty:
        covariance = np.linalg.inv(a.T @ a) * weighted_sse / df
        model_se = np.sqrt(np.diag(covariance)) / scale
    return z @ coefficients, coefficients / scale, model_se, float(np.linalg.cond(a)), float(1 - weighted_sse / weighted_sst)


def run(group, figures, baseline_folds, joint_folds, direct):
    outcomes = group[FIGURE].to_numpy()
    prior = group[LAG_ALT].to_numpy()
    figures = {site: rows for site, rows in figures.groupby("station")}
    predictions, coefficients = [], []
    for regime, fold, train, test in outer_folds(group, baseline_folds, joint_folds):
        matrix, weights, labels, ni = design_full(group, train, regime == "forward_known_station")
        keys = list(zip(group.station[test], group.year[test]))
        match = direct.loc[[(regime, *k) for k in keys]]
        np.testing.assert_allclose(prior[test], match["predicted_persistence_cm"], atol=1e-9, rtol=0)
        historic = []
        for site, year in keys:
            history = figures[site].loc[figures[site].year.lt(year), FIGURE]
            assert not history.empty
            historic.append(history.mean())
        drift, *_ = fit(matrix[:, :ni], outcomes - prior, train, weights, ni, 0)
        values = {("carry_forward", "baseline", 0): prior[test], ("historical_mean", "baseline", 0): historic,
                  ("delta_drift", "baseline", 0): prior[test] + drift[test]}
        for family, response in (("level", outcomes), ("delta", outcomes - prior)):
            for extra, term in enumerate(TERMS):
                limit = matrix.shape[1] - 2 + extra
                selection = [j for j in range(limit) if family == "level" or labels[j] != "prior_alt_per_10_cm"]
                for penalty in (0, *RIDGE_GRID):
                    fit_values, coefs, errors, condition, r2 = fit(matrix[:, selection], response, train, weights, ni, penalty)
                    prediction = fit_values[test] + (prior[test] if family == "delta" else 0)
                    if family == "level" and not penalty:
                        np.testing.assert_allclose(prediction, match[f"predicted_{term}_cm"], atol=1e-8, rtol=0)
                    values[(family, term, penalty)] = prediction
                    for k, j in enumerate(selection):
                        coefficients.append({"regime": regime, "fold": fold, "family": family, "model": term,
                                             "lambda": penalty, "n_train": int(train.sum()), "n_train_sites": group.station[train].nunique(),
                                             "training_design_condition": condition, "training_weighted_r2": r2,
                                             "term": labels[j], "coefficient": coefs[k],
                                             "conditional_wls_standard_error": None if errors is None else errors[k]})
        for (family, model, penalty), predicted in values.items():
            for i, (site, year) in enumerate(keys):
                observed, previous = outcomes[test][i], prior[test][i]
                predictions.append({"regime": regime, "fold": fold, "station": site, "year": year, "family": family,
                                    "model": model, "lambda": penalty, "n_train": int(train.sum()),
                                    "within_archived_training_support": bool(match.iloc[i].support), "observed_cm": observed,
                                    "previous_cm": previous, "predicted_cm": predicted[i]})
    return pd.DataFrame(predictions), pd.DataFrame(coefficients)


def score(predictions, group_columns):
    d = predictions.assign(error=predictions.predicted_cm - predictions.observed_cm)
    sign = lambda x: np.sign(x.where(x.abs() > 1e-8, 0))
    d = d.assign(square=d.error**2, absolute=d.error.abs(), direction=sign(d.predicted_cm - d.previous_cm).eq(sign(d.observed_cm - d.previous_cm)))
    cols = ["square", "absolute", "error", "direction"]
    stations = [*group_columns] if "station" in group_columns else [*group_columns, "station"]
    averaged = d.groupby(stations, as_index=False)[cols].mean().groupby(group_columns, as_index=False)[cols].mean()
    totals = d.groupby(group_columns, as_index=False).agg(n_test=("year", "size"), n_sites=("station", "nunique"))
    return averaged.merge(totals, on=group_columns).assign(rmse_cm=lambda a: np.sqrt(a.pop("square"))).rename(
        columns={"absolute": "mae_cm", "error": "bias_cm", "direction": "direction_agreement"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "Zhao_v2")
    out = parser.parse_args().output_dir.resolve()
    if not out.is_relative_to(HERE) or out.exists():
        parser.error("Use a previously absent output directory within Statistical_check")
    joint = PROCESSING / "Submission_v1/ZhaoRobustness/results"
    paths = [OBS / "ZhaoFigure7_Persistence_v1/persistence_support.csv", OBS / "ZhaoFigure7_v1/figure7_alt_digitized.csv",
             OBS / "ZhaoFigure7_Persistence_v1/persistence_folds.csv", OBS / "ZhaoHoldoutSupport_v3/holdout_covariate_support.csv",
             joint / "joint_folds.csv", joint / "joint_predictions.csv"]
    digests = {str(path.relative_to(PROCESSING)): sha256(path) for path in paths}
    group, figures, folds, direct, joint_folds, joint_direct = [pd.read_csv(path, dtype={"fold": str}) for path in paths]
    folds = folds.set_index(["regime", "fold"])
    joint_folds = joint_folds[joint_folds.case.eq("all_five") & joint_folds.status.eq("scored")]
    direct = pd.concat([direct.assign(support=direct.inside_both_checks),
                        joint_direct[joint_direct.case.eq("all_five")].assign(regime="joint_site_time", support=lambda d: d.within_all_training_marginals)])
    direct = direct.set_index(["regime", *KEY])
    assert direct.index.is_unique
    predictions, coefficients = run(group, figures, folds, joint_folds, direct)
    cols = ["regime", "family", "model", "lambda"]
    scores = score(predictions, cols)
    base = scores[scores.family.eq("carry_forward")].set_index("regime").rmse_cm
    scores = scores.assign(delta_vs_carry_forward_cm=scores.rmse_cm - scores.regime.map(base),
                           skill_vs_carry_forward_pct=100 * (1 - scores.rmse_cm / scores.regime.map(base)))
    paired = scores[scores.model.ne("baseline")].pivot(index=["regime", "family", "lambda"], columns="model", values="rmse_cm")
    paired.columns.name = None
    paired = paired.assign(interaction_minus_weather_cm=paired.weather_water_interaction - paired.weather,
                           additive_water_minus_weather_cm=paired.weather_water - paired.weather,
                           interaction_minus_additive_water_cm=paired.weather_water_interaction - paired.weather_water).reset_index()
    eligible = predictions[predictions.within_archived_training_support]
    influences = pd.concat([score(predictions[predictions.station.ne(s)], cols).assign(excluded_site=s) for s in predictions.station.unique()])
    assert all(sha256(PROCESSING / path) == expected for path, expected in digests.items())
    expected_targets = {"forward_known_station": 18, "unseen_station": 36, "joint_site_time": 17}
    assert scores.groupby("regime").n_test.nunique().eq(1).all() and scores.groupby("regime").n_test.first().to_dict() == expected_targets
    out.mkdir(parents=True, exist_ok=False)
    tables = {"predictions": predictions, "model_scores": scores, "scores_in_archived_support": score(eligible, cols),
              "scores_by_station": score(predictions, [*cols, "station"]), "scores_by_fold": score(predictions, [*cols, "fold"]),
              "scores_after_omitting_test_site": influences, "fold_coefficients": coefficients, "paired_model_rmse": paired}
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False, mode="x")
    with (out / "checks.json").open("x", encoding="utf-8") as handle:
        json.dump({"sources_sha256": digests, "common_test_counts": expected_targets, "ridge_grid": RIDGE_GRID,
                   "ridge_definition": "Fixed grid, no test-based choice. Each term is scaled by its training sample weighted SD, and the objective is sample-weighted MSE with the weights normalised to sum to one plus lambda times the sum of squared scaled slope coefficients. Site or common intercepts are unpenalised.",
                   "score_weighting": "Mean each measure within station and then across test stations; take square root for RMSE. Direction uses three categories, including no change with an absolute tolerance of 1e-8 cm.",
                   "historical_baseline": "Same-site mean of all Figure 7 ALT values from previous calendar years, regardless of water or climate eligibility.",
                   "drift_baseline": "Prior-year ALT plus an intercept-only estimate of annual change, fitted within each outer training fold. Known sites have site-specific intercepts, spatial holdouts share one intercept estimated from the other sites.",
                   "conditional_wls_standard_error": "Conventional model-based within-fold diagnostic for unpenalised fits; it does not adjust for dependent years or overlapping folds, and is not uncertainty for transferred skill. Ridge fits have no conventional standard errors provided.",
                   "site_omission": "Test-site scoring influence using already fitted paired predictions, not training refits or inference."}, handle, indent=2)
    print(scores.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
