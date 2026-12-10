"""Evaluate Zhao annual active-layer thickness on sites and years held out together."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
OBSERVATIONS = HERE.parents[1] / "Observations"
sys.path.insert(0, str(OBSERVATIONS))

from audit_zhao_thaw_profiles import publish, sha256
from check_figure7_persistence_reading_sensitivity import SCENARIOS, SEED, refit_fold, scenario_values
from test_zhao_figure7_persistence import FIGURE, KEY, LAG_ALT, LAG_VWC, TERMS, WEATHER, fit_fold


MODELS = ("persistence", *TERMS)
SUPPORT_COLUMNS = (LAG_ALT, *WEATHER, LAG_VWC)
MIN_TRAINING_SITES = 3


def evaluate(group, figure, case):
    observed, prior, _ = scenario_values(group, figure)
    details, folds, errors = [], [], []
    for row in group.itertuples():
        train = (group.year.lt(row.year) & group.station.ne(row.station)).to_numpy()
        test = group.index.to_numpy() == row.Index
        n_sites = group.loc[train, "station"].nunique()
        if n_sites >= MIN_TRAINING_SITES:
            central, n_min, status = fit_fold(group, train, test, False)
        else:
            central, n_min, status = {}, None, "fewer_than_three_training_stations"
        folds.append({"case": case, "station": row.station, "year": row.year, "n_train": int(train.sum()),
                      "n_train_stations": n_sites, "minimum_train_records": n_min, "status": status})
        if not central:
            continue
        assert group.year[train].max() < row.year and row.station not in set(group.station[train])
        simulations = refit_fold(group, train, test, False, observed, prior)
        fields = [f"with_prior_alt_{term}" for term in TERMS]
        for field in fields:
            np.testing.assert_allclose(central[field], simulations[field][0], atol=1e-9, rtol=0)
        predicted = np.column_stack((prior[:, test], *(simulations[field] for field in fields)))
        training = group.loc[train, list(SUPPORT_COLUMNS)]
        current = group.loc[row.Index, list(SUPPORT_COLUMNS)]
        inside = current.between(training.min(), training.max())
        details.append({"case": case, "station": row.station, "year": row.year,
                        "observed_alt_cm": row.figure7_alt_cm_approx,
                        "within_all_training_marginals": bool(inside.all()),
                        "within_training_vwc_marginal": bool(inside[LAG_VWC]),
                        **{f"predicted_{model}_cm": value for model, value in zip(MODELS, predicted[0])}})
        errors.append((predicted - observed[:, test])**2)
    if not errors:
        raise ValueError(f"No common test observations passed the training criteria for {case}")
    return pd.DataFrame(details), folds, np.stack(errors, axis=1)


def summarize(details, errors, case, subset):
    sites = details.station.to_numpy()
    scores = np.sqrt(np.mean([errors[:, sites == site, :].mean(axis=1) for site in np.unique(sites)], axis=0))
    differences = scores[:, -1] - scores[:, 0]
    lo, hi = np.quantile(differences[1:], [0.025, 0.975])
    return {"case": case, "subset": subset, "n_station_years": len(details), "n_stations": details.station.nunique(),
            "n_years": details.year.nunique(), "first_target_year": details.year.min(), "last_target_year": details.year.max(),
            "n_inside_all_marginals": int(details.within_all_training_marginals.sum()),
            "n_inside_vwc_marginal": int(details.within_training_vwc_marginal.sum()),
            **{f"rmse_{model}_cm": value for model, value in zip(MODELS, scores[0])},
            "full_minus_persistence_cm": differences[0], "scenario_p025_cm": lo, "scenario_p975_cm": hi,
            "scenario_min_cm": differences[1:].min(), "scenario_max_cm": differences[1:].max()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "results")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out == HERE or not out.is_relative_to(HERE) or out.exists():
        parser.error("Choose a new output directory inside ZhaoRobustness")
    support = OBSERVATIONS / "ZhaoFigure7_Persistence_v1/persistence_support.csv"
    graphical = OBSERVATIONS / "ZhaoFigure7_v1/figure7_alt_digitized.csv"
    hashes = {p: sha256(p) for p in (support, graphical)}
    group, figure = pd.read_csv(support), pd.read_csv(graphical)
    if len(group) != 36 or group.station.nunique() != 5 or group.duplicated(KEY).any():
        raise ValueError("The original Zhao cohort has changed")
    all_cases = {"all_five": group, "exclude_ch06": group.loc[group.station.ne("Ch06")]}
    scored = {case: evaluate(data.reset_index(drop=True), figure, case) for case, data in all_cases.items()}
    common = set.intersection(*(set(d[KEY].itertuples(index=False, name=None)) for d, _, _ in scored.values()))
    scores = []
    for case, (detail, _, errors) in scored.items():
        scores.append(summarize(detail, errors, case, "eligible"))
        test = pd.MultiIndex.from_frame(detail[KEY]).isin(common)
        scores.append(summarize(detail.loc[test], errors[:, test, :], case, "common_keys"))
    if any(sha256(p) != h for p, h in hashes.items()):
        raise RuntimeError("An input source changed during the check")
    publish(out, {"joint_scores.csv": scores, "joint_folds.csv": [f for _, fs, _ in scored.values() for f in fs],
                  "joint_predictions.csv": pd.concat([d for d, _, _ in scored.values()]).to_dict(orient="records")},
            {"sources_sha256": {str(p): h for p, h in hashes.items()},
             "split": "For each target row, train using other sites and strictly earlier target years. A previous ALT measurement at the test site and realized target-year weather are supplied as predictors.",
             "training_requirements": "At least three other sites and the original model's rank and residual degrees-of-freedom requirements.",
             "scoring": "Equal-station RMSE on identical held-out rows within each comparison. Common keys are the intersection of both cohorts' scored rows.",
             "sensitivity": f"{SCENARIOS} bounded pixel reading perturbations using seed {SEED}, sharing a perturbed value whenever the same site-year appears as outcome or predecessor. Quantiles describe digitization only."})
    print(pd.DataFrame(scores).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
