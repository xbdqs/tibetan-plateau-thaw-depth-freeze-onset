"""Compare borehole ALT benchmarks and fixed carry-forward change models."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
PROC = HERE.parents[1]
sys.path.insert(0, str(PROC / "Modeling"))
import thermal_modulation as tm
from thermal_state_decomposition import REGIMES, backbone, historical_normals

MODEL_LEVELS = ("backbone", "additive", "normal_interaction", "both_interactions")


def change_backbone(data, train, effects, response):
    time = data["year"] - 2002
    trend = tm.train_scale(np.column_stack((time, time**2)), train)[0]
    air = tm.train_scale(data["air_lags"], train)[0]
    candidates = []
    for lag, temperature in enumerate(air.T):
        x = np.column_stack((effects, trend, temperature))
        beta = tm.fit_ols(x, train, response)
        mse = np.mean((x[train] @ beta - response)**2)
        candidates.append((len(response) * np.log(mse) + len(beta) * np.log(len(response)), lag, x))
    _, lag, x = min(candidates, key=lambda row: row[0])
    return lag, x


def diagnostic_rows(x, train, response, beta, terms, tag):
    design = x[train]
    residual = response - design @ beta
    n, p = design.shape
    df = n - p
    sse = residual @ residual
    se = np.sqrt(sse / df * np.square(np.linalg.pinv(design)).sum(axis=1))
    margin = se * t.ppf(.975, df)
    fields = dict(n_train=n, residual_df=df, train_r2=1-sse/np.square(response-response.mean()).sum(),
                  predictor_condition=np.linalg.cond(design))
    return [{**tag, **fields, "term": k, "estimate_m": b, "model_based_se_m": s, "model_based_p": pv,
             "model_based_ci95_lower_m": b-m, "model_based_ci95_upper_m": b+m}
            for k, b, s, pv, m in zip(terms, beta, se, 2*t.sf(abs(beta/se), df), margin, strict=True)]


def target_fits(data, product, regime, historical, official):
    known = regime == REGIMES[0]
    weather = np.column_stack([data[k] for k in ("monsoon_precipitation", "anomaly", "normal")])
    y, prev, site = (data[k] for k in ("alt", "previous_alt", "site"))
    predictions, diagnostics = [], []
    for year in range(2012, 2021):
        for block in ([None] if known else sorted(set(data["block"]))):
            train, test = data["year"] < year, data["year"] == year
            if not known:
                train &= data["block"] != block
                test &= data["block"] == block
            stations = np.unique(site[train])
            effects = (site[:, None] == stations).astype(float) if known else np.ones((len(y), 1))
            constants = [f"intercept_{s}" for s in stations] if known else ["intercept"]
            level_lag, original, _ = backbone(data, train, test, known, y[train])
            delta = y - prev
            delta_lag, change = change_backbone(data, train, effects, delta[train])
            rain, anomaly, mean = tm.train_scale(weather, train)[0].T
            add = [rain, anomaly] if known else [rain, anomaly, mean]
            add_names = ["rain", "thermal_anomaly"] if known else ["rain", "thermal_anomaly", "thermal_reference"]
            selected = np.flatnonzero(test)
            base = dict(precipitation=product, validation=regime, year=year, block=None if known else int(block)+1)
            outputs = {"persistence": prev[test], "historical_mean": [historical[s, year] for s in site[test]]}
            for prefix, lag, start, response, terms in (("", level_lag, original, y[train], ["year","year2","previous_alt","air"]),
                                                        ("delta_", delta_lag, change, delta[train], ["year","year2","air"])):
                labels = constants + terms
                main = np.column_stack((start, *add))
                normal = np.column_stack((main, rain*mean))
                normal_terms = labels + add_names + ["rain_x_reference"]
                designs = (start, main, normal, np.column_stack((normal, rain*anomaly)))
                for name, design, fields in zip(MODEL_LEVELS, designs, (labels, labels+add_names, normal_terms,
                                                                          normal_terms+["rain_x_anomaly"]), strict=True):
                    beta = tm.fit_ols(design, train, response)
                    model = prefix+name
                    fitted = design[test] @ beta
                    if prefix:
                        fitted += prev[test]
                    else:
                        expected = [float(official[product, regime, s, year][f"predicted_{name}_m"]) for s in site[test]]
                        np.testing.assert_allclose(expected, fitted, atol=1e-10, rtol=0)
                    outputs[model] = fitted
                    diagnostics.extend(diagnostic_rows(design, train, response, beta, fields, {**base, "model": model, "air_lag_years": lag}))
            predictions.extend({**base, "site": site[i], "model": m, "actual_m": y[i], "predicted_m": value, "prior_m": prev[i]}
                               for m, values in outputs.items() for i, value in zip(selected, values, strict=True))
    for m in {r["model"] for r in predictions}:
        key = [(r["site"], r["year"]) for r in predictions if r["model"] == m]
        assert len(key) == len(set(key)) == 486
    return predictions, diagnostics


def score(rows, columns):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in columns)].append(row)
    output = []
    for key, group in groups.items():
        y, prediction, prior = (np.array([r[k] for r in group]) for k in ("actual_m", "predicted_m", "prior_m"))
        errors = 1000*(prediction-y)
        change = np.abs(y-prior) > 1e-10
        estimated_direction = np.sign(np.where(abs(prediction-prior) > 1e-10, prediction-prior, 0))
        output.append(dict(zip(columns,key)) | dict(n_test=len(y), rmse_mm=np.sqrt(np.mean(errors**2)),
                     mae_mm=np.mean(abs(errors)), bias_mm=np.mean(errors), n_changed=int(change.sum()),
                     direction_correct_pct=100*np.mean(estimated_direction[change]==np.sign((y-prior)[change])) if change.any() else None))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=HERE/"analysis_v1")
    parser.add_argument("--climate-root", type=Path, default=Path(__file__).resolve().parents[3] / "climate")
    args = parser.parse_args()
    if args.outdir.exists() or not args.outdir.resolve().is_relative_to(HERE):
        parser.error("Choose a new directory in Boreholes")
    panel_path = PROC/"Audit/site_year_panel.csv"
    rain_path = PROC/"Modeling/gpcc_site_year_precip.csv"
    air_path = args.climate_root/"TPMFD_borehole_outputs/TPMFD_borehole_monthly_1986_2020.csv"
    old_path = PROC/"Modeling/ThermalStateDecomposition_v1/heldout_predictions.csv"
    fingerprints = {p: tm.fingerprint(p) for p in (panel_path, rain_path, air_path, old_path)}
    panel, gpcc = [tm.station_year_rows(p) for p in (panel_path, rain_path)]
    air = tm.annual_air_temperature(air_path)
    groups, _, _ = tm.spatial_blocks(panel, gpcc)
    normal = historical_normals(panel, groups, (2001,2010))
    history = {(s,y): np.mean([float(panel[s,t]["alt_m"]) for t in range(2001,y)]) for s in groups for y in range(2012,2021)}
    prior = [r for r in tm.read_csv(old_path) if (r["normal_start"],r["normal_end"])==("2001","2010")]
    original = {(r["precipitation"],r["validation"],r["site"],int(r["year"])):r for r in prior if r["site_support"]=="all_54"}
    rows, diagnostics, common = [], [], []
    for product in ("TPMFD","GPCC"):
        data = tm.design_inputs((product,tm.PT10,product,False,None),panel,gpcc,air,groups)
        data["normal"] = np.array([normal[s] for s in data["site"]])
        data["anomaly"] = data["ground_temperature"] - data["normal"]
        for regime in REGIMES:
            a,b = target_fits(data,product,regime,history,original)
            rows.extend(a)
            diagnostics.extend(b)
            for case in ("all_54","TTOP_common_52"):
                eligible = [r for r in prior if (r["precipitation"],r["validation"],r["site_support"])==(product,regime,case) and r["site"] not in {"TG4","TT1"}]
                assert len(eligible)==len({(r["site"],r["year"]) for r in eligible})==468
                ref, full = [1000*np.sqrt(np.mean([(float(r[f"predicted_{m}_m"])-float(r["observed_alt_m"]))**2 for r in eligible]))
                             for m in ("normal_interaction","both_interactions")]
                common.append(dict(precipitation=product,validation=regime,fit_sample=case,n_test=468,
                                   reference_mm=ref,full_mm=full,delta_mm=full-ref))
    key = ["precipitation","validation","model"]
    aggregate = score(rows,key)
    rmse = {(r["precipitation"],r["validation"]):r["rmse_mm"] for r in aggregate if r["model"]=="persistence"}
    for r in aggregate:
        r["skill_vs_persistence_pct"]=100*(1-r["rmse_mm"]/rmse[r["precipitation"],r["validation"]])
    assert all(tm.fingerprint(p)==h for p,h in fingerprints.items())
    tm.publish(args.outdir, {"model_scores.csv":aggregate,"predictions.csv":rows,"fold_coefficients.csv":diagnostics,
                             "scores_by_site.csv":score(rows,key+["site"]),"scores_by_fold.csv":score(rows,key+["year","block"]),
                             "common_52_sensitivity.csv":common},
               {"source_hashes":{str(p):h for p,h in fingerprints.items()},
                "test_targets":486,"history":"Target-site outcomes strictly earlier than t.",
                "model_diagnostics":"Classical conditional OLS diagnostics for training only; no space-time dependence correction.",
                "change_model":"Predict ALT(t)-ALT(t-1), hold the previous ALT offset coefficient fixed at 1.",
                "common_52":"On the same 468 target records both with and without TG4/TT1 in fitting. All 10-m models."})
    for r in aggregate:
        if r["model"] in {"persistence","historical_mean","backbone","both_interactions","delta_both_interactions"}:
            print(r["precipitation"],r["validation"],r["model"],round(r["rmse_mm"],3),flush=True)


if __name__=="__main__":
    main()
