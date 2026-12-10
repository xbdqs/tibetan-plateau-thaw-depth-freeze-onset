"""Run the archived analyses and compare every exported result with its reference."""

import argparse
from pathlib import Path
import re
import subprocess
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parent
PROCESSING = ROOT / "Processing"
TIBET_GRID = PROCESSING / "PLOS_ONE_v1/ERA5TibetObs/era5_jja_daily.csv"
WORKFLOWS = {
    "corridor": ("PLOS_ONE_v1/Boreholes/evaluate_alt_benchmarks.py", "--outdir", ()),
    "corridor_timing": ("Submission_v1/BoreholeRobustness/test_borehole_predictor_timing.py", "--outdir", ()),
    "corridor_grid_water": ("Modeling/evaluate_era5land_water.py", "--output-dir", ()),
    "zhao": ("PLOS_ONE_v1/Statistical_check/zhao_model_diagnostics.py", "--output-dir", ()),
    "zhao_joint": ("Submission_v1/ZhaoRobustness/evaluate_joint_holdout.py", "--output-dir", ()),
    "zhao_digitisation": ("Observations/check_figure7_persistence_reading_sensitivity.py", "--output-dir", ()),
    "zhao_mahan_screening": ("PLOS_ONE_v1/Statistical_check/Screening_v1/build_eligibility.py", "--output-dir", ()),
    "zhao_mahan_grid_water": ("Observations/score_zhao_mahan_grid.py", "--output-dir", ()),
    "tibet_grid_water": ("PLOS_ONE_v1/ERA5TibetObs/calibrate_tibet_obs.py", "--output-dir", ()),
    "tibet_freeze": ("PLOS_ONE_v1/Freeze/evaluate_freeze_transfer.py", "--output-dir", ("--era5-daily", str(TIBET_GRID))),
    "tibet_depth": (
        "FreezeUp/TibetObs/evaluate_tibet_obs_depth.py",
        "--output-dir",
        ("--screening-dir", str(PROCESSING / "FreezeUp/TibetObs/network_v1"),
         "--weather-dir", str(PROCESSING / "FreezeUp/TibetObsClimate/full_v1")),
    ),
}
INPUT_ONLY = {"zhao_mahan_grid_water": {"era5_land_station_vwc_pairs.csv"}}


def compare(directory, reference, name):
    excluded = INPUT_ONLY.get(name, set())
    tables = sorted(p for p in reference.glob("*.csv") if p.name not in excluded)
    seen = {p.name for p in directory.glob("*.csv")}
    if seen != {p.name for p in tables}:
        raise ValueError(f"{name}: generated tables differ from its reference file list")
    for expected in tables:
        actual = directory / expected.name
        current = pd.read_csv(actual, encoding="utf-8-sig")
        archived = pd.read_csv(expected, encoding="utf-8-sig")
        try:
            pd.testing.assert_frame_equal(current, archived, check_dtype=False, check_exact=False,
                                          rtol=1e-8, atol=1e-9)
        except AssertionError as error:
            raise ValueError(f"{name}: {expected.name} differs from the archived reference") from error
    return len(tables)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workflow", nargs="+", choices=(*WORKFLOWS, "all"))
    parser.add_argument("--run-id", default="1", help="Use a fresh identifier when repeating an analysis.")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.run_id):
        parser.error("--run-id may use only letters, digits, hyphens and underscores")
    selected = WORKFLOWS if "all" in args.workflow else dict.fromkeys(args.workflow)
    total = 0
    for name in selected:
        script, flag, flags = WORKFLOWS[name]
        path = PROCESSING / script
        output = path.parent / f"_reproduced-{name}-{args.run_id}"
        if output.exists():
            parser.error(f"Output exists for {name}. Use another --run-id.")
        subprocess.run([sys.executable, "-B", str(path), flag, str(output), *flags],
                       cwd=ROOT, check=True)
        count = compare(output, ROOT / "reference_results" / name, name)
        total += count
        print(f"Verified {name}: {count} CSV tables", flush=True)
    print(f"Verified {total} CSV tables across {len(selected)} workflows.")


if __name__ == "__main__":
    main()
