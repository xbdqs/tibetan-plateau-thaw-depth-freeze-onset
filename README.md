# Antecedent soil conditions and frozen-ground estimation on the Tibetan Plateau

This repository accompanies the manuscript “Evaluating the incremental value of antecedent soil thermal and moisture conditions for estimating active layer thickness and shallow soil freezing on the Tibetan Plateau.” It contains the analysis-ready inputs, Python analysis code, archived results and numerical Supporting Information tables S1–S7.

## Reproduce the analyses

Use Python 3.11 and install the dependencies in an activated virtual environment.

```sh
python -m venv .venv
# Activate .venv for your operating system before continuing.
python -m pip install -r requirements.txt
python run_analysis.py all
```

The runner writes new results to directories named `_reproduced-<workflow>-<run-id>` beside the corresponding scripts, then compares the result CSVs with `reference_results/`. To repeat a run, supply a fresh identifier. Run a subset by naming the workflows.

```sh
python run_analysis.py corridor zhao tibet_freeze --run-id check2
```

| Workflow | What it reproduces |
| --- | --- |
| `corridor` | Borehole ALT benchmarks, change models, fold estimates and the 52-site sensitivity |
| `corridor_timing` | Earlier-summer precipitation and earlier-year air-temperature sensitivity |
| `corridor_grid_water` | ERA5-Land soil moisture additions and paired bootstrap contrasts |
| `zhao` | Held-out ALT model diagnostics and ridge sensitivity |
| `zhao_joint` | Joint site–time assessment, omission and digitisation sensitivity |
| `zhao_digitisation` | Propagation of annual ALT figure-reading margins through held-out fits |
| `zhao_mahan_screening` | Eligibility decisions for the digitised annual ALT records |
| `zhao_mahan_grid_water` | Matched-date and whole-season field-to-grid comparison and Zhao water-source fits |
| `tibet_grid_water` | Daily, monthly and seasonal field-to-grid summaries and within-cell spread |
| `tibet_freeze` | Shallow freeze onset and near-zero duration, geographic holdouts and August sensitivity |
| `tibet_depth` | Paired shallow–deep differences, common support and temperature thresholds |

The analysis runs offline on the supplied station-year panels, quality-screened daily values, freeze-event summaries and recorded extraction products. The original high-frequency station workbooks, raster archives and API response files can be obtained from the sources listed in [SOURCES.md](SOURCES.md). The runner starts after their extraction and quality screening. The archived figure-readings CSVs provide the values and pixel positions extracted from published panels.

## Locate the data

- `Processing/` retains the relative paths used by the original analysis code and archived inputs.
- `climate/` contains the TPMFD monthly station extract used by the borehole calculations.
- `reference_results/` contains the archived scores, prediction rows, diagnostics and plot-source tables.
- `supporting_tables/` contains S1–S7. Multi-table supporting items are expanded into CSV files with their original descriptions.
- `MANIFEST.sha256` records the SHA-256 of each released file other than the manifest itself.

| Figure | Data |
| --- | --- |
| Fig 1 | Station inventory in S1 Table and the plateau boundary source in [SOURCES.md](SOURCES.md) |
| Fig 2 | Corridor panel, Zhao annual readings and model support, and Tibet-Obs freeze predictions |
| Fig 3 | `reference_results/corridor/model_scores.csv` and `predictions.csv` in the same folder |
| Fig 4 | `reference_results/figure_sources/fig4_zhao_split_scores.csv` and `reference_results/zhao_joint/` |
| Fig 5 | `reference_results/zhao_mahan_grid_water/` and `reference_results/tibet_grid_water/` |
| Fig 6 | `reference_results/figure_sources/fig6_tibet_subnetwork_scores.csv` |
| Fig 7 | `reference_results/tibet_depth/depth_contrast_pairs.csv` |
| S1 Fig | `reference_results/corridor_timing/interaction_timing_summary.csv` |
| S2 Fig | `reference_results/zhao_mahan_grid_water/` and `reference_results/corridor_grid_water/paired_contrasts.csv` |

Table headers specify units where applicable. ALT is active layer thickness. VWC is volumetric water content in cubic metres per cubic metre. JJA is June–August. In freeze outcomes, the onset clock is days since 1 September. Where reported, field-to-grid errors are grid minus field.

# Contact

**E-mail:**  xbdqs@lzb.ac.cn

