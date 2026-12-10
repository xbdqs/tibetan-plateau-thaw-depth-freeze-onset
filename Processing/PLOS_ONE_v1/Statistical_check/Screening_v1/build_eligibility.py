"""Audit the archived Zhao Figure 7 sample and Mahan annual pairs."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OBS = HERE.parents[2] / 'Observations'
PATHS = (
    OBS / 'ZhaoFigure7_v1/figure7_same_site_evidence.csv',
    OBS / 'ZhaoFigure7_Persistence_v1/persistence_support.csv',
    OBS / 'zhao_fixed_depth_vwc.csv',
    OBS / 'Mahan_AnnualALT_v1/figure7_annual_alt.csv',
    OBS / 'Mahan_AnnualALT_v1/jja_vwc_coverage.csv',
    OBS / 'Mahan_AnnualALT_v1/matched_years.csv',
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    out = parser.parse_args().output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    source, included, water, mahan, mahan_water, mahan_included = [pd.read_csv(path) for path in PATHS]
    keys = ['station', 'year']
    read_keys = set(source[keys].itertuples(index=False, name=None))
    source['has_exact_prior_alt'] = [(s, y - 1) in read_keys for s, y in source[keys].itertuples(index=False, name=None)]
    predecessor_water = water[['station', 'year', 'jja_days_with_vwc_and_same_depth_temp_above_zero', 'moisture_screen_status']].rename(
        columns={'jja_days_with_vwc_and_same_depth_temp_above_zero': 'antecedent_paired_days', 'moisture_screen_status': 'antecedent_water_status'}).copy()
    predecessor_water['year'] += 1
    source = source.merge(predecessor_water, on=keys, how='left', validate='one_to_one')
    source['primary_exclusion_reason'] = ''
    criteria = (
        (source.fixed_shallow_depth_cm.isna(), 'no_fixed_shallow_layer'),
        (source.fixed_shallow_depth_cm.ne(10), 'fixed_layer_not_10_cm'),
        (source.previous_jja_vwc_m3_m3.isna(), 'antecedent_JJA_10_cm_VWC_unavailable_after_screen'),
        (source[['air_temp_monsoon_jun_aug_c', 'precip_monsoon_jun_aug_mm']].isna().any(axis=1), 'target_JJA_weather_missing'),
        (~source.has_exact_prior_alt, 'exact_prior_Figure_7_ALT_missing'),
    )
    stages = []
    for fail, reason in criteria:
        current = source.primary_exclusion_reason.eq('')
        rejected = current & fail
        source.loc[rejected, 'primary_exclusion_reason'] = reason
        stages.append({'primary_exclusion_reason': reason, 'at_start': int(current.sum()),
                       'excluded_at_stage': int(rejected.sum()), 'retained_after_stage': int((current & ~fail).sum())})
    source['eligible'] = source.primary_exclusion_reason.eq('')
    assert len(source) == 92 and set(source.loc[source.eligible, keys].itertuples(index=False, name=None)) == set(included[keys].itertuples(index=False, name=None))
    source['digitisation_lower_cm'] = (source.figure7_alt_cm_approx - source.graphic_reading_margin_cm).round(3)
    source['digitisation_upper_cm'] = (source.figure7_alt_cm_approx + source.graphic_reading_margin_cm).round(3)
    source['source_doi'] = '10.5194/essd-13-4207-2021'
    source['source_figure_panel'] = 'Fig 7 / ' + source.station
    zhao_fields = [*keys, 'figure7_alt_cm_approx', 'graphic_reading_margin_cm', 'digitisation_lower_cm', 'digitisation_upper_cm', 'source_doi',
                   'source_figure_panel', 'bar_x_pixel', 'bar_top_y_pixel', 'fixed_shallow_depth_cm', 'antecedent_paired_days',
                   'antecedent_water_status', 'has_exact_prior_alt', 'eligible', 'primary_exclusion_reason']
    mahan['has_exact_prior_alt'] = mahan.year.isin(mahan.loc[mahan.figure7_alt_cm_approx.notna(), 'year'] + 1)
    w = mahan_water.loc[mahan_water.depth_cm.eq(10), ['year', 'eligible_days']].copy()
    w['year'] += 1
    mahan = mahan.merge(w.rename(columns={'eligible_days': 'antecedent_paired_days'}), on='year', how='left', validate='one_to_one')
    mahan['primary_exclusion_reason'] = ''
    for reject, name in ((mahan.figure7_alt_cm_approx.isna(), 'target_ALT_not_plotted'),
                         (~mahan.has_exact_prior_alt, 'exact_prior_Figure_7_ALT_missing'),
                         (~mahan.antecedent_paired_days.ge(69), 'antecedent_JJA_10_cm_water_coverage_insufficient')):
        mahan.loc[reject & mahan.primary_exclusion_reason.eq(''), 'primary_exclusion_reason'] = name
    mahan['eligible'] = mahan.primary_exclusion_reason.eq('')
    assert len(mahan) == 11 and set(mahan.loc[mahan.eligible, 'year']) == set(mahan_included.year)
    for filename, table in (('zhao_figure7_digitised_ALT.csv', source[zhao_fields]), ('zhao_sequential_eligibility.csv', pd.DataFrame(stages)),
                            ('mahan_figure7_eligibility.csv', mahan)):
        table.to_csv(out / filename, index=False, mode='x')
    with (out / 'input_hashes.json').open('x', encoding='utf-8') as handle:
        json.dump({p.relative_to(OBS.parent).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in PATHS}, handle, indent=2)
    print(pd.DataFrame(stages).to_string(index=False))
    print(mahan.groupby(['eligible','primary_exclusion_reason']).size().to_string())


if __name__ == '__main__':
    main()