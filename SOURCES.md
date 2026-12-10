# Data sources and provenance

The original data products are available from the sources below. Repository tables contain the records and covariates used in the analyses. Cite the original data products when reusing them.

| Source | What was used | Access |
| --- | --- | --- |
| Fu et al., Qinghai–Tibet Plateau Permafrost Profiles, version 1 | Annual ALT and ground temperatures at 54 corridor sites, 2001–2020 | [Figshare dataset](https://doi.org/10.6084/m9.figshare.29206613.v1) |
| Zhao et al., Qinghai–Xizang (Tibet) Plateau permafrost synthesis, 2002–2018 | Site observations and annual ALT values digitised from the eight panels of Fig 7 | [TPDC dataset](https://doi.org/10.11888/Geocry.tpdc.271107) · [source paper and figures](https://doi.org/10.5194/essd-13-4207-2021) |
| Zhang et al., Tibet-Obs profile soil moisture and temperature, version 1 | 10 cm and deeper station observations from the Maqu, Naqu and Ngari networks. The analysis treats Ali and Shiquanhe as Ngari subnetworks | [4TU.ResearchData dataset](https://doi.org/10.4121/20141567.v1) · [source paper](https://doi.org/10.5194/essd-14-5513-2022) |
| Wu and Xie, Mahan Mountain relict permafrost site, version 2.0 | Auxiliary soil-water comparison and annual ALT readings | [TPDC dataset](https://doi.org/10.11888/Cryos.tpdc.271838) · [source paper and figures](https://doi.org/10.5194/essd-14-1257-2022) |
| Fu et al., Kaixinling monitoring plots | Published annual ALT for three vegetation plots | [Source paper, Table 3](https://doi.org/10.1016/j.accre.2023.03.004) |
| Yang et al., Third Pole Meteorological Forcing Dataset (TPMFD), 1979–2023 | Station extracts for air temperature and precipitation | [TPDC dataset](https://doi.org/10.11888/Atmos.tpdc.300398) |
| GPCC Precipitation Analysis Monthly Version 2025, 0.50° | Station-matched monthly precipitation for the alternative borehole analysis | [Deutscher Wetterdienst dataset](https://doi.org/10.5676/DWD_GPCC/MONTHLY_V2025_050) |
| Copernicus Climate Change Service, ERA5-Land | The 0–7 cm and 7–28 cm grid soil-water layers at station locations | [Climate Data Store dataset](https://doi.org/10.24381/cds.e2161bac) · [Open-Meteo Historical Weather API used for daily extracts](https://open-meteo.com/en/docs/historical-weather-api) |
| Zhang, Ren and Pan, Integration Dataset of Tibet Plateau Boundary | Physical outline for Fig 1 (TPBoundary_HF) | [TPDC dataset](https://doi.org/10.11888/Geogra.tpdc.270099) |
| Zhu et al., 2022 summer heat wave | Site values in the published Supplementary Information for the separate graphical cross-check | [Source paper and Supplementary Information](https://doi.org/10.1038/s41612-024-00765-4) |

## Processing boundaries

- The corridor monthly temperature and precipitation table in `climate/` covers 1986–2020. Earlier climate values supply lagged covariates for the annual ALT analysis. The project uses the published 1979–2023 TPMFD version identified above.
- The Tibet-Obs daily observations table contains only the positive-temperature paired values needed for JJA at 10 cm and for August at greater depths. Freeze-event indicators and QC flags are in `freeze_up_pairs.csv`. Elevations and spatial keys are extracted into separate analysis fields. The scripts reuse the original network/site codes because they define validation groups.
- The `jja_v1` Tibet-Obs climate table is used for the shallow assessment. The `full_v1` table preserves the original SON, August and September inputs to the depth comparison.
- ERA5-Land extracts use the model explicitly, daily dates in Asia/Shanghai, and nearest-cell selection without elevation downscaling. Relevant Open-Meteo request settings are `models=era5_land`, `cell_selection=nearest`, `elevation=nan`, `timezone=Asia/Shanghai`, and the daily fields `soil_moisture_0_to_7cm_mean` and `soil_moisture_7_to_28cm_mean`. For Tibet-Obs, the daily table covers JJA in 2008–2018. Full-season and field-date-matched means for Zhao and Mahan are archived as paired inputs.
- Numerical analysis and screening start from these archived tables. Re-extracting original high-frequency observations, redigitising the printed panels, and rendering the submission TIFFs are outside the runner.

The selected ERA5-Land extracts contain modified Copernicus Climate Change Service information. The National Tibetan Plateau Data Center provided the TPDC products listed above.
