# Data sources

All data used in the article are aggregate, openly licensed and available without credentials. The exact
files read by the code, with retrieval dates and SHA-256 hashes, are listed in `data/MANIFEST.csv`. This note
describes where each series comes from and how it was retrieved.

## England (daily)

| Series | Provider and licence | How it was retrieved | Used for |
|---|---|---|---|
| Heat or sunstroke ED attendances and the expected (baseline) count, England, daily from 7 July 2024 | UK Health Security Agency data dashboard, Emergency Department Syndromic Surveillance System (Open Government Licence) | Dashboard API, theme `climate_and_environment`, sub-theme `seasonal_environmental`, topic `heat-or-sunstroke`, metric `heat-or-sunstroke_syndromic_emergencyDepartment_countsByDay` and its baseline. No key is needed; results are paginated. | Health outcome and excess (observed minus expected) |
| Daily maximum and mean temperature, central England | Met Office Hadley Centre Central England Temperature, HadCET (Open Government Licence) | `https://www.metoffice.gov.uk/hadobs/hadcet/data/` daily totals files | Temperature predictors |
| Day-ahead national surplus and daily peak demand, Great Britain | National Energy System Operator (NESO) historic demand and operating plan data (Open Government Licence) | NESO data portal, package `historic-demand-data`, per-year CSV files | Grid stress variables |
| Apparent temperature and relative humidity at 52.5° N, 1.9° W | ERA5 reanalysis through the Open-Meteo archive API (CC BY 4.0) | `https://archive-api.open-meteo.com/v1/archive` | Humidity sensitivity analysis |
| Hourly 2-m temperature forecasts of the ECMWF IFS 0.25° model at the same point, fixed leads of 1 to 7 days | Open-Meteo Previous Runs API (CC BY 4.0) | Hourly values with valid time and model identifier on every row | Forecast-driven alerts |

The development snapshot of the daily England panel is `results/f4_daily_panel.csv` (data to 28 June 2026).
The 2026 hold-out files in `data/holdout_2026/` were downloaded after the hold-out protocol was committed;
each has a `.meta.json` file with its retrieval time and hash.

## Spain (weekly)

| Series | Provider and licence | How it was retrieved | Used for |
|---|---|---|---|
| Weekly all-cause deaths, Spain, 2015 to 2026 | Eurostat, dataset `demo_r_mwk_ts` (CC BY 4.0) | Eurostat bulk download | Health outcome, Serfling baseline and excess |
| Daily maximum temperature, apparent temperature and relative humidity for Madrid, Barcelona, Valencia and Seville, weighted by population | ERA5 through the Open-Meteo archive API (CC BY 4.0) | Same endpoint as above, one call per city | Temperature predictors |
| National electricity demand, daily, aggregated to weekly peaks | Red Eléctrica de España, REData API (open) | REData API | Grid variable |

The Spanish snapshot is `results/phase10_spain_weekly.csv`.

## Context panel (Supplementary material only)

The fourteen-country panel uses Eurostat weekly deaths and ERA5 temperature for one city per country,
2015 to 2024. It is used only as context for the heat–mortality association. Its raw downloads were not
archived; the aggregate table `results/phase11_multicountry.csv` was produced by the original notebook in
`legacy/`. The same applies to the regional coupling table (`results/phase9_regional_coupling.csv`, UKHSA
regional ED series) and the deprivation table (`results/phase6_equity_by_decile.csv`, ONS weekly deaths by
Index of Multiple Deprivation decile). None of the conclusions of the article depends on these three tables.

## Sources used only by the original submission

The code in `legacy/` also downloaded NHS 111 heat calls and GP in-hours heat consultation rates from the
UKHSA dashboard, national carbon intensity from the GB Carbon Intensity API, ONS weekly deaths by deprivation
decile, and the English Indices of Deprivation 2019. These series are not used in the revised analyses.

## Notes

- NESO demand files can contain forward-dated settlement rows. The loader drops rows after the retrieval date.
- HadCET daily maximum and minimum series start in 1878; the daily mean series starts in 1772.
- The UKHSA baseline series gives the expected count for each day. The health excess is the observed count
  minus this baseline.
