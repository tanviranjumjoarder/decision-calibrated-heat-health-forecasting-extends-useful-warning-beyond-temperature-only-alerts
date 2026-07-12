# F4 — Data Sources Manifest (GB pilot)

Every source below is **Open Government Licence or free public API** — no credentialing.
Status legend: ✅ verified fetch (tested 2026-07-10) · 🟩 open download, loader documented · 🟨 needs free registration / Kaggle "Add Data".

## Daily backbone — fetched over open APIs (no account) ✅

| Layer | Source | Endpoint | Resolution | Verified span |
|---|---|---|---|---|
| Climate | **HadCET** daily mean/min/max (Met Office) | `https://www.metoffice.gov.uk/hadobs/hadcet/data/{meantemp,mintemp,maxtemp}_daily_totals.txt` | daily | mean 1772→now; min/max 1878→now |
| Grid | **NESO Historic Demand** (ND, TSD, England&Wales, embedded wind/solar) | datapackage: `https://api.neso.energy/api/3/action/package_show?id=historic-demand-data` → per-year CSV resources | ½-hourly → daily | 2009 → now |
| Health | **UKHSA dashboard** heat/sunstroke **ED** counts + baseline | `.../topics/heat-or-sunstroke/.../metrics/heat-or-sunstroke_syndromic_emergencyDepartment_countsByDay` | **daily** | **2024-07-07 → present** |
| Health | **UKHSA dashboard** **NHS 111** heat calls + baseline | `.../topics/heat-or-sunburn/.../heat-or-sunburn_syndromic_NHS111triagedcalls_countsByDay` | daily | 2024-07-07 → present |
| Health | **UKHSA dashboard** **GP-in-hours** heat rate | `.../topics/heat-or-sunstroke/.../heat-or-sunstroke_syndromic_GPInHours_rateByDay` | daily | 2024-07-06 → present |
| Carbon | **GB Carbon Intensity API** (national actual gCO₂/kWh) | `https://api.carbonintensity.org.uk/intensity/{from}/{to}` (≤14-day chunks, no auth) | ½-hourly → daily | 2018 → now |

**UKHSA API base:** `https://api.ukhsa-dashboard.data.gov.uk` — theme `climate_and_environment` → sub-theme `seasonal_environmental`. Geography types available: **Nation (England)** and **UKHSA Region** (→ enables the spatial/equity layer N13). No API key. Paginated (`page_size`, `next`).

## Long-history + enrichment — open download, loader documented 🟩

| Layer | Source | How to get | Resolution |
|---|---|---|---|
| Health (mortality) | **ONS weekly deaths** (England & Wales, by age/sex/region/**IMD**) | ONS dataset `weeklyprovisionalfiguresondeathsregisteredinenglandandwales` (xlsx/csv) | weekly, ~2010→ |
| Health (mortality) | **ONS excess mortality during heat-periods (UKHSA)** | ONS dataset `estimatedexcessmortality…heatperiodsenglandukhsa` (xlsx) | per heat-period, 65+ |
| Health (mortality) | **UKHSA Heat Mortality reports** daily heat-associated deaths | report tables (Table 1 = deaths/day by episode; Fig 1 = daily deaths + CET) — extract | daily-in-episode, 2016→ |
| Grid (stress) | **NESO margin / operating reserve (OPMR)** | NESO Data Portal datapackage (de-rated margin / reserve requirement) | daily/settlement |
| Equity | **English Indices of Deprivation 2019 (IMD)** | GOV.UK `english-indices-of-deprivation-2019` / OpenDataCommunities (csv) | LSOA/LA (static) |

## Needs free registration or Kaggle "Add Data" 🟨

| Layer | Source | Access | Why |
|---|---|---|---|
| Climate | **ERA5 / ERA5-HEAT (UTCI)** — humidity, dewpoint, heat index | Kaggle `lviameinhardt/temperature-era5` (Add Data) **or** free CDS API key | HadCET has no humidity; needed for heat-index / UTCI |
| Climate | **HadUK-Grid** gridded/regional daily temp | CEDA free registration | sub-national resolution for spatial coupling (N13) |
| Grid (alt) | GB demand on **Kaggle** | `tomfarnell/national-grid-energy-consumption-2009-2025` (Add Data) | offline alternative if NESO API is slow |

## Binding constraint (from the Phase 0 audit)

- **Daily multi-outcome health** (ED + 111 + GP) exists only **2024-07 → present (~2 summers)** → use **zero/few-shot pretrained TSFMs (N6)**, not from-scratch supervised training, for the daily model.
- **Long-history coupling** (temperature ↔ grid demand ↔ ONS weekly mortality) is modelable **2009–2026**.
- Design implication: a **two-track model** — long-history weekly/annual coupling backbone + a recent daily high-resolution overlay for the compound-day alert (N5).

## Blocked — do NOT plan around (record only)

- **MCC Network** (multi-country mortality) — consortium/membership only.
- **Raw NSSP / ESSENCE / BioSense** (US) — restricted to public-health officials. (US path is Paper 2 anyway.)

## Data-hygiene notes

- NESO 2026 demand CSV can contain forward-dated settlement rows → **cap demand at `today`** before modelling.
- HadCET min/max start 1878 (mean starts 1772) — align on the common window per task.
- UKHSA `baseline*` series give the expected count → build **excess** = observed − baseline for the health-red-day label.
