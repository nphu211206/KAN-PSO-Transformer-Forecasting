# SECTION C: FUTURE FORECAST ARCHIVES RESEARCH & OPERATIONAL SPECIFICATION
## Operational Load & Weather Forecast Archives, Substation Mapping, and Leak-Free Hindcast Methodologies for Power Transformer Dynamic Thermal Rating

**Author**: TS Forecast Hunter (`ts-forecast-hunter`), Swarm Specialist  
**Project**: PSO-TCWavKAN Research Mission  
**Date**: November 2026  
**Document Status**: Official Research Deliverable & Technical Guide (Section C)  
**Target Venue**: Applied Intelligence / IEEE Transactions on Power Delivery / Soft Computing  

---

## 1. Executive Summary & Research Motivation

In power system operations and asset health management, predicting the thermal trajectory (Top-Oil Temperature $\Theta_{\text{TOT}}$ and Hot-Spot Temperature $\Theta_{\text{HST}}$) of large electrical power transformers is essential for **Dynamic Thermal Rating (DTR)**, emergency overload scheduling, and asset loss-of-life mitigation under **IEEE Std C57.91-2011** and **IEC 60076-7**.

### 1.1 The Operational Paradox in Academic Time-Series Benchmarks
Extensive prior art (including ETT benchmarks ETTh1, ETTh2, ETTm1, ETTm2) suffers from two fundamental operational evaluation flaws:
1. **Univariate Isolation**: Predicting future oil temperature purely from past oil temperature ($y_{t+1:t+H} = f(y_{t-L+1:t})$) ignores the primary physical drivers: electrical loading current $I(t)$ and ambient temperature $\Theta_A(t)$.
2. **Oracle Exogenous Leakage (Lookahead Bias)**: In multivariate formulations, academic studies routinely feed *ground-truth future ambient temperature* and *ground-truth future electrical load* into the forecasting model at inference time ($y_{t+h} = f(\text{past}, L_{t+h}^{\text{true}}, \Theta_{A, t+h}^{\text{true}})$). In a real utility dispatch center, **ground truth future weather and load do not exist**. Dispatchers and predictive DTR algorithms only have access to:
   - **Numerical Weather Prediction (NWP) Operational Forecasts** (e.g., NOAA HRRR, NOAA GFS, ECMWF IFS, DWD ICON).
   - **Transmission System Operator (TSO) Day-Ahead / Intraday Load Forecasts** (e.g., CAISO OASIS, ERCOT MTLF, PJM, ENTSO-E Transparency Platform, RTE eco2mix).

### 1.2 Mandate of this Specification
This document delivers the complete operational architecture for Section C:
1. **Operational Weather Forecast Archives**: Exact data sources, AWS Open Data S3 buckets, APIs, schemas, and Python extraction scripts for NOAA HRRR, NOAA GFS, ECMWF IFS, DWD ICON, and Open-Meteo Single Runs.
2. **Operational TSO Load Forecast Archives**: Free public APIs, schemas, and extraction scripts for ENTSO-E Transparency Platform (Article 10.1 / 14.1), RTE eco2mix, CAISO OASIS (`SLD_FCST`), ERCOT, PJM, and AEMO NEMWEB.
3. **Substation & Transformer Zone Mapping**: Methodologies to bridge the spatial scale gap between regional TSO bidding zones (GW/MW) and physical substation power transformers (MVA/A), utilizing open DSO datasets (e.g. UK Power Networks Primary Substation Transformer Load).
4. **Leak-Free Rolling-Origin Hindcast Methodology**: Mathematical formulation of the Point-in-Time (PiT) causality invariant, accounting for dissemination latency, local-instance scaling, and calibrated synthetic NWP error injection when historical operational archives are unavailable.

---

## 2. Operational Weather Forecast Archives (NWP)

A valid operational weather forecast archive must preserve five immutable temporal/provenance dimensions:
$$\mathcal{M}_{\text{NWP}} = \langle \text{model\_version}, t_{\text{issue}}, t_{\text{valid}}, h, \mathbf{w}_{t_{\text{valid}} | t_{\text{issue}}} \rangle$$
where $t_{\text{issue}}$ is the model cycle initialization timestamp, $h$ is forecast lead time ($h = t_{\text{valid}} - t_{\text{issue}}$), and $\mathbf{w}$ contains meteorological variables ($2\text{m}$ temperature, solar radiation, wind speed).

### 2.1 NOAA HRRR (High-Resolution Rapid Refresh)
The High-Resolution Rapid Refresh (HRRR) is NOAA's flagship convection-allowing, 3-km atmospheric model covering the Contiguous United States (CONUS), assimilating radar and surface telemetry hourly.

* **Spatial Resolution**: 3 km grid across CONUS.
* **Temporal Update Cycle**: Hourly runs (00Z, 01Z, ..., 23Z).
* **Forecast Horizons**:
  - Standard hourly runs: Forecast lead time $h \in [0, 18]$ hours.
  - Deep cycle runs (00Z, 06Z, 12Z, 18Z): Extended lead time $h \in [0, 48]$ hours.
* **Key Thermal Driver Variables**:
  - `TMP:2 m above ground` ($2\text{m}$ dry-bulb temperature in Kelvin, $\Theta_A$).
  - `DSWRF:surface` (Downward shortwave solar radiation flux in $\text{W/m}^2$, driving direct solar heating of transformer tanks).
  - `UGRD:10 m above ground` and `VGRD:10 m above ground` (Wind speed components, driving forced convective cooling).
* **Public Cloud Archive Locations**:
  - **AWS Open Data (Free, No Auth)**: `s3://noaa-hrrr-bdp-pds/`
  - **Google Cloud Storage (Free)**: `gs://high-resolution-rapid-refresh/`
  - **NOAA NOMADS**: `https://nomads.ncep.noaa.gov/pub/data/nccf/com/hrrr/prod/`
* **File Naming & Index Structure**:
  ```text
  s3://noaa-hrrr-bdp-pds/hrrr.YYYYMMDD/conus/hrrr.t{HH}z.wrfsfcf{fxx}.grib2
  s3://noaa-hrrr-bdp-pds/hrrr.YYYYMMDD/conus/hrrr.t{HH}z.wrfsfcf{fxx}.grib2.idx
  ```
  *(Crucial Optimization)*: The `.idx` index file allows HTTP/S3 Range Requests, downloading only the single byte-range corresponding to `TMP:2 m above ground` (~150 KB per step) rather than the entire 150 MB GRIB2 file!
* **Python Tooling**: `herbie-data` (`pip install herbie-data[wgrib2]`).

### 2.2 NOAA GFS (Global Forecast System)
For medium-range horizons ($H \in [24, 720]$ hours / 1 to 30 days):
* **Spatial Resolution**: $0.25^\circ \times 0.25^\circ$ global latitude/longitude grid (~28 km).
* **Temporal Update Cycle**: 4 cycles daily (00Z, 06Z, 12Z, 18Z).
* **Forecast Horizons**: Hourly steps out to 120 hours; 3-hourly steps from 120 to 384 hours.
* **Public Cloud Archive Location**:
  - **AWS Open Data**: `s3://noaa-gfs-bdp-pds/`
  - Path: `s3://noaa-gfs-bdp-pds/gfs.YYYYMMDD/{HH}/atmos/gfs.t{HH}z.pgrb2.0p25.f{fxx}`
* **Python Tooling**: `herbie-data` (`Herbie(date, model='gfs', product='pgrb2.0p25', fxx=h)`).

### 2.3 ECMWF IFS (Integrated Forecasting System Open Data)
* **Access**: ECMWF Open Data program (launched 2022).
* **Spatial Resolution**: $0.4^\circ$ global grid.
* **Temporal Cycles**: 00Z and 12Z operational cycles.
* **Forecast Horizons**: 0 to 240 hours (steps of 3h out to 144h, then 6h).
* **Variables**: `2t` ($2\text{m}$ temperature), `10u`/`10v` (wind), `ssrd` (surface solar radiation downwards).
* **Archive Endpoint**: AWS Open Data `s3://ecmwf-forecasts/` and European Weather Cloud.
* **Python Tooling**: `ecmwf-opendata` (`pip install ecmwf-opendata`).

### 2.4 DWD ICON (Deutscher Wetterdienst)
* **Models**: ICON Global ($13\text{ km}$), ICON-EU ($7\text{ km}$), ICON-D2 ($2.2\text{ km}$, Central Europe).
* **Temporal Cycles**: ICON-D2 runs every 3 hours (00Z, 03Z, ..., 21Z) out to 27 or 45 hours.
* **Archive Endpoint**: `https://opendata.dwd.de/weather/nwp/icon/` and AWS Open Data bucket `s3://dwd-icon-pds/`.

### 2.5 Open-Meteo Operational Forecast APIs (Zero-Auth / Instant Access)
Open-Meteo provides the most accessible, high-performance programmatic interface to historical operational forecasts without parsing multi-gigabyte GRIB2 files:
1. **Single Runs API (`https://single-runs-api.open-meteo.com/v1/forecast`)**:
   - Accesses the exact, unmodified operational run initialized at a specific UTC timestamp.
   - Example query:
     `https://single-runs-api.open-meteo.com/v1/forecast?latitude=52.52&longitude=13.41&hourly=temperature_2m,direct_normal_irradiance&models=icon_seamless&run=2024-06-01T00:00`
2. **Previous Model Runs API (Lead-Time Offsets)**:
   - Queries historical predictions generated at fixed lead-time horizons ($1$ to $7$ days prior).
   - Parameters: `temperature_2m_previous_day1`, `temperature_2m_previous_day2`, up to `temperature_2m_previous_day7`.
3. **Historical Forecast API (`https://historical-forecast-api.open-meteo.com/v1/forecast`)**:
   - Continuous time series of operational NWP forecasts stitched together chronologically from 2022 onwards, preserving the exact operational predictions available prior to target occurrence.

---

## 3. Operational TSO Day-Ahead & Intraday Load Forecast Archives

Power transformer winding and core heating are driven by the electrical loading current ratio $K(t) = I(t) / I_{\text{rated}}$. In power dispatch operations, future load is determined by Transmission System Operator (TSO) and Regional Transmission Organization (RTO) day-ahead and intraday load forecasting engines.

### 3.1 Overview of Open TSO Forecast Archives

| Grid Operator | Geographic Area | Report / Service | Horizon / Resolution | Historical Archive | Access Method / Token |
|:---|:---|:---|:---|:---|:---|
| **ENTSO-E** | 35+ European Countries | Transparency Platform (Art. 10.1 DA Load Forecast) | Day-Ahead (D-1), 15m/60m | 2015 – Present | Free REST API (`entsoe-py`, API token required) |
| **RTE France** | France (National & 12 Regions) | eco2mix (J-1 & J Forecasts) | Day-Ahead & Intraday, 15m/30m | 2012 – Present | Open Data Soft API (ODRÉ, No token required) |
| **CAISO** | California (USA) | OASIS `SLD_FCST` (System Load Forecast) | DAM (Day-Ahead), 2DA, 7DA, RTM (15m/5m) | 2014 – Present | Direct REST API / CSV Zip (No token required) |
| **ERCOT** | Texas (USA) | Mid-Term Load Forecast (MTLF) by Weather Zone | Hourly out to 168 hours (7 days) | 2010 – Present | Public MIS Archives / `gridstatus` |
| **PJM** | 13 Eastern US States + DC | Day-Ahead Hourly Load Forecast by Zone | 7-day hourly forecast, daily runs | 2012 – Present | PJM Data Miner 2 / `gridstatus` |
| **AEMO** | National Electricity Market (Australia) | NEMWEB Pre-dispatch (P30 / P5 / Day-Ahead) | 30-min & 5-min dispatch forecast | 2009 – Present | NEMWEB Public CSV Archives / `open-nem` |

### 3.2 ENTSO-E Transparency Platform (Europe)
Under Regulation (EU) No 543/2013, European TSOs must publish:
* **Article 10.1**: Day-Ahead Total Load Forecast for each bidding zone for each market time unit ($15\text{ min}$ or $60\text{ min}$) for the following day, published no later than two hours before the day-ahead market gate closure (i.e. by 10:00 or 12:00 CET on D-1).
* **Article 14.1 / 16.1**: Intraday load updates.
* **Article 6.1**: Actual Total Load (measured realization).
* **Python API Query (`entsoe-py`)**:
  ```python
  from entsoe import EntsoePandasClient
  import pandas as pd

  client = EntsoePandasClient(api_key="YOUR_FREE_API_TOKEN")
  start = pd.Timestamp("2024-01-01", tz="Europe/Berlin")
  end = pd.Timestamp("2024-01-07", tz="Europe/Berlin")

  # Day-Ahead Load Forecast per bidding zone (e.g. Germany-Luxembourg)
  df_fcst = client.query_load_forecast("DE_LU", start=start, end=end)
  # Actual realized load for direct verification
  df_actual = client.query_load("DE_LU", start=start, end=end)
  ```

### 3.3 RTE France eco2mix (Open Data Réseaux Énergies - ODRÉ)
* **Dataset**: Real-time electricity consumption and Day-Ahead / Intraday forecasts (`eco2mix-national-tr` and `eco2mix-regional-tr`).
* **Fields**: `prevision_j1` (Day-Ahead forecast in MW), `prevision_j` (Intraday forecast in MW), `consommation` (Actual consumption in MW).
* **API Access (No Key Required)**:
  `https://odre.opendatasoft.com/api/v2/catalog/datasets/eco2mix-national-tr/records?where=date_heure>=date'2024-01-01'&order_by=date_heure&limit=100`

### 3.4 CAISO OASIS API (California ISO)
* **Endpoint**: `https://oasis.caiso.com/oasisapi/SingleZip`
* **Query Parameters**:
  - `queryname=SLD_FCST`: California Demand Forecast.
  - `market_run_id=DAM`: Day-Ahead Market (or `2DA`, `7DA`, `RTM`).
  - `startdate=YYYYMMDD`, `enddate=YYYYMMDD`.
  - `resultformat=6`: Returns a ZIP file containing standard CSV text.
* **Fields**: `INTERVAL_START_GMT`, `INTERVAL_END_GMT`, `TAC_AREA_NAME` (`PGE`, `SCE`, `SDGE`, `VEA`), `SYS_FCST_DA_MW`.
* **Zero Authentication Required**: Open public access for programmatic research.

### 3.5 Unified Access via `gridstatus`
The open-source Python library `gridstatus` provides a unified abstraction across all major US ISOs:
```python
import gridstatus

caiso = gridstatus.CAISO()
ercot = gridstatus.Ercot()
pjm = gridstatus.PJM()

# Universal API method
df_caiso = caiso.get_load_forecast("2024-06-01")
df_ercot = ercot.get_load_forecast("2024-06-01")
df_pjm = pjm.get_load_forecast("2024-06-01")
```

---

## 4. Substation & Transformer Zone Mapping

A major engineering challenge in operational DTR research is the **spatial granularity mismatch**:
- TSO forecasts are regional/zonal (covering tens of thousands of square kilometers, aggregated in gigawatts).
- Physical power transformers operate at specific substation nodes (stepping down voltage, e.g. 400kV/110kV or 33kV/11kV, rated in tens of MVA).

### 4.1 Real-World Substation Datasets
To bridge this gap, real-world utility distribution networks provide substation and transformer-level operational telemetry:
1. **UK Power Networks (UKPN) Open Data Portal**:
   - **Primary Substation Transformer Load Datasets**: Measured half-hourly active power (MW) and reactive power (MVAr) across hundreds of individual primary transformers identified by unique `tx_id`.
   - **Long-Term Development Statements (LTDS Table 3a)**: Provides physical transformer attributes: nameplate MVA rating, firm capacity, voltage levels ($33\text{ kV} / 11\text{ kV}$), and winding configurations.
   - **Distribution Area Polygons**: Geospatial shapefiles connecting primary substation service areas to local postcodes and regional grid supply points (GSPs).
2. **Open Power System Data (OPSD)**:
   - Harmonized European grid time-series cross-referencing national TSO load with regional distribution boundaries.

### 4.2 Zonal-to-Substation Downscaling Methodologies
To construct operational load forecasts for an individual physical transformer $\text{tx}$ located in bidding zone $\mathcal{Z}$, three rigorous methodologies exist:

#### Method A: Dynamic Participation Factor (Top-Down Downscaling)
For transformer $\text{tx}$ inside zone $\mathcal{Z}$:
$$\hat{L}_{\text{tx}, t+h | t} = \alpha_{\text{tx}}(h, \text{ToD}, \text{DoW}) \cdot \hat{L}_{\mathcal{Z}, t+h | t}^{\text{TSO}}$$
where participation factor $\alpha_{\text{tx}}$ is estimated from historical lookback telemetry without lookahead bias:
$$\alpha_{\text{tx}}(h, d, w) = \frac{\sum_{\tau \in \mathcal{H}_t(d, w)} L_{\text{tx}, \tau}}{\sum_{\tau \in \mathcal{H}_t(d, w)} L_{\mathcal{Z}, \tau}}$$
where $\mathcal{H}_t(d, w)$ denotes historical timestamps prior to cutoff $t$ matching the target hour-of-day $d$ and day-of-week $w$.

#### Method B: Multirate Autoregressive Transfer Model (Hybrid Exogenous)
The local transformer load is modeled as a function of its own recent SCADA history, conditioned on the regional TSO day-ahead forecast and NWP ambient temperature:
$$\hat{L}_{\text{tx}, t+h | t} = \sum_{i=0}^{p} \phi_i L_{\text{tx}, t-i} + \sum_{j=1}^{h} \beta_j \hat{L}_{\mathcal{Z}, t+j | t}^{\text{TSO}} + \sum_{k=1}^h \gamma_k \hat{\Theta}_{A, t+k | t}^{\text{NWP}} + \epsilon_{t+h}$$
This formulation guarantees that local industrial shifts (e.g. factory load shedding) are captured by the autoregressive lags $\phi_i$, while macro-weather and grid-wide peak demands are guided by the external forecast anchors.

---

## 5. Methodologies to Construct Strictly Leak-Free Rolling-Origin Hindcasts

To validate time-series forecasting models (such as `PSO-TCWavKAN`, `NLinear`, `PatchTST`, `iTransformer`) in an operationally faithful manner, empirical backtesting must strictly eliminate all forms of **lookahead bias** and **temporal leakage**.

### 5.1 The Point-in-Time (PiT) Operational Causality Invariant
At any evaluation origin $t$, an operational decision-maker or digital twin has an information set $\mathcal{I}_t$. A model $\mathcal{F}_{\theta_t}$ generating predictions for horizon $h \in [1, H]$:
$$\hat{\mathbf{y}}_{t+1:t+H | t} = \mathcal{F}_{\theta_t}(\mathcal{I}_t)$$
is strictly **leak-free** if and only if:
$$\mathcal{I}_t = \left\{ \mathbf{y}_{\tau} \right\}_{\tau \le t - \delta_{\text{scada}}} \cup \left\{ \mathbf{x}_{\tau}^{\text{hist}} \right\}_{\tau \le t - \delta_{\text{scada}}} \cup \left\{ \hat{\mathbf{w}}_{t+k | t_{\text{nwp}}} \right\}_{k=1}^H \cup \left\{ \hat{L}_{t+k | t_{\text{tso}}} \right\}_{k=1}^H$$
subject to the operational timing constraints:
$$t_{\text{nwp}} + \Delta_{\text{latency}}^{\text{nwp}} \le t, \qquad t_{\text{tso}} + \Delta_{\text{latency}}^{\text{tso}} \le t$$
where:
- $\delta_{\text{scada}}$: Telemetry ingestion delay (typically $0$ to $5$ minutes).
- $\Delta_{\text{latency}}^{\text{nwp}}$: NWP run completion and cloud publication latency:
  * NOAA HRRR: $\sim 60\text{ minutes}$ (e.g., the 12:00Z cycle finishes processing and becomes available on AWS at $\approx 13:00\text{Z}$).
  * NOAA GFS: $\sim 210\text{ minutes}$ ($3.5\text{ hours}$; the 00:00Z cycle becomes available at $\approx 03:30\text{Z}$).
  * ECMWF IFS: $\sim 270\text{ minutes}$ ($4.5\text{ hours}$).
- $\Delta_{\text{latency}}^{\text{tso}}$: Market clearing and gate closure publication schedule (e.g., ENTSO-E Day-Ahead published at 12:00 CET on D-1; CAISO DAM published at 13:00 PST on D-1).

### 5.2 The 4 Fatal Leakage Traps in Time-Series Benchmarking

```
❌ TRAP 1: Global Dataset-Wide Normalization
[ Train Set | Val Set | Test Set ]  <--- Scaler fitted on FULL dataset
Result: Test set mean and variance leak into training representations.
✅ REMEDY: Fit scaler strictly on Train, or compute Local Lookback Statistics (RevIN).

❌ TRAP 2: Using Atmospheric Reanalysis (ERA5) as Future Weather
ERA5 uses 4D-Var data assimilation incorporating future observations.
Result: Zero forecast error, zero lead-time degradation; artificially boosts model scores.
✅ REMEDY: Ingest operational NWP runs (HRRR/GFS/ICON) or inject calibrated lead-time error.

❌ TRAP 3: Contemporaneous Ground-Truth Exogenous Features
y_{t+h} = f(y_{1:t}, Load_{t+h}^{true}, Ambient_{t+h}^{true})
Result: In production, ground-truth load and weather at t+h are unknown.
✅ REMEDY: Feed ONLY operational forecasts issued prior to origin t.

❌ TRAP 4: Un-Purged Sliding Window Partitioning
Extracting (L+H) windows before splitting into Train/Val/Test.
Result: The last L training samples overlap in time with validation targets.
✅ REMEDY: Split the raw 1D timeline first; extract windows strictly within partition boundaries.
```

### 5.3 Calibrated Synthetic Hindcast Protocol (Error Injection on Reanalysis)
When operational NWP archive records are unavailable for a specific historical substation recording period, feeding raw ERA5 reanalysis introduces optimistic bias. To create a **statistically faithful synthetic operational hindcast**, we inject a lead-time-dependent, auto-correlated error process:

$$\hat{\Theta}_A(t+h | t) = \Theta_A^{\text{true}}(t+h) + \epsilon_h(t)$$
where the forecast error $\epsilon_h(t)$ is generated via a first-order autoregressive process across forecast lead steps $h \in [1, H]$:
$$\epsilon_h(t) = \rho_h \, \epsilon_{h-1}(t) + \sqrt{1 - \rho_h^2} \, \sigma(h) \, \xi_h(t), \quad \xi_h(t) \sim \mathcal{N}(0, 1)$$
with initial boundary $\epsilon_1(t) \sim \mathcal{N}(0, \sigma(1)^2)$, lag-1 persistence $\rho_h \approx 0.85$, and error standard deviation $\sigma(h)$ strictly calibrated to empirical NWP verification scores (e.g. NOAA HRRR / GFS verification reports):
$$\sigma(h) = \sigma_0 + \alpha \cdot h^{\beta}$$
Typical parameter calibration for $2\text{m}$ temperature:
- $\sigma_0 = 0.8^\circ\text{C}$ (instantaneous analysis error).
- $\alpha = 0.25^\circ\text{C}$, $\beta = 0.65$.
- Resulting RMSE: $\sigma(1) \approx 1.05^\circ\text{C}$, $\sigma(6) \approx 1.6^\circ\text{C}$, $\sigma(24) \approx 2.8^\circ\text{C}$, $\sigma(48) \approx 3.7^\circ\text{C}$.

This synthetic hindcast replicates the exact statistical dispersion, uncertainty growth, and temporal autocorrelation of live operational weather forecasts, guaranteeing that evaluated models develop robust invariance to exogenous forecast noise.

---

## 6. Implementation Architecture & Data Downloader Interface

To support `@data-downloader` in harvesting and verifying operational archives, three production-ready Python modules are provided in `scripts/forecast_archives/`:

1. `fetch_weather_forecasts.py`:
   - Interfaces with Open-Meteo Single Runs API and NOAA Herbie library.
   - Extracts $2\text{m}$ temperature, solar radiation, and wind components.
   - Preserves `issue_time`, `valid_time`, `lead_time`, and `model_name`.
2. `fetch_tso_load_forecasts.py`:
   - Implements automated harvesting from CAISO OASIS (`SLD_FCST`), ENTSO-E Transparency Platform, and `gridstatus`.
   - Structures output into standard columnar schema: `[timestamp_utc, issue_time_utc, lead_hours, zone_id, forecast_mw, actual_mw]`.
3. `leak_free_rolling_hindcast.py`:
   - Production-ready rolling-origin evaluation harness.
   - Enforces point-in-time causality, dissemination latency buffers, and strictly isolated local normalization.
   - Includes the calibrated synthetic NWP error injection engine for testing under realistic weather forecast uncertainty.

---

## 7. Actionable Recommendations for Manuscript Integration

1. **Section 4 (Empirical Setup & Benchmarking)**:
   Explicitly contrast univariate benchmarks with operational multivariate benchmarks. Define the information set $\mathcal{I}_t$ using Equation (1) to demonstrate to reviewers that the study adheres to the highest standard of empirical honesty and zero lookahead bias.
2. **Section 5 (Dynamic Thermal Rating & IEEE Std C57.91-2011)**:
   Incorporate the operational weather forecast uncertainty analysis. Show how wavelet bases in `PSO-TCWavKAN` filter high-frequency sensor noise while responding dynamically to Day-Ahead load forecast steps and diurnal solar irradiance peaks.
3. **Open-Source Artifacts**:
   Publish the `scripts/forecast_archives/` pipeline alongside the submission code repository to establish reproducibility on public cloud archives (AWS Open Data and CAISO OASIS).
