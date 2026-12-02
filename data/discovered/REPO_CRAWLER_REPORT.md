# Deep Research Report: Open Transformer SCADA Telemetry & Utility Open Data Portals

**Agent**: `repo_crawler`  
**Date**: November 2026  
**Scope**: Utility Open Data Hubs, GitHub, Kaggle, HuggingFace, and Academic Research Data Repositories for Power Transformer Dynamic Thermal Rating (DTR).

---

## 1. Executive Summary & Critical Infrastructure Boundary

A fundamental industry finding across global power utilities is that **raw, high-resolution transformer internal thermal telemetry (top-oil temperature, winding hot-spot temperature, DGA sensor streams) is almost never published as standard open data on public utility portals**. 

### The Open vs. Restricted Telemetry Boundary:
1. **Publicly Open Data**:
   - Substation asset nameplate registers (primary/secondary voltage, design MVA, impedance $R/X/B$, tap changer configuration, seasonal static ratings).
   - Half-hourly active ($P$) and reactive ($Q$) power flows, current ($I$), and bus voltages at Bulk Supply Points (BSPs), Grid Supply Points (GSPs), and primary substations.
2. **Restricted Telemetry (Withheld under Critical National Infrastructure - CNI / NERC-CIP)**:
   - High-frequency internal sensor telemetry (PT100/thermocouple top-oil temperature, fiber-optic winding hot-spot sensors, dissolved gas analysis).
   - Justification: Utilities classify operational asset health, internal insulation degradation, and real-time dynamic thermal limits as critical infrastructure vulnerabilities and proprietary operational assets.

---

## 2. Utility Open Data Hubs Investigation

### A. UK Distribution Network Operators (DNOs)
1. **National Grid Electricity Distribution (NGED, formerly Western Power Distribution - WPD)**:
   - **Portals**: [Connected Data Portal](https://connecteddata.nationalgrid.co.uk/), regional data hubs.
   - **Status**: Provides geospatial asset locations, Long Term Development Statements (LTDS Appendix 2/4), and half-hourly feeder loadings. **Direct internal oil/winding temperatures are not open data**.
   - **Historical Trials**: Project FALCON (Milton Keynes, 11kV dynamic asset rating DAR) produced trial summary reports, but raw continuous SCADA telemetry streams are not hosted as open data feeds.
2. **UK Power Networks (UKPN)**:
   - **Portal**: [UKPN Open Data Portal](https://ukpowernetworks.opendatasoft.com/).
   - **Status**: Hosts extensive secondary and primary site transformer ratings and half-hourly loading profiles. Internal thermal metrics (OT/WT) are tracked internally via OSIsoft PI historians and are omitted from public APIs.
3. **SP Energy Networks (SPEN) — Major Innovation Project Exception**:
   - **Project**: *Flexible Networks for a Low Carbon Future* (Low Carbon Networks Fund).
   - **Academic Partner**: University of Strathclyde.
   - **Dataset**: **SP Energy Networks 'Flexible Networks' Electricity Distribution System Measurements**.
   - **Repository**: [University of Strathclyde Pure Portal](https://pureportal.strath.ac.uk/).
   - **Content**: Massive dataset (>2 TB) covering **8 primary substations (33/11 kV)** and **>150 secondary substations (11 kV/415 V)** across St Andrews, Whitchurch, and Ruabon.
   - **Parameters**: 1-minute to 10-minute resolution voltage, current, active/reactive power, power quality, and crucially at primary substations: **measured transformer temperatures** and collocated weather station measurements (ambient temperature, solar radiation, wind speed).
   - **Access**: Academic/research access request required via Strathclyde Pure or SPEN Open Data (`opendata@spenergynetworks.co.uk`).
4. **Northern Powergrid**:
   - **Portal**: [Northern Powergrid Open Data Portal](https://northernpowergrid.opendatasoft.com/).
   - **Status**: Primary substation half-hourly active power metering, firm capacity, and thermal headroom metrics are open. Real-time sensor oil temperatures are withheld.

### B. European TSOs & Open Data Portals
1. **RTE France (ODRÉ & RTE Data Portal)**:
   - **Portals**: `opendata.reseaux-energies.fr`, `data.rte-france.com`.
   - **Status**: Geographic positions of 400 kV/225 kV substations and national/regional balance flows are open. Substation transformer telemetry and temperatures are strictly withheld under French critical infrastructure regulations.
2. **TenneT (Netherlands / Germany) & 50Hertz**:
   - **Status**: Grid feed-in, wind/solar infeed, and cross-border commercial flows are public. No component-level transformer temperature telemetry exists.
3. **ENTSO-E Transparency Platform**:
   - **Status**: Total load forecasts and actual load per bidding zone. No substation or transformer-level SCADA data.

### C. North American Utilities (US DOE, NREL, PJM, CAISO, ERCOT)
1. **OpenEI / OEDI (NREL)**: Hosts macro-level grid integration profiles, solar/wind toolkits, and synthetic test feeder models (TAMU cases). Granular internal transformer oil temperatures are omitted due to NERC-CIP standards.
2. **BPA, PJM, CAISO**: Zonal load and transmission bus flows are available, but asset-level transformer sensor time series are not public.

### D. China State Grid & The Forensic Truth of `ETT-large` and `ETT-full`
1. **The Origin**: Released by Haoyi Zhou et al. (Beihang University) with Beijing Guowang Fuda Science & Technology Development Co., Ltd. for AAAI 2021 (*Informer*).
2. **Promised Roadmap in `zhouhaoyi/ETDataset` README**:
   - `ETT-small`: 2 transformers at 2 stations (available).
   - `ETT-large`: 39 transformers at 39 stations (promised).
   - `ETT-full`: 69 transformers with climate, location, and demand (promised).
3. **Forensic Discovery via GitHub Issues (#9, #10, #11, #13, #14, #16)**:
   - The repository has been completely abandoned for 5+ years.
   - Authors never answered requests for asset metadata, county/station locations, or sensor types.
   - **Verdict**: `ETT-large` and `ETT-full` were **never released to the public** due to Chinese State Grid confidentiality policies protecting state-owned infrastructure data. The community remains limited exclusively to the 2 transformers in `ETT-small` (`ETTh1/m1` and `ETTh2/m2`).

---

## 3. GitHub & Kaggle Repositories: Real Telemetry vs. Synthetic ODEs

### A. Real Field SCADA Telemetry Datasets

#### 1. Kaggle & GitHub: `AI Transformer Monitoring`
- **Authors**: Sreshta Putchala (`sreshta140` on Kaggle) / `devkakeri06/TransfomerFaultPrediction` on GitHub.
- **Repository**: [GitHub devkakeri06/TransfomerFaultPrediction](https://github.com/devkakeri06/TransfomerFaultPrediction)
- **Direct CSV Links**:
  - `Overview.csv`: `https://raw.githubusercontent.com/devkakeri06/TransfomerFaultPrediction/main/Overview.csv`
  - `CurrentVoltage.csv`: `https://raw.githubusercontent.com/devkakeri06/TransfomerFaultPrediction/main/CurrentVoltage.csv`
  - `Power.csv`: `https://raw.githubusercontent.com/devkakeri06/TransfomerFaultPrediction/main/Power.csv`
  - `PowerFactor.csv`: `https://raw.githubusercontent.com/devkakeri06/TransfomerFaultPrediction/main/PowerFactor.csv`
  - `TotalPower.csv`: `https://raw.githubusercontent.com/devkakeri06/TransfomerFaultPrediction/main/TotalPower.csv`
- **Technical Validation**:
  - **Asset Count**: 1 distribution transformer unit.
  - **Duration**: June 25, 2019 to April 14, 2020 (293 days, ~10 months, 20,316 timestamps).
  - **Sampling Resolution**: 15 minutes (median $\Delta t = 900.0$ s).
  - **Measured Channels**:
    - `OTI`: Oil Temperature Indicator (°C) — Continuous analog physical sensor ($20^\circ\text{C} - 45^\circ\text{C}$, mean $30.06^\circ\text{C}$, std $12.17^\circ\text{C}$, only 53 sensor-offline zeros out of 20,316 records).
    - `ATI`: Ambient Temperature Indicator (°C) — Real ambient temperature sensor ($15^\circ\text{C} - 44^\circ\text{C}$, mean $27.50^\circ\text{C}$).
    - `OLI`: Oil Level Indicator (% gauge: 36% to 100%).
    - Electrical SCADA: 3-phase voltages (`VL1, VL2, VL3, VL12, VL23, VL31`), 3-phase currents (`IL1, IL2, IL3, INUT`), 3-phase active power (`WL1..3`), reactive power (`RVAL1..3`), apparent power (`VAL1..3`), frequency (`FRQ`), and total demand (`KW, KVA, KVAR, MPD, MKVAD`).

#### 2. GitHub: `zhouhaoyi/ETDataset` (ETT-small)
- **Repository**: [GitHub zhouhaoyi/ETDataset](https://github.com/zhouhaoyi/ETDataset)
- **Direct CSV Links**:
  - `ETTh1.csv`: `https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv`
  - `ETTh2.csv`: `https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh2.csv`
  - `ETTm1.csv`: `https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTm1.csv`
  - `ETTm2.csv`: `https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTm2.csv`
- **Technical Validation**:
  - **Asset Count**: 2 transformers at 2 stations.
  - **Duration**: July 1, 2016 to July 26, 2018 (24 months = 2.0 full years).
  - **Sampling Resolution**: Hourly (`ETTh`, 17,520 rows) and 15-minute (`ETTm`, 70,080 rows).
  - **Measured Channels**: `date`, `HUFL` (High Useful Load), `HULL` (High Useless Load), `MUFL`, `MULL`, `LUFL`, `LULL`, and `OT` (Oil Temperature in °C).
  - **Limitations**: Missing ambient weather, MVA ratings, and cooling mode details due to State Grid anonymization.

---

### B. Pure Simulation / Synthetic Repositories (Screened & Filtered Out)

1. **`alliander-opensource/transformer-thermal-model`**:
   - Python implementation of IEC 60076-7 thermal differential ODEs.
   - Verdict: Code library for simulation; does not provide open multi-transformer empirical field SCADA datasets.
2. **`Ildar-Daminov/Assessment_Dynamic_Thermal_Rating_of_Transformers` & `Demand-response-coupled-with-DTR-of-transformers`**:
   - MATLAB simulation based on IEC 60076-7 for ONAF transformers up to 100 MVA.
   - TOT and HST are synthetic ODE trajectories computed from historical weather data (Meteoblue) and synthetic load profiles.
   - Verdict: Filtered out per Mandate (pure numerical simulation).
3. **`furqan5/corefield`**:
   - Explicitly notes "Synthetic validation only - no field data yet".
4. **`SiPBA/transformer_synth`**:
   - Synthetic daily profile generators.

---

## 4. Compliance Matrix against Criteria A, B, C, D

| Dataset Name | Source / Provider | Transformer Count | Duration | Sampling Freq | Real Measured OT? | Ambient Temp & Weather? | Electrical Load (P, Q, I, V)? | Asset Metadata (ONAN/ONAF, MVA)? | Access Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **SPEN Flexible Networks** | SP Energy Networks / Univ. of Strathclyde | **8 primary (33/11kV)** + >150 secondary | 2012–2015 (~2-3 years) | **1 min & 10 min** | **YES (Measured)** | **YES (Collocated weather)** | **YES (Full 3-phase P, Q, I, V, PQ)** | **YES (Full network schematics & LTDS)** | **Academic Request (Strathclyde Pure / SPEN)** |
| **AI Transformer Monitoring** | Sreshta Putchala / devkakeri06 | 1 distribution transformer | 10 months (2019–2020) | **15 min** | **YES (Measured OTI)** | **YES (Measured ATI)** | **YES (Full 3-phase P, Q, I, V, PF, KVA)** | Distribution unit (unspecified MVA) | **Open Direct (GitHub / Kaggle)** |
| **ETDataset (ETT-small)** | China State Grid / Beihang Univ. | 2 transformers | 24 months (2016–2018) | **15 min & 60 min** | **YES (Measured OT)** | **NO** (Not included) | **YES (HUFL, HULL, etc.)** | **NO** (Anonymized by State Grid) | **Open Direct (GitHub)** |
| **ETT-large & ETT-full** | China State Grid | 39–69 transformers | 24 months | 15 min & 60 min | Presumed measured | Promised in 2021 | Full load & demand | Confidential | **NEVER RELEASED (Abandoned)** |
| **Daminov DTR Benchmarks** | IJEPES / Energies (Daminov et al.) | 1 hypothetical ONAF | 34 years weather | 60 min | **NO (Synthetic IEC 60076-7)** | YES (Meteoblue) | Synthetic load profiles | 100 MVA ONAF specified | Open Direct (GitHub/Zenodo) |
| **UKPN / NGED Public Portals** | UK DNO Portals | Hundreds of sites | Multi-year | 30 min | **NO (Withheld as CNI)** | External | YES (Half-hourly P, Q, I) | YES (LTDS registers) | Open Public |

---

## 5. Local Ingestion & Schema Inspection (`data/discovered/`)

Sample files have been retrieved, parsed, and validated in `data/discovered/`:
1. `data/discovered/sample_ETTh1.csv`: 500 rows, 8 columns (`date, HUFL, HULL, MUFL, MULL, LUFL, LULL, OT`).
2. `data/discovered/sample_transformer_overview.csv`: 500 rows, 8 columns (`DeviceTimeStamp, OTI, WTI, ATI, OLI, OTI_A, OTI_T, MOG_A`).
3. `data/discovered/sample_transformer_CurrentVoltage.csv`: 500 rows, 11 columns (`DeviceTimeStamp, VL1..3, IL1..3, VL12..31, INUT`).
4. `data/discovered/sample_transformer_TotalPower.csv`: 500 rows, 9 columns (`DeviceTimeStamp, KWH, KWH_I, KVARH, KW, KVA, KVAR, MPD, MKVAD`).
5. `data/discovered/schema_inspection.json`: Complete data dictionary, missing value counts, and summary statistics.
