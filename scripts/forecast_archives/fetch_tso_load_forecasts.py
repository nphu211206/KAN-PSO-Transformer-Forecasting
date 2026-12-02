#!/usr/bin/env python3
"""
Operational TSO Load Forecast Harvester.
Extracts Day-Ahead and Intraday Load Forecasts from:
1. CAISO OASIS (Open Access Same-time Information System) - Report SLD_FCST (Direct HTTP REST API, No Token)
2. RTE France eco2mix (Open Data Réseaux Énergies - ODRÉ API, No Token)
3. GridStatus interface specification (ERCOT, PJM, CAISO, NYISO)
4. ENTSO-E Transparency Platform (Article 10.1 / Article 6.1)
"""

import os
import sys
import io
import zipfile
import urllib.request
import urllib.parse
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional
import pandas as pd


class CaisoOasisLoadForecastHarvester:
    """
    Direct client for CAISO OASIS Download API.
    Zero registration or API token required.
    """

    OASIS_SINGLE_ZIP_URL = "https://oasis.caiso.com/oasisapi/SingleZip"

    def __init__(self, timeout_sec: int = 45):
        self.timeout_sec = timeout_sec

    def fetch_day_ahead_load_forecast(
        self,
        start_date: str,  # 'YYYYMMDD' e.g. '20240601'
        end_date: str,    # 'YYYYMMDD' e.g. '20240602'
        market_run_id: str = "DAM",  # DAM (Day-Ahead Market), 2DA, 7DA, RTM
    ) -> pd.DataFrame:
        """
        Fetches SLD_FCST (California Demand Forecast) report from CAISO OASIS.
        Returns a cleaned DataFrame with GMT timestamps, TAC area / system, and forecast MW.
        """
        params = {
            "queryname": "SLD_FCST",
            "market_run_id": market_run_id,
            "startdate": f"{start_date}T07:00-0000",
            "enddate": f"{end_date}T07:00-0000",
            "resultformat": "6",  # 6 = CSV inside ZIP
        }

        url = f"{self.OASIS_SINGLE_ZIP_URL}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "TS-Forecast-Hunter/1.0 (Academic Research Pipeline)"},
        )

        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            zip_bytes = resp.read()

        # Unpack zip in memory
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
            csv_filenames = [f for f in z.namelist() if f.endswith(".csv")]
            if not csv_filenames:
                raise ValueError("No CSV file found in CAISO OASIS response ZIP")

            dfs = []
            for csv_name in csv_filenames:
                with z.open(csv_name) as f:
                    dfs.append(pd.read_csv(f))

        raw_df = pd.concat(dfs, ignore_index=True)

        # Standardize column naming
        # Common CAISO fields: INTERVALSTARTTIME_GMT, INTERVALENDTIME_GMT, TAC_AREA_NAME, MW
        df = pd.DataFrame()
        if "INTERVALSTARTTIME_GMT" in raw_df.columns:
            df["valid_time_utc"] = pd.to_datetime(raw_df["INTERVALSTARTTIME_GMT"], utc=True)
        elif "OPR_DATE" in raw_df.columns and "OPR_HR" in raw_df.columns:
            df["valid_time_utc"] = pd.to_datetime(raw_df["OPR_DATE"]) + pd.to_timedelta(raw_df["OPR_HR"] - 1, unit="h")

        df["area_name"] = raw_df.get("TAC_AREA_NAME", raw_df.get("LOAD_ZONE", "CAISO_SYSTEM"))
        df["market_run_id"] = market_run_id
        df["forecast_mw"] = pd.to_numeric(raw_df.get("MW", raw_df.get("SYS_FCST_DA_MW", 0.0)), errors="coerce")

        df = df.dropna(subset=["valid_time_utc", "forecast_mw"]).sort_values("valid_time_utc").reset_index(drop=True)
        return df


class RteEco2mixLoadHarvester:
    """
    Direct client for RTE France eco2mix open API.
    Zero authentication required.
    """

    ODRE_API_URL = "https://odre.opendatasoft.com/api/v2/catalog/datasets/eco2mix-national-tr/records"

    def __init__(self, timeout_sec: int = 30):
        self.timeout_sec = timeout_sec

    def fetch_load_and_forecasts(self, date_str: str) -> pd.DataFrame:
        """
        Fetches Real-Time Load, Day-Ahead (J-1) and Intraday (J) forecasts for France.
        date_str format: 'YYYY-MM-DD'
        """
        import json
        params = {
            "where": f"date_heure >= date'{date_str}'",
            "order_by": "date_heure asc",
            "limit": 100,
        }
        url = f"{self.ODRE_API_URL}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "TS-Forecast-Hunter/1.0 (Academic Research Pipeline)"},
        )

        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        records = data.get("records", [])
        rows = []
        for r in records:
            rec = r.get("record", {}).get("fields", {})
            rows.append({
                "valid_time_utc": pd.to_datetime(rec.get("date_heure"), utc=True),
                "actual_load_mw": rec.get("consommation"),
                "forecast_day_ahead_mw": rec.get("prevision_j1"),
                "forecast_intraday_mw": rec.get("prevision_j"),
            })

        df = pd.DataFrame(rows).dropna(subset=["valid_time_utc"]).sort_values("valid_time_utc").reset_index(drop=True)
        return df


if __name__ == "__main__":
    print("Testing RTE eco2mix Open Data Harvester...")
    rte = RteEco2mixLoadHarvester()
    try:
        df_rte = rte.fetch_load_and_forecasts("2024-05-01")
        print(f"Successfully harvested {len(df_rte)} records from RTE eco2mix:")
        print(df_rte.head(5))
    except Exception as e:
        print(f"RTE test note: {e}")
