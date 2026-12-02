import pandas as pd
import numpy as np

sensor_csv = "data/discovered/zenodo_hits/17223516_Barug2025_sensordata.csv"
calc_csv = "data/discovered/zenodo_hits/17223516_Barug2025_calculated.csv"

df_s = pd.read_csv(sensor_csv)
df_c = pd.read_csv(calc_csv)

print("=== SENSOR DATA STATS ===")
print(df_s.describe())

print("\n=== NULL VALUES COUNT ===")
print(df_s.isnull().sum())

print("\n=== CORRELATION BETWEEN MEASURED AND CALCULATED TOP OIL ===")
# Compare measured Top oil vs calculated Top oil
diff = df_s["Top oil [degC]"] - df_c["Top oil (calculated) [degC]"]
print("Top Oil Difference (Measured - Calculated):")
print(diff.describe())

print("\nSample comparison (first 10 valid rows):")
comp = pd.DataFrame({
    "Timestamp": df_s["Timestamp"],
    "Current_A": df_s["Current [A]"],
    "Ambient_C": df_s["Ambient [degC]"],
    "TopOil_Measured": df_s["Top oil [degC]"],
    "TopOil_Calculated": df_c["Top oil (calculated) [degC]"],
    "Diff": diff
}).dropna().head(10)
print(comp)
