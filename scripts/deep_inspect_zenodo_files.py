import pandas as pd
import os

print("\n==================== 1. GREEK SUBSTATION TRANSFORMER (17085011) ====================")
greek_csv = "data/discovered/zenodo_hits/17085011_temperatures_greek_substation.csv"
if os.path.exists(greek_csv):
    df_greek = pd.read_csv(greek_csv)
    print("Shape:", df_greek.shape)
    print("Columns:", list(df_greek.columns))
    print("Dtypes:\n", df_greek.dtypes)
    print("Head 5:\n", df_greek.head(5))
    print("Tail 3:\n", df_greek.tail(3))
    print("Summary stats:\n", df_greek.describe())

print("\n==================== 2. BARUG SENSOR DATA (17223516) ====================")
readme_barug = "data/discovered/zenodo_hits/17223516_README.txt"
if os.path.exists(readme_barug):
    with open(readme_barug, encoding="utf-8", errors="ignore") as f:
        print("README:\n", f.read()[:1500])

sensor_csv = "data/discovered/zenodo_hits/17223516_Barug2025_sensordata.csv"
if os.path.exists(sensor_csv):
    df_sensor = pd.read_csv(sensor_csv)
    print("\nSensor data Shape:", df_sensor.shape)
    print("Columns:", list(df_sensor.columns))
    print("Head 5:\n", df_sensor.head(5))
    print("Tail 3:\n", df_sensor.tail(3))

calc_csv = "data/discovered/zenodo_hits/17223516_Barug2025_calculated.csv"
if os.path.exists(calc_csv):
    df_calc = pd.read_csv(calc_csv)
    print("\nCalculated data Shape:", df_calc.shape)
    print("Columns:", list(df_calc.columns))
    print("Head 3:\n", df_calc.head(3))

print("\n==================== 3. STREAM SLOVENIAN PILOT (20927130) ====================")
p_csv = "data/discovered/zenodo_hits/20927130_control_measurements_P_2025.csv"
if os.path.exists(p_csv):
    df_p = pd.read_csv(p_csv)
    print("\nActive Power (P) Shape:", df_p.shape)
    print("Columns:", list(df_p.columns))
    print("Head 5:\n", df_p.head(5))
