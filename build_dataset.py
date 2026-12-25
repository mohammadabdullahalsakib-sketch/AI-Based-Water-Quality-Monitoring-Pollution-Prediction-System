"""Rebuild REACH_Dhaka_5param.csv from the original REACH Excel file.

Usage:  python build_dataset.py "REACH-Dhaka-All data 2017-2021.xlsx"
(needs openpyxl: pip install openpyxl)

Keeps only Date, River, Location, Latitude, Longitude and the five proposal parameters.
No values are imputed or altered; only river-name spacing / capitalisation is tidied.
"""
import sys

import pandas as pd

src = sys.argv[1] if len(sys.argv) > 1 else "REACH-Dhaka-All data 2017-2021.xlsx"
raw = pd.read_excel(src, sheet_name="All_Data-2017-2021")
raw.columns = [str(c).replace("\n", " ").strip() for c in raw.columns]
d = raw.rename(columns={
    "River/Stream": "River", "Temp (°C)": "Temperature", "EC (µS/cm)": "Conductivity",
    "DO (mg/L)": "DO", "Turbidity (NTU)": "Turbidity",
})[["Date", "River", "Location", "Latitude", "Longitude", "Temperature", "pH", "Conductivity", "DO", "Turbidity"]].copy()
d["River"] = d["River"].astype(str).str.strip().str.title()
d["Location"] = d["Location"].astype(str).str.strip()
d["Date"] = pd.to_datetime(d["Date"]).dt.strftime("%Y-%m-%d")
d = d.sort_values("Date", kind="stable").reset_index(drop=True)
d.to_csv("REACH_Dhaka_5param.csv", index=False)
print(d.shape)
