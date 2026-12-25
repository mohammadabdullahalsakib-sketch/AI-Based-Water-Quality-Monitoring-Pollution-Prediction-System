"""Preprocessing for the REACH Dhaka river dataset (5 proposal parameters).

Parameters: Temperature, pH, Conductivity (EC), Dissolved Oxygen (DO), Turbidity.
Labels are NOT in the raw data; they are produced here from guideline limits
(see LIMITS / SEVERE below and the README before quoting them in a report).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import KNNImputer
from sklearn.preprocessing import RobustScaler

# Raw REACH / older column names -> project names
COL_RENAME_MAP = {
    "Temp (°C)": "Temperature",
    "EC (µS/cm)": "Conductivity",
    "EC": "Conductivity",
    "DO (mg/L)": "DO",
    "Turbidity (NTU)": "Turbidity",
    "River/Stream": "River",
}

FEATURE_COLS = ["Temperature", "pH", "Conductivity", "DO", "Turbidity"]

ENGINEERED_COLS = [
    "pH_Deviation", "DO_Deficit", "Temp_Deviation", "Turbidity_Log",
    "Conductivity_Log", "Temp_DO_Interaction", "Month", "Season_Code",
]

TARGET_COL = "Quality_Class"
CLASS_NAMES = {0: "Normal", 1: "Polluted", 2: "Hazardous"}
FORECAST_COLS = ["Quality_Score", "DO", "pH", "Turbidity", "Conductivity"]

# ---------------------------------------------------------------------------
# Guideline limits used for labelling. These are PROJECT CHOICES based on common
# WHO / Bangladesh drinking-water and surface-water guideline values
# (Turbidity 10 NTU and Temperature 20-30 C match the DPHE drinking-water
# standard). Check them against the official Environment Conservation Rules
# table before quoting them as "the DoE standard" in the report.
# ---------------------------------------------------------------------------
LIMITS = {
    "pH": (6.5, 8.5),            # acceptable range
    "Temperature": (20.0, 30.0),  # acceptable range, C
    "Turbidity": 10.0,            # max, NTU
    "Conductivity": 1000.0,       # max, uS/cm
    "DO": 5.0,                    # min, mg/L
}
# "Severe" thresholds (project choices): hypoxia, extreme turbidity, etc.
SEVERE = {
    "pH": (5.5, 9.5),
    "Temperature_max": 35.0,
    "Turbidity": 100.0,
    "Conductivity": 2000.0,
    "DO": 2.0,
}
SCORE_WEIGHTS = {"DO": 0.30, "pH": 0.20, "Turbidity": 0.20, "Conductivity": 0.15, "Temperature": 0.15}
# Gauge colour bands (calibrated on the rule-based classes, see README)
GAUGE_BANDS = (63.0, 94.0)

SEASON_MAP = {"Winter": 0, "Pre Monsoon": 1, "Monsoon": 2, "Post Monsoon": 3}
SEASON_MONTH = {"Winter": 1, "Pre Monsoon": 4, "Monsoon": 7, "Post Monsoon": 10}


def season_from_month(month: int) -> str:
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Pre Monsoon"
    if month in (6, 7, 8, 9):
        return "Monsoon"
    return "Post Monsoon"


# ---------------------------------------------------------------------------
# Limits, labels and score
# ---------------------------------------------------------------------------
def exceedances(df: pd.DataFrame) -> pd.DataFrame:
    """Boolean table: which parameter is outside its guideline limit."""
    return pd.DataFrame({
        "pH": (df["pH"] < LIMITS["pH"][0]) | (df["pH"] > LIMITS["pH"][1]),
        "Temperature": (df["Temperature"] < LIMITS["Temperature"][0]) | (df["Temperature"] > LIMITS["Temperature"][1]),
        "Turbidity": df["Turbidity"] > LIMITS["Turbidity"],
        "Conductivity": df["Conductivity"] > LIMITS["Conductivity"],
        "DO": df["DO"] < LIMITS["DO"],
    }, index=df.index)


def severe_mask(df: pd.DataFrame) -> pd.Series:
    return (
        (df["pH"] < SEVERE["pH"][0]) | (df["pH"] > SEVERE["pH"][1])
        | (df["Temperature"] > SEVERE["Temperature_max"])
        | (df["Turbidity"] > SEVERE["Turbidity"])
        | (df["Conductivity"] > SEVERE["Conductivity"])
        | (df["DO"] < SEVERE["DO"])
    )


def assign_quality_class(df: pd.DataFrame) -> pd.Series:
    """0 Normal / 1 Polluted / 2 Hazardous (NaN if any of the 5 parameters is missing).

    Hazardous: a severe value AND at least 3 limits exceeded.
    Polluted : at least 2 limits exceeded, or any severe value.
    Normal   : at most 1 limit exceeded and nothing severe.
    (Strict "all 5 within limits" would leave only ~2% Normal rows on this data.)
    """
    n = exceedances(df).sum(axis=1)
    sev = severe_mask(df)
    out = np.where(sev & (n >= 3), 2, np.where((n >= 2) | sev, 1, 0)).astype(float)
    out = pd.Series(out, index=df.index)
    out[df[FEATURE_COLS].isna().any(axis=1)] = np.nan
    return out


def _severity(df: pd.DataFrame) -> pd.DataFrame:
    lo, hi = LIMITS["pH"]
    ph_dist = np.maximum(np.maximum(lo - df["pH"], df["pH"] - hi), 0)
    tlo, thi = LIMITS["Temperature"]
    t_dist = np.maximum(np.maximum(tlo - df["Temperature"], df["Temperature"] - thi), 0)
    return pd.DataFrame({
        "DO": np.clip((LIMITS["DO"] - df["DO"]) / (LIMITS["DO"] - SEVERE["DO"]), 0, 1),
        "pH": np.clip(ph_dist / (lo - SEVERE["pH"][0]), 0, 1),
        "Turbidity": np.clip((df["Turbidity"] - LIMITS["Turbidity"]) / (SEVERE["Turbidity"] - LIMITS["Turbidity"]), 0, 1),
        "Conductivity": np.clip((df["Conductivity"] - LIMITS["Conductivity"]) / (SEVERE["Conductivity"] - LIMITS["Conductivity"]), 0, 1),
        "Temperature": np.clip(t_dist / 5.0, 0, 1),
    }, index=df.index)


def quality_score_df(df: pd.DataFrame) -> pd.Series:
    """Limit-based Water Quality Score, 100 = all parameters within limits, 0 = all severe."""
    sev = _severity(df)
    penalty = sum(SCORE_WEIGHTS[k] * sev[k] for k in SCORE_WEIGHTS)
    return (100.0 * (1.0 - penalty)).clip(0, 100)


def compute_quality_score(temp: float, ph: float, ec: float, do: float, turbidity: float) -> float:
    row = pd.DataFrame([{"Temperature": temp, "pH": ph, "Conductivity": ec, "DO": do, "Turbidity": turbidity}])
    return float(quality_score_df(row).iloc[0])


def limit_messages(row: dict) -> list:
    """Plain-language list of (severity, message) for one reading."""
    r = pd.DataFrame([row])
    ex = exceedances(r).iloc[0]
    out = []
    if ex["DO"]:
        s = row["DO"] < SEVERE["DO"]
        out.append(("severe" if s else "warn",
                    f"Dissolved oxygen {row['DO']:.2f} mg/L is below the {LIMITS['DO']:g} mg/L limit"
                    + (" (severe hypoxia, < 2 mg/L)" if s else "")))
    if ex["pH"]:
        s = row["pH"] < SEVERE["pH"][0] or row["pH"] > SEVERE["pH"][1]
        out.append(("severe" if s else "warn",
                    f"pH {row['pH']:.2f} is outside {LIMITS['pH'][0]}-{LIMITS['pH'][1]}"))
    if ex["Turbidity"]:
        s = row["Turbidity"] > SEVERE["Turbidity"]
        out.append(("severe" if s else "warn",
                    f"Turbidity {row['Turbidity']:.1f} NTU exceeds {LIMITS['Turbidity']:g} NTU"
                    + (" (severe, > 100 NTU)" if s else "")))
    if ex["Conductivity"]:
        s = row["Conductivity"] > SEVERE["Conductivity"]
        out.append(("severe" if s else "warn",
                    f"Conductivity {row['Conductivity']:.0f} uS/cm exceeds {LIMITS['Conductivity']:g} uS/cm"))
    if ex["Temperature"]:
        s = row["Temperature"] > SEVERE["Temperature_max"]
        out.append(("severe" if s else "warn",
                    f"Temperature {row['Temperature']:.1f} C is outside "
                    f"{LIMITS['Temperature'][0]:g}-{LIMITS['Temperature'][1]:g} C"))
    return out


# ---------------------------------------------------------------------------
# Cleaning and features
# ---------------------------------------------------------------------------
def clean_raw_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean names, text, duplicates and impossible values; add Season, Quality_Score and the class label."""
    data = df.copy()
    data.columns = [str(c).replace("\n", " ").strip() for c in data.columns]
    data = data.rename(columns=COL_RENAME_MAP)

    missing = [c for c in FEATURE_COLS if c not in data.columns]
    if missing:
        raise ValueError(
            f"Missing required column(s): {', '.join(missing)}. Needed: {', '.join(FEATURE_COLS)} "
            "(optional: Date, River, Location, Latitude, Longitude)."
        )

    data = data.drop_duplicates().reset_index(drop=True)

    for col in FEATURE_COLS:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    for col in ["DO", "Turbidity", "Conductivity"]:
        data.loc[data[col] < 0, col] = np.nan
    for col in ["Latitude", "Longitude"]:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    if "River" in data.columns:
        data["River"] = data["River"].astype(str).str.strip().str.title()
    if "Location" in data.columns:
        data["Location"] = data["Location"].astype(str).str.strip()

    if "Date" in data.columns:
        data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
        data = data.sort_values("Date").reset_index(drop=True)
        if "Season" not in data.columns:
            data["Season"] = data["Date"].dt.month.map(
                lambda m: season_from_month(int(m)) if pd.notna(m) else np.nan
            )
    if "Season" in data.columns:
        data["Season"] = data["Season"].astype(str).str.strip().str.replace("-", " ").str.title()

    data["Quality_Score"] = quality_score_df(data)
    data[TARGET_COL] = assign_quality_class(data)
    return data


def engineer_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    X = df.copy()
    X["pH_Deviation"] = np.abs(X["pH"] - 7.0)
    X["DO_Deficit"] = np.maximum(0.0, 8.0 - X["DO"])
    X["Temp_Deviation"] = np.abs(X["Temperature"] - 25.0)
    X["Turbidity_Log"] = np.log1p(np.maximum(0.0, X["Turbidity"]))
    X["Conductivity_Log"] = np.log1p(np.maximum(0.0, X["Conductivity"]))
    X["Temp_DO_Interaction"] = X["Temperature"] / (X["DO"] + 0.5)

    if "Date" in X.columns and pd.api.types.is_datetime64_any_dtype(X["Date"]):
        X["Month"] = X["Date"].dt.month.fillna(6).astype(int)
    else:
        X["Month"] = 6
    if "Season" in X.columns:
        X["Season_Code"] = X["Season"].map(SEASON_MAP).fillna(2).astype(int)
    else:
        X["Season_Code"] = 2
    return X


def detect_anomalies(df: pd.DataFrame, contamination: float = 0.05) -> pd.DataFrame:
    """Isolation Forest + guideline-limit reasons."""
    data = df.copy()
    X_anom = data[FEATURE_COLS].fillna(data[FEATURE_COLS].median())
    iso = IsolationForest(n_estimators=150, contamination=contamination, random_state=42)
    preds = iso.fit_predict(X_anom)
    scores = iso.decision_function(X_anom)
    data["Anomaly_Flag"] = np.where(preds == -1, "Anomaly", "Normal")
    data["Anomaly_Score"] = np.round(-scores, 4)

    reasons = []
    for _, row in data.iterrows():
        msgs = [m for sev, m in limit_messages(row[FEATURE_COLS].to_dict()) if sev == "severe"]
        reasons.append("; ".join(msgs) if msgs else "Multivariate statistical outlier")
    data["Alert_Reason"] = reasons
    return data


class WaterPreprocessor:
    """Leakage-free preprocessing: imputer and scaler are fitted on training data only."""

    def __init__(self, n_neighbors: int = 5):
        self.imputer = KNNImputer(n_neighbors=n_neighbors)
        self.scaler = RobustScaler()
        self.feature_names = FEATURE_COLS + ENGINEERED_COLS

    def _build(self, df: pd.DataFrame, fit: bool) -> np.ndarray:
        X_base = df[FEATURE_COLS].copy()
        arr = self.imputer.fit_transform(X_base) if fit else self.imputer.transform(X_base)
        X_imp = pd.DataFrame(arr, columns=FEATURE_COLS, index=df.index)
        for col in df.columns:
            if col not in X_imp.columns:
                X_imp[col] = df[col].values
        X_final = engineer_domain_features(X_imp)[self.feature_names]
        return self.scaler.fit_transform(X_final) if fit else self.scaler.transform(X_final)

    def fit_transform(self, df_train: pd.DataFrame) -> np.ndarray:
        return self._build(df_train, fit=True)

    def transform(self, df_eval: pd.DataFrame) -> np.ndarray:
        return self._build(df_eval, fit=False)
