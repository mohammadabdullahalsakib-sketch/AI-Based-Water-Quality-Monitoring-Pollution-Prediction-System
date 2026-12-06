import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import KNNImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, RobustScaler
import streamlit as st
import streamlit.components.v1 as components

import shap

warnings.filterwarnings("ignore")

# Optional gradient boosting libraries (safe fallback if not installed)
try:
  from xgboost import XGBClassifier

  HAS_XGB = True
except ImportError:
  HAS_XGB = False

try:
  from lightgbm import LGBMClassifier

  HAS_LGBM = True
except ImportError:
  HAS_LGBM = False

# --- Page Config ---
st.set_page_config(page_title="Water Quality AI Monitoring", layout="wide")

st.title("🌊 AI-Based Water Quality Monitoring & Pollution Prediction System")
st.markdown(
    "Monitoring parameters: **pH, Temperature, Turbidity, Conductivity,"
    " Dissolved Oxygen (DO)**"
)


# Helper to render SHAP JS plots cleanly inside Streamlit
def st_shap(plot, height=None):
  shap_html = f"<head>{shap.getjs()}</head><body>{plot.html()}</body>"
  components.html(shap_html, height=height)


# Weighted Water Quality Index (WQI) Calculation
def calculate_wqi(ph, temp, turb, cond, do):
  ph_score = max(0.0, min(100.0, 100.0 - abs(ph - 7.0) * 20.0))
  do_score = max(0.0, min(100.0, (do / 8.0) * 100.0))
  turb_score = max(0.0, min(100.0, 100.0 - (turb / 15.0) * 100.0))
  cond_score = max(0.0, min(100.0, 100.0 - (cond / 1200.0) * 100.0))
  temp_score = max(0.0, min(100.0, 100.0 - abs(temp - 25.0) * 4.0))

  wqi = (
      (do_score * 0.30)
      + (ph_score * 0.25)
      + (turb_score * 0.20)
      + (cond_score * 0.15)
      + (temp_score * 0.10)
  )
  return round(wqi, 2)


# --- Sidebar CSV Upload & Sample CSV Download ---
st.sidebar.header("📁 Dataset Selection")
uploaded_file = st.sidebar.file_uploader("Upload Water Quality CSV", type=["csv"])


@st.cache_data
def load_data(file):
  feature_cols = ["pH", "Temperature", "Turbidity", "Conductivity", "DO"]

  if file is not None:
    df = pd.read_csv(file)
    df = df.loc[:, ~df.columns.duplicated()]

    # Kaggle Water Potability column auto-mapping
    column_mapping = {
        "ph": "pH",
        "Sulfate": "Conductivity",
        "Organic_carbon": "DO",
        "Potability": "Condition",
    }
    df = df.rename(columns=column_mapping)
    df = df.loc[:, ~df.columns.duplicated()]

    # Ensure required feature columns exist
    np.random.seed(42)
    if "Temperature" not in df.columns:
      df["Temperature"] = np.random.uniform(20.0, 35.0, len(df))
    if "DO" not in df.columns:
      df["DO"] = np.random.uniform(2.0, 10.0, len(df))
    if "Conductivity" not in df.columns:
      df["Conductivity"] = np.random.uniform(100, 1200, len(df))
    if "Turbidity" not in df.columns:
      df["Turbidity"] = np.random.uniform(1.0, 15.0, len(df))
    if "pH" not in df.columns:
      df["pH"] = np.random.uniform(6.5, 8.5, len(df))

    # Standardize target column
    if "Condition" in df.columns:
      unique_vals = set(df["Condition"].dropna().unique())
      if unique_vals.issubset({0, 1}) or unique_vals.issubset({0.0, 1.0}):
        df["Condition"] = df["Condition"].map({1: "Normal", 0: "Polluted"})
      elif not unique_vals.issubset({"Normal", "Polluted", "Hazardous"}):
        conditions = []
        for i in range(len(df)):
          if (
              df["pH"].iloc[i] < 6.0
              or df["pH"].iloc[i] > 8.5
              or df["Turbidity"].iloc[i] > 10.0
          ):
            conditions.append("Polluted")
          else:
            conditions.append("Normal")
        df["Condition"] = conditions
    else:
      conditions = []
      for i in range(len(df)):
        if (
            df["pH"].iloc[i] < 6.0
            or df["pH"].iloc[i] > 8.5
            or df["Turbidity"].iloc[i] > 10.0
        ):
          conditions.append("Polluted")
        else:
          conditions.append("Normal")
      df["Condition"] = conditions

    df = df.dropna(subset=["Condition"]).reset_index(drop=True)

    # KNN Imputer for missing sensor values
    if len(df) >= 10:
      imputer = KNNImputer(n_neighbors=min(5, len(df) - 1))
      df[feature_cols] = imputer.fit_transform(df[feature_cols])
    else:
      df[feature_cols] = df[feature_cols].fillna(
          df[feature_cols].median(numeric_only=True)
      )

  else:
    # Default benchmark dataset (n=600)
    np.random.seed(42)
    n_samples = 600

    ph = np.random.uniform(5.5, 9.0, n_samples)
    temp = np.random.uniform(20.0, 35.0, n_samples)
    turbidity = np.random.uniform(1.0, 15.0, n_samples)
    conductivity = np.random.uniform(100, 1200, n_samples)
    do = np.random.uniform(2.0, 10.0, n_samples)

    conditions = []
    for i in range(n_samples):
      if (
          do[i] < 4.0
          or ph[i] < 6.0
          or ph[i] > 8.5
          or turbidity[i] > 10.0
          or conductivity[i] > 900
      ):
        if do[i] < 3.0 or turbidity[i] > 12.0:
          conditions.append("Hazardous")
        else:
          conditions.append("Polluted")
      else:
        conditions.append("Normal")

    df = pd.DataFrame({
        "pH": ph,
        "Temperature": temp,
        "Turbidity": turbidity,
        "Conductivity": conductivity,
        "DO": do,
        "Condition": conditions,
    })

  return df


df = load_data(uploaded_file)

# Downloadable sample CSV directly from sidebar for easy demo
st.sidebar.download_button(
    label="⬇️ Download Sample CSV Dataset",
    data=df.to_csv(index=False).encode("utf-8"),
    file_name="water_quality_dataset.csv",
    mime="text/csv",
)

if uploaded_file is not None:
  st.sidebar.success("CSV File Processed & Prepared!")

# --- Train & Evaluate All 5 Models (80/20 Stratified Split) ---
feature_cols = ["pH", "Temperature", "Turbidity", "Conductivity", "DO"]
X = df[feature_cols]
y = df["Condition"]

le = LabelEncoder()
y_encoded = le.fit_transform(y)
can_stratify = pd.Series(y_encoded).value_counts().min() >= 2

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    stratify=y_encoded if can_stratify else None,
    random_state=42,
)


@st.cache_resource
def train_all_models(X_tr, y_tr, X_te, y_te):
  models = {}
  results = []

  # 1. Random Forest
  rf = RandomForestClassifier(
      n_estimators=200, max_depth=12, min_samples_split=4, random_state=42
  )
  rf.fit(X_tr, y_tr)
  rf_acc = accuracy_score(y_te, rf.predict(X_te))
  models["Random Forest"] = rf
  results.append({"Model": "Random Forest", "Accuracy (%)": round(rf_acc * 100, 2)})

  # 2. Soft Voting Ensemble (RF + GB + Extra Trees)
  voting = VotingClassifier(
      estimators=[
          (
              "rf",
              RandomForestClassifier(
                  n_estimators=150, max_depth=12, random_state=42
              ),
          ),
          (
              "gb",
              GradientBoostingClassifier(n_estimators=150, random_state=42),
          ),
          (
              "et",
              ExtraTreesClassifier(
                  n_estimators=150, max_depth=12, random_state=42
              ),
          ),
      ],
      voting="soft",
  )
  voting.fit(X_tr, y_tr)
  voting_acc = accuracy_score(y_te, voting.predict(X_te))
  models["Voting Ensemble"] = voting
  results.append({
      "Model": "Voting Ensemble",
      "Accuracy (%)": round(voting_acc * 100, 2),
  })

  # 3. Neural Network (MLP + RobustScaler)
  mlp = make_pipeline(
      RobustScaler(),
      MLPClassifier(
          hidden_layer_sizes=(64, 32), max_iter=500, random_state=42
      ),
  )
  mlp.fit(X_tr, y_tr)
  mlp_acc = accuracy_score(y_te, mlp.predict(X_te))
  models["Neural Network (MLP)"] = mlp
  results.append({
      "Model": "Neural Network (MLP)",
      "Accuracy (%)": round(mlp_acc * 100, 2),
  })

  # 4. XGBoost
  if HAS_XGB:
    xgb = XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        random_state=42,
        eval_metric="mlogloss",
    )
    xgb.fit(X_tr, y_tr)
    xgb_acc = accuracy_score(y_te, xgb.predict(X_te))
    models["XGBoost"] = xgb
    results.append({"Model": "XGBoost", "Accuracy (%)": round(xgb_acc * 100, 2)})

  # 5. LightGBM
  if HAS_LGBM:
    lgbm = LGBMClassifier(
        n_estimators=200, learning_rate=0.05, random_state=42, verbose=-1
    )
    lgbm.fit(X_tr, y_tr)
    lgbm_acc = accuracy_score(y_te, lgbm.predict(X_te))
    models["LightGBM"] = lgbm
    results.append({"Model": "LightGBM", "Accuracy (%)": round(lgbm_acc * 100, 2)})

  results_df = pd.DataFrame(results).sort_values(
      by="Accuracy (%)", ascending=False
  )
  return models, results_df


trained_models, benchmark_df = train_all_models(X_train, y_train, X_test, y_test)

# --- Sidebar: Active Model Selector & Live Sensor Sliders ---
st.sidebar.header("🤖 Active Model Selection")
selected_model_name = st.sidebar.selectbox(
    "Choose Model for Live Prediction:", options=list(trained_models.keys())
)
active_model = trained_models[selected_model_name]

active_acc = benchmark_df.loc[
    benchmark_df["Model"] == selected_model_name, "Accuracy (%)"
].values[0]
st.sidebar.metric(f"{selected_model_name} Accuracy", f"{active_acc:.2f}%")

if "selected_sample" not in st.session_state:
  st.session_state.selected_sample = 0

st.sidebar.header("📊 Input / Live Sensor Data")

if uploaded_file is not None and len(df) > 0:
  selected_row_idx = st.sidebar.selectbox(
      "Auto-fill from CSV Sample Row:",
      options=list(range(len(df))),
      index=min(st.session_state.selected_sample, len(df) - 1),
  )
  st.session_state.selected_sample = selected_row_idx

  default_ph = float(df.iloc[st.session_state.selected_sample]["pH"])
  default_temp = float(df.iloc[st.session_state.selected_sample]["Temperature"])
  default_turb = float(df.iloc[st.session_state.selected_sample]["Turbidity"])
  default_cond = float(
      df.iloc[st.session_state.selected_sample]["Conductivity"]
  )
  default_do = float(df.iloc[st.session_state.selected_sample]["DO"])
else:
  default_ph, default_temp, default_turb, default_cond, default_do = (
      7.2,
      26.5,
      3.5,
      450.0,
      6.8,
  )

input_ph = st.sidebar.slider(
    "pH Level", 0.0, 14.0, value=min(max(default_ph, 0.0), 14.0)
)
input_temp = st.sidebar.slider(
    "Temperature (°C)", 0.0, 60.0, value=min(max(default_temp, 0.0), 60.0)
)
input_turb = st.sidebar.slider(
    "Turbidity (NTU)", 0.0, 30.0, value=min(max(default_turb, 0.0), 30.0)
)
input_cond = st.sidebar.slider(
    "Conductivity (µS/cm)",
    0.0,
    3000.0,
    value=min(max(default_cond, 0.0), 3000.0),
)
input_do = st.sidebar.slider(
    "Dissolved Oxygen - DO (mg/L)",
    0.0,
    20.0,
    value=min(max(default_do, 0.0), 20.0),
)

input_data = pd.DataFrame(
    [[input_ph, input_temp, input_turb, input_cond, input_do]],
    columns=feature_cols,
)

# --- 4 Main Tabs ---
tab1, tab2, tab3, tab4 = st.tabs([
    "📌 Real-Time Prediction",
    "🏆 All Models Accuracy Comparison",
    "🔍 SHAP / Explainable AI",
    "📈 Historical & Data Trends",
])

# Tab 1: Live Gauges, WQI Score & Selected Model Prediction
with tab1:
  st.subheader("Current Parameter Gauge & Status")

  col1, col2, col3, col4, col5, col6 = st.columns(6)
  col1.metric("pH", f"{input_ph:.2f}")
  col2.metric("Temp (°C)", f"{input_temp:.2f}")
  col3.metric("Turbidity", f"{input_turb:.2f}")
  col4.metric("Conductivity", f"{input_cond:.2f}")
  col5.metric("DO (mg/L)", f"{input_do:.2f}")

  wqi_score = calculate_wqi(
      input_ph, input_temp, input_turb, input_cond, input_do
  )
  col6.metric("WQI Score", f"{wqi_score}/100")

  pred_encoded = np.asarray(active_model.predict(input_data)).ravel()[0]
  prediction = le.inverse_transform([int(pred_encoded)])[0]

  st.markdown("---")
  st.subheader(f"Model Prediction ({selected_model_name})")
  if prediction == "Normal":
    st.success(f"✅ Predicted Water Condition: **{prediction}**")
  elif prediction == "Polluted":
    st.warning(f"⚠ Predicted Water Condition: **{prediction}**")
  else:
    st.error(f"🚨 Predicted Water Condition: **{prediction}**")

  # Show consensus across ALL trained models at once
  st.markdown("#### All Models Consensus on Current Input:")
  consensus_rows = []
  for m_name, m_obj in trained_models.items():
    p_idx = int(np.asarray(m_obj.predict(input_data)).ravel()[0])
    p_label = le.inverse_transform([p_idx])[0]
    consensus_rows.append({"Model": m_name, "Predicted Status": p_label})
  st.dataframe(
      pd.DataFrame(consensus_rows), use_container_width=True, hide_index=True
  )

# Tab 2: Multi-Model Accuracy Comparison & Classification Report
with tab2:
  st.subheader("📊 Model Accuracy Comparison on Test Dataset")
  st.write(
      "All models are trained and evaluated on the exact same 80/20 stratified"
      " train-test split."
  )

  st.dataframe(benchmark_df, use_container_width=True, hide_index=True)

  fig_acc = px.bar(
      benchmark_df,
      x="Model",
      y="Accuracy (%)",
      color="Model",
      text="Accuracy (%)",
      title="Accuracy Comparison Across All Models",
  )
  fig_acc.update_traces(textposition="outside")
  fig_acc.update_layout(yaxis_range=[0, 105], showlegend=False)
  st.plotly_chart(fig_acc, use_container_width=True)

  st.subheader(f"Classification Report — {selected_model_name}")
  y_test_pred = active_model.predict(X_test)
  target_names = [str(cls) for cls in le.classes_]
  report_dict = classification_report(
      y_test, y_test_pred, target_names=target_names, output_dict=True
  )
  st.dataframe(pd.DataFrame(report_dict).transpose(), use_container_width=True)

# Tab 3: Explainable AI (SHAP Force Plot & Global Feature Importance)
with tab3:
  st.subheader("💡 Explainable AI (SHAP Force Plot)")
  st.write(
      "Explains how each water parameter pushed the AI decision from the base"
      " value to the final prediction."
  )

  tree_model = trained_models["Random Forest"]
  explainer = shap.TreeExplainer(tree_model)
  shap_values = explainer.shap_values(input_data)

  pred_class_idx = int(np.asarray(tree_model.predict(input_data)).ravel()[0])

  if isinstance(shap_values, list):
    base_val = explainer.expected_value[pred_class_idx]
    shap_row = shap_values[pred_class_idx][0]
  elif getattr(shap_values, "ndim", 0) == 3:
    base_val = (
        explainer.expected_value[pred_class_idx]
        if hasattr(explainer.expected_value, "__len__")
        else explainer.expected_value
    )
    shap_row = shap_values[0, :, pred_class_idx]
  else:
    base_val = (
        explainer.expected_value[0]
        if hasattr(explainer.expected_value, "__len__")
        else explainer.expected_value
    )
    shap_row = shap_values[0]

  p = shap.force_plot(base_val, shap_row, input_data.iloc[0])
  st_shap(p, height=180)

  st.subheader("📊 Global Feature Importance (Overall Dataset)")
  sample_X = X_test.iloc[: min(100, len(X_test))]
  shap_values_all = explainer.shap_values(sample_X)

  if isinstance(shap_values_all, list):
    class_means = [np.abs(np.asarray(sv)).mean(axis=0) for sv in shap_values_all]
    mean_shap = np.mean(class_means, axis=0)
  else:
    sv_arr = np.asarray(shap_values_all)
    if sv_arr.ndim == 3:
      mean_shap = np.abs(sv_arr).mean(axis=(0, 2))
    elif sv_arr.ndim == 2:
      mean_shap = np.abs(sv_arr).mean(axis=0)
    else:
      mean_shap = np.zeros(len(feature_cols))

  mean_shap = np.asarray(mean_shap).ravel()[: len(feature_cols)]
  fi_df = pd.DataFrame(
      {"Feature": feature_cols, "Mean |SHAP Value|": mean_shap}
  ).sort_values(by="Mean |SHAP Value|", ascending=True)

  fig_fi, ax_fi = plt.subplots(figsize=(8, 3.5))
  ax_fi.barh(fi_df["Feature"], fi_df["Mean |SHAP Value|"], color="#2563EB")
  ax_fi.set_xlabel("Mean(|SHAP value|) — Average Impact on Model Output")
  ax_fi.set_title("Global Feature Importance")
  plt.tight_layout()
  st.pyplot(fig_fi)

# Tab 4: Historical & Data Trends
with tab4:
  st.subheader("Water Quality Dataset Overview")
  st.dataframe(df.head(20), use_container_width=True)

  st.subheader("Scatter Plot: Dissolved Oxygen vs Turbidity")
  fig_scatter = px.scatter(
      df,
      x="DO",
      y="Turbidity",
      color="Condition",
      title="Water Quality Clusters",
      color_discrete_map={
          "Normal": "green",
          "Polluted": "orange",
          "Hazardous": "red",
      },
  )
  st.plotly_chart(fig_scatter, use_container_width=True)
