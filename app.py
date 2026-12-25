import io
import os
import time
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import shap
import matplotlib.pyplot as plt

from preprocess import (
    clean_raw_dataframe,
    engineer_domain_features,
    compute_quality_score,
    limit_messages,
    detect_anomalies,
    FEATURE_COLS,
    FORECAST_COLS,
    GAUGE_BANDS,
    SEASON_MONTH,
    CLASS_NAMES,
)
from model_engine import train_and_evaluate_pipeline, load_or_train, forecast_river_wqi

st.set_page_config(
    page_title="AI Water Quality Monitoring & XAI System",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .metric-card {
        background-color: #111827;
        border: 1px solid #1f2937;
        border-radius: 10px;
        padding: 16px;
        color: #f9fafb;
    }
    .status-normal { color: #10b981; font-weight: 700; font-size: 1.4rem; }
    .status-polluted { color: #f59e0b; font-weight: 700; font-size: 1.4rem; }
    .status-hazardous { color: #ef4444; font-weight: 700; font-size: 1.4rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

DEFAULT_CSV = "REACH_Dhaka_5param.csv"
ARTIFACT_PATH = "model_artifacts.joblib"


@st.cache_resource(show_spinner="Loading & Training Water Quality AI Models...")
def load_system_artifacts(csv_path: str, fast_mode: bool = True):
    return load_or_train(pd.read_csv(csv_path), fast_mode, ARTIFACT_PATH)


@st.cache_resource(show_spinner="Training on your uploaded CSV...")
def train_on_upload(file_bytes: bytes, fast_mode: bool):
    """Cached per file + mode, so moving a slider does not retrain the models."""
    return train_and_evaluate_pipeline(
        pd.read_csv(io.BytesIO(file_bytes)), fast_mode=fast_mode, artifact_path=None
    )


st.sidebar.title("💧 Water Quality AI Control")
st.sidebar.caption("AI-Based Monitoring, Forecasting & Explainable Analysis")

uploaded_file = st.sidebar.file_uploader("Upload Custom River CSV (Optional)", type=["csv"])
fast_mode = st.sidebar.toggle("Fast Mode (Use Cached/Default Hyperparameters)", value=True)

if uploaded_file is not None:
    try:
        artifacts = train_on_upload(uploaded_file.getvalue(), fast_mode)
    except Exception as e:
        st.error(f"Could not use this CSV ({type(e).__name__}: {e}). It needs the columns Temperature, pH, Conductivity, DO and Turbidity.")
        st.stop()
else:
    if not os.path.exists(DEFAULT_CSV):
        st.error(f"Default dataset '{DEFAULT_CSV}' not found in project folder.")
        st.stop()
    artifacts = load_system_artifacts(DEFAULT_CSV, fast_mode=fast_mode)

clean_df = artifacts["clean_df"]
models = artifacts["models"]
preprocessor = artifacts["preprocessor"]
metrics_df = artifacts["metrics_df"]
eval_details = artifacts["eval_details"]
feature_names = artifacts["feature_names"]

st.sidebar.divider()
selected_model_name = st.sidebar.selectbox(
    "Active Prediction & XAI Model",
    options=list(models.keys()),
    index=0,
)
active_model = models[selected_model_name]

st.sidebar.subheader("🧪 Live Sensor / Lab Parameters")
in_temp = st.sidebar.slider("Temperature (°C)", 15.0, 42.0, 28.9, 0.1)
in_ph = st.sidebar.slider("pH Level", 4.0, 10.0, 7.4, 0.05)
in_ec = st.sidebar.slider("Conductivity - EC (µS/cm)", 0.0, 2500.0, 430.0, 10.0)
in_do = st.sidebar.slider("Dissolved Oxygen - DO (mg/L)", 0.0, 14.0, 1.1, 0.1)
in_turbidity = st.sidebar.slider("Turbidity (NTU)", 0.0, 500.0, 30.0, 1.0)
in_season = st.sidebar.selectbox("Season", ["Winter", "Pre Monsoon", "Monsoon", "Post Monsoon"], index=2)

input_df = pd.DataFrame([{
    "Temperature": in_temp,
    "pH": in_ph,
    "Conductivity": in_ec,
    "DO": in_do,
    "Turbidity": in_turbidity,
    "Season": in_season,
    "Date": pd.Timestamp(2021, SEASON_MONTH[in_season], 15),
}])

X_input_scaled = preprocessor.transform(input_df)
pred_class = int(active_model.predict(X_input_scaled)[0])
pred_probs = active_model.predict_proba(X_input_scaled)[0]
wqi_val = compute_quality_score(in_temp, in_ph, in_ec, in_do, in_turbidity)

st.title("🌊 AI-Based Water Quality Monitoring, Prediction & XAI System")
st.markdown(
    "River water quality assessment from the **REACH Dhaka river monitoring data (2017–2021)** using the five proposal parameters: pH, Temperature, Conductivity, Dissolved Oxygen and Turbidity."
)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🎯 Real-Time Prediction & Gauge",
    "📡 IoT Live Stream Simulator",
    "🔮 Future Quality Forecasting",
    "🧠 Explainable AI (SHAP)",
    "📊 Model Benchmark & Metrics",
    "🗺️ EDA, Map & Anomaly Detection",
])

with tab1:
    col1, col2, col3 = st.columns([1.2, 1.1, 1.2])

    status_label = CLASS_NAMES[pred_class]
    status_css = (
        "status-normal" if pred_class == 0
        else ("status-polluted" if pred_class == 1 else "status-hazardous")
    )

    with col1:
        st.subheader("Classification Verdict")
        st.markdown(
            f'<div class="metric-card">Predicted Status:<br><span class="{status_css}">{status_label.upper()}</span></div>',
            unsafe_allow_html=True,
        )
        st.write("")
        prob_df = pd.DataFrame({
            "Class": [CLASS_NAMES[i] for i in range(len(pred_probs))],
            "Probability (%)": np.round(pred_probs * 100, 2),
        })
        fig_prob = px.bar(
            prob_df, x="Probability (%)", y="Class", orientation="h",
            color="Class",
            color_discrete_map={"Normal": "#10b981", "Polluted": "#f59e0b", "Hazardous": "#ef4444"},
            text="Probability (%)",
            height=220,
        )
        fig_prob.update_layout(showlegend=False, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_prob, use_container_width=True)

    with col2:
        st.subheader("Water Quality Score")
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=round(wqi_val, 1),
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": "Quality Score (100 = within all limits)"},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1},
                    "bar": {"color": "#38bdf8"},
                    "steps": [
                        {"range": [0, GAUGE_BANDS[0]], "color": "#991b1b"},
                        {"range": [GAUGE_BANDS[0], GAUGE_BANDS[1]], "color": "#92400e"},
                        {"range": [GAUGE_BANDS[1], 100], "color": "#065f46"},
                    ],
                },
            )
        )
        fig_gauge.update_layout(height=300, margin=dict(l=20, r=20, t=40, b=10))
        st.plotly_chart(fig_gauge, use_container_width=True)

    with col3:
        st.subheader("Multi-Model Consensus")
        consensus_rows = []
        for m_name, m_clf in models.items():
            p = int(m_clf.predict(X_input_scaled)[0])
            conf = float(np.max(m_clf.predict_proba(X_input_scaled)[0]) * 100)
            consensus_rows.append({
                "Model": m_name,
                "Prediction": CLASS_NAMES[p],
                "Confidence (%)": round(conf, 1),
            })
        st.dataframe(pd.DataFrame(consensus_rows), use_container_width=True, hide_index=True)

    st.subheader("📋 Automated Diagnostic & Remediation Advisory")
    alerts = limit_messages({
        "Temperature": in_temp, "pH": in_ph, "Conductivity": in_ec, "DO": in_do, "Turbidity": in_turbidity,
    })
    if not alerts:
        st.success("All five parameters are within the guideline limits.")
    else:
        for sev, msg in alerts:
            (st.error if sev == "severe" else st.warning)(msg)

with tab2:
    st.subheader("📡 Real-Time IoT Sensor Node Telemetry Simulator")
    st.markdown("Simulates live streaming packets from river sensor buoys (Turag, Buriganga, Dhaleshwari, Shitalakhya).")

    sim_col1, sim_col2, sim_col3 = st.columns([1, 1, 2])
    with sim_col1:
        sim_river = st.selectbox("Select Monitoring Station River", sorted(clean_df["River"].unique()))
    with sim_col2:
        n_packets = st.slider("Packets to Stream", 5, 30, 12)
    with sim_col3:
        run_stream = st.button("▶️ Start Live Sensor Telemetry Stream", type="primary")

    if run_stream:
        river_pool = clean_df[clean_df["River"] == sim_river]
        if len(river_pool) < 5:
            river_pool = clean_df

        stream_placeholder = st.empty()
        chart_placeholder = st.empty()
        stream_records = []

        for step in range(n_packets):
            sample_row = river_pool.sample(1, random_state=int(time.time() * 1000) % 100000).iloc[0].copy()
            sample_row["pH"] = round(float(np.clip(sample_row["pH"] + np.random.normal(0, 0.08), 4.5, 9.5)), 2)
            sample_row["DO"] = round(float(np.clip(sample_row["DO"] + np.random.normal(0, 0.25), 0.0, 13.0)), 2)
            sample_row["Temperature"] = round(float(np.clip(sample_row["Temperature"] + np.random.normal(0, 0.3), 15.0, 42.0)), 2)
            sample_row["Turbidity"] = round(float(max(0.0, sample_row["Turbidity"] + np.random.normal(0, 2.5))), 2)
            sample_row["Conductivity"] = round(float(max(0.0, sample_row["Conductivity"] + np.random.normal(0, 8.0))), 1)

            pkt_df = pd.DataFrame([sample_row])
            X_pkt = preprocessor.transform(pkt_df)
            pkt_pred = int(active_model.predict(X_pkt)[0])
            pkt_wqi = compute_quality_score(
                sample_row["Temperature"], sample_row["pH"], sample_row["Conductivity"],
                sample_row["DO"], sample_row["Turbidity"]
            )

            stream_records.append({
                "Packet #": step + 1,
                "Timestamp": pd.Timestamp.now().strftime("%H:%M:%S"),
                "River": sim_river,
                "Temp (°C)": sample_row["Temperature"],
                "pH": sample_row["pH"],
                "DO (mg/L)": sample_row["DO"],
                "Turbidity (NTU)": sample_row["Turbidity"],
                "EC (µS/cm)": sample_row["Conductivity"],
                "Quality Score": round(pkt_wqi, 1),
                "AI Status": CLASS_NAMES[pkt_pred],
            })

            live_df = pd.DataFrame(stream_records)
            with stream_placeholder.container():
                st.dataframe(live_df.tail(6), use_container_width=True, hide_index=True)

            with chart_placeholder.container():
                fig_live = px.line(
                    live_df, x="Packet #", y=["Quality Score", "DO (mg/L)", "pH"],
                    markers=True, title=f"Live Telemetry Feed — {sim_river} Node"
                )
                st.plotly_chart(fig_live, use_container_width=True)

            time.sleep(0.25)
        st.success(f"Completed streaming {n_packets} telemetry packets from {sim_river}.")

with tab3:
    st.subheader("🔮 Time-Series Water Quality Forecasting")
    f_col1, f_col2, f_col3 = st.columns([1.2, 1, 1])
    with f_col1:
        fc_river = st.selectbox("Select River / Basin", ["All Rivers"] + sorted(clean_df["River"].unique()))
    with f_col2:
        fc_param = st.selectbox("Parameter to Forecast", FORECAST_COLS)
    with f_col3:
        fc_months = st.slider("Forecast Horizon (Months)", 3, 18, 6)

    hist_df, fut_df = forecast_river_wqi(clean_df, fc_river, horizon_steps=fc_months)

    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(
        x=hist_df["Date"], y=hist_df[fc_param],
        mode="lines+markers", name="Historical Monthly Mean",
        line=dict(color="#38bdf8", width=2.5)
    ))
    fig_fc.add_trace(go.Scatter(
        x=fut_df["Date"], y=fut_df[f"{fc_param}_Forecast"],
        mode="lines+markers", name="AI Forecast",
        line=dict(color="#f59e0b", width=3, dash="dash")
    ))
    fig_fc.add_trace(go.Scatter(
        x=pd.concat([fut_df["Date"], fut_df["Date"][::-1]]),
        y=pd.concat([fut_df[f"{fc_param}_Upper"], fut_df[f"{fc_param}_Lower"][::-1]]),
        fill="toself", fillcolor="rgba(245, 158, 11, 0.2)",
        line=dict(color="rgba(255,255,255,0)"),
        name="80% Confidence Interval"
    ))
    fig_fc.update_layout(
        title=f"{fc_river} — {fc_param} Historical Trend & {fc_months}-Month Forecast",
        xaxis_title="Date", yaxis_title=fc_param, height=430
    )
    st.plotly_chart(fig_fc, use_container_width=True)
    st.dataframe(fut_df[["Date", f"{fc_param}_Forecast", f"{fc_param}_Lower", f"{fc_param}_Upper"]], use_container_width=True, hide_index=True)

with tab4:
    st.subheader(f"🧠 Explainable AI (SHAP) — Explaining: {selected_model_name}")
    st.markdown("Dynamically explains **why** the selected model classified the current water sample and which features drive predictions globally.")

    X_test_sample = artifacts["X_test"][:120]

    try:
        target_estimator = active_model
        if selected_model_name == "Voting Ensemble":
            target_estimator = active_model.estimators_[0]
            st.info(f"Using primary base estimator ({type(target_estimator).__name__}) of Voting Ensemble for exact TreeSHAP attribution.")

        if hasattr(target_estimator, "estimators_") or selected_model_name in ("XGBoost", "LightGBM", "Gradient Boosting"):
            explainer = shap.TreeExplainer(target_estimator)
            shap_vals_global = explainer.shap_values(X_test_sample)
            shap_vals_local = explainer.shap_values(X_input_scaled)
        else:
            bg = shap.kmeans(artifacts["X_train"], 20)
            explainer = shap.KernelExplainer(target_estimator.predict_proba, bg)
            shap_vals_global = explainer.shap_values(X_test_sample[:40])
            shap_vals_local = explainer.shap_values(X_input_scaled)

        if isinstance(shap_vals_local, list):
            local_contrib = shap_vals_local[pred_class][0]
            global_contrib = shap_vals_global[pred_class]
        elif shap_vals_local.ndim == 3:
            local_contrib = shap_vals_local[0, :, pred_class]
            global_contrib = shap_vals_global[:, :, pred_class]
        else:
            local_contrib = shap_vals_local[0]
            global_contrib = shap_vals_global

        contrib_df = pd.DataFrame({
            "Feature": feature_names,
            "SHAP Impact": local_contrib,
            "Abs Impact": np.abs(local_contrib),
        }).sort_values("Abs Impact", ascending=False)

        top3 = contrib_df.head(3)
        reason_str = ", ".join([
            f"**{r['Feature']}** ({'+' if r['SHAP Impact'] > 0 else ''}{r['SHAP Impact']:.3f})"
            for _, r in top3.iterrows()
        ])
        st.success(f"**Why '{CLASS_NAMES[pred_class]}'?** Top contributing factors for this sample: {reason_str}.")

        s_col1, s_col2 = st.columns(2)
        with s_col1:
            st.markdown("#### Local Sample Feature Contributions")
            fig_local = px.bar(
                contrib_df.head(10).iloc[::-1],
                x="SHAP Impact", y="Feature", orientation="h",
                color=contrib_df.head(10).iloc[::-1]["SHAP Impact"] > 0,
                color_discrete_map={True: "#ef4444", False: "#10b981"},
                title=f"Local Attribution for Class: {CLASS_NAMES[pred_class]}",
            )
            fig_local.update_layout(showlegend=False, height=400)
            st.plotly_chart(fig_local, use_container_width=True)

        with s_col2:
            st.markdown("#### Global Feature Importance (Beeswarm Summary)")
            fig_bee, ax = plt.subplots(figsize=(6, 4.5))
            shap.summary_plot(global_contrib, X_test_sample[:len(global_contrib)], feature_names=feature_names, show=False, max_display=10)
            st.pyplot(fig_bee, clear_figure=True)

    except Exception as e:
        st.warning(f"SHAP visualization fallback triggered ({e}). Showing feature importances.")
        if hasattr(active_model, "feature_importances_"):
            imp_df = pd.DataFrame({"Feature": feature_names, "Importance": active_model.feature_importances_}).sort_values("Importance", ascending=True)
            st.plotly_chart(px.bar(imp_df.tail(10), x="Importance", y="Feature", orientation="h"), use_container_width=True)

with tab5:
    st.subheader("📊 Multi-Model Benchmark (Imbalance-Aware Evaluation)")
    st.markdown("Because real-world river datasets are class-imbalanced, **Macro F1**, **Macro Recall**, and **ROC-AUC** are prioritized alongside Accuracy.")

    st.dataframe(metrics_df, use_container_width=True, hide_index=True)
    _yt = np.asarray(artifacts["y_test"])
    st.caption(
        f"Majority-class baseline accuracy on this test set: {np.bincount(_yt).max() / len(_yt):.1%} "
        f"({len(_yt)} test rows). Labels are rule-based on the same five parameters, so high scores mean "
        "the models learned the labelling rules."
    )

    m_col1, m_col2 = st.columns(2)
    with m_col1:
        fig_bench = px.bar(
            metrics_df.melt(id_vars="Model", value_vars=["Accuracy", "Macro F1", "ROC-AUC (OvR)"]),
            x="Model", y="value", color="variable", barmode="group",
            title="Model Comparison Across Key Metrics",
        )
        st.plotly_chart(fig_bench, use_container_width=True)

    with m_col2:
        cm = eval_details[selected_model_name]["confusion_matrix"]
        labels = [CLASS_NAMES[i] for i in [0, 1, 2]]
        fig_cm = px.imshow(
            cm, text_auto=True, x=labels, y=labels,
            color_continuous_scale="Blues",
            labels=dict(x="Predicted Label", y="True Label", color="Count"),
            title=f"Confusion Matrix — {selected_model_name}",
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    st.markdown(f"#### Detailed Classification Report — {selected_model_name}")
    rep_df = pd.DataFrame(eval_details[selected_model_name]["classification_report"]).T
    st.dataframe(rep_df.round(3), use_container_width=True)

with tab6:
    st.subheader("🗺️ Exploratory Data Analysis, Geospatial Risk Map & Anomaly Detection")

    e_col1, e_col2, e_col3, e_col4 = st.columns(4)
    e_col1.metric("Total Clean Samples", len(clean_df))
    e_col2.metric("Monitored Rivers/Canals", clean_df["River"].nunique())
    e_col3.metric("Mean Quality Score", round(clean_df["Quality_Score"].mean(), 1))
    e_col4.metric("Hazardous Samples (%)", f"{round((clean_df['Quality_Class'] == 2).mean() * 100, 1)}%")

    if "Latitude" in clean_df.columns and "Longitude" in clean_df.columns:
        st.markdown("#### Geospatial River Monitoring Stations (Dhaka & Surrounding Basins)")
        map_df = clean_df.groupby(["River", "Location", "Latitude", "Longitude"], as_index=False).agg(
            Mean_Score=("Quality_Score", "mean"),
            Mean_DO=("DO", "mean"),
            Mean_pH=("pH", "mean"),
            Samples=("Quality_Score", "count"),
        )
        fig_map = px.scatter_map(
            map_df, lat="Latitude", lon="Longitude",
            color="Mean_Score", size="Samples",
            hover_name="Location",
            hover_data=["River", "Mean_Score", "Mean_DO", "Mean_pH"],
            color_continuous_scale="RdYlGn",
            center={"lat": map_df["Latitude"].mean(), "lon": map_df["Longitude"].mean()},
            zoom=9.2, height=420,
            map_style="carto-positron",
        )
        st.plotly_chart(fig_map, use_container_width=True)

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("#### Parameter Correlation Matrix")
        corr = clean_df[FEATURE_COLS + ["Quality_Score"]].corr()
        fig_corr = px.imshow(corr.round(2), text_auto=True, color_continuous_scale="RdBu_r", aspect="auto")
        st.plotly_chart(fig_corr, use_container_width=True)

    with c_right:
        st.markdown("#### Seasonal Pollution Distribution")
        fig_box = px.box(
            clean_df, x="Season", y="Quality_Score", color="Season",
            title="Quality Score Across Seasons",
        )
        st.plotly_chart(fig_box, use_container_width=True)

    st.markdown("#### 🚨 Unsupervised Isolation Forest & WHO Threshold Anomaly Alerts")
    anom_df = detect_anomalies(clean_df, contamination=0.05)
    flagged = anom_df[anom_df["Anomaly_Flag"] == "Anomaly"][
        ["Date", "River", "Location", "pH", "DO", "Conductivity", "Turbidity", "Quality_Score", "Anomaly_Score", "Alert_Reason"]
    ].sort_values("Anomaly_Score", ascending=False)
    st.write(f"Detected **{len(flagged)}** high-severity pollution / sensor anomalies:")
    st.dataframe(flagged.head(25), use_container_width=True, hide_index=True)