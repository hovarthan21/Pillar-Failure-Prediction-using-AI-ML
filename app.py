import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import time

from data_generator import generate_pillar_data, PILLAR_CONFIGS
from pinn_model import PINNTrainer, FEATURES

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Pillar Failure Prediction",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
}
.stApp {
    background-color: #0d1117;
    color: #e6edf3;
}
.main-header {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 2.2rem;
    font-weight: 600;
    color: #58a6ff;
    border-bottom: 2px solid #21262d;
    padding-bottom: 0.5rem;
    margin-bottom: 1.5rem;
    letter-spacing: -0.5px;
}
.metric-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 0.5rem;
}
.metric-label {
    font-size: 0.75rem;
    color: #8b949e;
    text-transform: uppercase;
    letter-spacing: 1px;
    font-family: 'IBM Plex Mono', monospace;
}
.metric-value {
    font-size: 2rem;
    font-weight: 700;
    font-family: 'IBM Plex Mono', monospace;
    margin-top: 0.2rem;
}
.safe-color    { color: #3fb950; }
.monitor-color { color: #58a6ff; }
.warning-color { color: #d29922; }
.critical-color{ color: #f85149; }
.section-title {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.9rem;
    color: #8b949e;
    text-transform: uppercase;
    letter-spacing: 2px;
    margin: 1.5rem 0 0.8rem 0;
}
.info-box {
    background: #161b22;
    border-left: 3px solid #58a6ff;
    padding: 0.8rem 1rem;
    border-radius: 0 6px 6px 0;
    font-size: 0.85rem;
    color: #8b949e;
    margin-bottom: 1rem;
}
.stButton > button {
    background: #238636;
    color: white;
    border: none;
    border-radius: 6px;
    font-family: 'IBM Plex Mono', monospace;
    font-weight: 600;
    padding: 0.5rem 1.5rem;
    width: 100%;
}
.stButton > button:hover { background: #2ea043; }
div[data-testid="stSelectbox"] label,
div[data-testid="stSlider"] label,
div[data-testid="stNumberInput"] label {
    color: #8b949e !important;
    font-size: 0.8rem;
    font-family: 'IBM Plex Mono', monospace;
    text-transform: uppercase;
    letter-spacing: 1px;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# PLOTLY THEME
# ─────────────────────────────────────────────
PLOT_LAYOUT = dict(
    paper_bgcolor="#161b22",
    plot_bgcolor="#0d1117",
    font=dict(family="IBM Plex Mono", color="#8b949e", size=11),
    xaxis=dict(gridcolor="#21262d", linecolor="#30363d"),
    yaxis=dict(gridcolor="#21262d", linecolor="#30363d"),
    margin=dict(l=40, r=20, t=40, b=40)
)
RISK_COLORS = {
    "Safe": "#3fb950",
    "Monitor": "#58a6ff",
    "Warning": "#d29922",
    "Critical": "#f85149"
}

# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────
if "trainer" not in st.session_state:
    st.session_state.trainer = None
if "df" not in st.session_state:
    st.session_state.df = None
if "trained" not in st.session_state:
    st.session_state.trained = False
if "eval_results" not in st.session_state:
    st.session_state.eval_results = None


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏗️ Pillar Config")
    st.markdown("---")

    pillar_type = st.selectbox(
        "Pillar Type",
        options=list(PILLAR_CONFIGS.keys()),
        index=0
    )
    cfg = PILLAR_CONFIGS[pillar_type]

    st.markdown(f"""<div class="info-box">
        <b>{cfg['material']}</b><br>{cfg['description']}
    </div>""", unsafe_allow_html=True)

    n_pillars = st.slider("Number of Pillars", 2, 10, 4)
    hours     = st.select_slider("Data Duration", [720, 2160, 4380, 8760], value=4380,
                                  format_func=lambda x: {720:"1 month",2160:"3 months",4380:"6 months",8760:"1 year"}[x])
    epochs    = st.slider("Training Epochs", 50, 500, 150, step=50)
    phys_w    = st.slider("Physics Weight", 0.0, 1.0, 0.3, step=0.05)

    st.markdown("---")

    if st.button("⚡ Generate Data & Train"):
        with st.spinner("Generating synthetic data..."):
            df = generate_pillar_data(pillar_type, n_pillars=n_pillars, hours=hours)
            st.session_state.df = df

        trainer = PINNTrainer(pillar_type, physics_weight=phys_w)
        progress_bar = st.progress(0)
        status_text  = st.empty()

        def cb(epoch, total, tloss, vloss):
            pct = epoch / total
            progress_bar.progress(pct)
            status_text.markdown(
                f"`Epoch {epoch}/{total} | Train: {tloss:.4f} | Val: {vloss:.4f}`"
            )

        trainer.train(df, epochs=epochs, progress_callback=cb)
        progress_bar.progress(1.0)
        status_text.markdown("`✅ Training complete`")

        st.session_state.trainer = trainer
        st.session_state.trained = True
        st.session_state.eval_results = trainer.evaluate(df)

    st.markdown("---")
    st.markdown("<span style='color:#8b949e;font-size:0.75rem;font-family:IBM Plex Mono'>PINN Pillar Failure v1.0</span>", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# MAIN AREA — TABS
# ─────────────────────────────────────────────
st.markdown(f'<div class="main-header">🏗️ Pillar Failure Prediction — {pillar_type}</div>', unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs([
    " Data Overview",
    " Model Training",
    " Predict",
    " Physics"
])


# ── TAB 1: DATA OVERVIEW ──────────────────────
with tab1:
    if st.session_state.df is None:
        st.info("Configure settings in the sidebar and click **Generate Data & Train** to begin.")
    else:
        df = st.session_state.df

        # Top metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-label">Total Readings</div>
                <div class="metric-value" style="color:#58a6ff">{len(df):,}</div>
            </div>""", unsafe_allow_html=True)
        with col2:
            failure_pct = df["failure"].mean() * 100
            st.markdown(f"""<div class="metric-card">
                <div class="metric-label">Failure Events</div>
                <div class="metric-value critical-color">{failure_pct:.1f}%</div>
            </div>""", unsafe_allow_html=True)
        with col3:
            avg_sf = df["safety_factor"].mean()
            sf_color = "safe-color" if avg_sf > 1.5 else "warning-color"
            st.markdown(f"""<div class="metric-card">
                <div class="metric-label">Avg Safety Factor</div>
                <div class="metric-value {sf_color}">{avg_sf:.2f}</div>
            </div>""", unsafe_allow_html=True)
        with col4:
            critical_pct = (df["risk_level"] == "Critical").mean() * 100
            st.markdown(f"""<div class="metric-card">
                <div class="metric-label">Critical Readings</div>
                <div class="metric-value critical-color">{critical_pct:.1f}%</div>
            </div>""", unsafe_allow_html=True)

        # Time series plot — one pillar
        st.markdown('<div class="section-title">Safety Factor Over Time</div>', unsafe_allow_html=True)
        selected_pillar = st.selectbox("Select Pillar", df["pillar_id"].unique())
        pdf = df[df["pillar_id"] == selected_pillar].copy()

        fig = go.Figure()
        for risk, color in RISK_COLORS.items():
            mask = pdf["risk_level"] == risk
            fig.add_trace(go.Scatter(
                x=pdf.loc[mask, "timestamp"], y=pdf.loc[mask, "safety_factor"],
                mode="markers", name=risk,
                marker=dict(color=color, size=3, opacity=0.7)
            ))
        fig.add_hline(y=1.0, line_dash="dash", line_color="#f85149", annotation_text="Failure Threshold")
        fig.add_hline(y=1.5, line_dash="dot",  line_color="#d29922", annotation_text="Warning Threshold")
        fig.update_layout(title=f"{selected_pillar} — Safety Factor Timeline", **PLOT_LAYOUT,
                          legend=dict(bgcolor="#161b22", bordercolor="#30363d"))
        st.plotly_chart(fig, use_container_width=True)

        # Load and strain time series
        col_a, col_b = st.columns(2)
        with col_a:
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=pdf["timestamp"], y=pdf["axial_load_kN"],
                                      line=dict(color="#58a6ff", width=1), name="Axial Load"))
            fig2.update_layout(title="Axial Load (kN)", **PLOT_LAYOUT)
            st.plotly_chart(fig2, use_container_width=True)
        with col_b:
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(x=pdf["timestamp"], y=pdf["strain_microstrain"],
                                      line=dict(color="#d29922", width=1), name="Strain"))
            fig3.update_layout(title="Strain (microstrain)", **PLOT_LAYOUT)
            st.plotly_chart(fig3, use_container_width=True)

        # Risk distribution
        st.markdown('<div class="section-title">Risk Distribution Across All Pillars</div>', unsafe_allow_html=True)
        risk_counts = df["risk_level"].value_counts()
        fig4 = go.Figure(go.Bar(
            x=risk_counts.index,
            y=risk_counts.values,
            marker_color=[RISK_COLORS.get(r, "#8b949e") for r in risk_counts.index],
            text=risk_counts.values,
            textposition="outside"
        ))
        fig4.update_layout(title="Reading Count by Risk Level", **PLOT_LAYOUT)
        st.plotly_chart(fig4, use_container_width=True)

        # Correlation heatmap
        st.markdown('<div class="section-title">Feature Correlation Matrix</div>', unsafe_allow_html=True)
        corr = df[FEATURES + ["safety_factor"]].corr()
        fig5 = px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                         text_auto=".2f")
        fig5.update_layout(**PLOT_LAYOUT, title="Correlation Heatmap")
        st.plotly_chart(fig5, use_container_width=True)

        st.markdown('<div class="section-title">Raw Data Sample</div>', unsafe_allow_html=True)
        st.dataframe(df.head(100).style.background_gradient(
            subset=["safety_factor"], cmap="RdYlGn"), use_container_width=True)


# ── TAB 2: MODEL TRAINING ─────────────────────
with tab2:
    if not st.session_state.trained:
        st.info("Train the model first using the sidebar.")
    else:
        trainer = st.session_state.trainer
        ev      = st.session_state.eval_results

        # Metrics
        col1, col2, col3 = st.columns(3)
        metrics = {"MAE": ev["MAE"], "R² Score": ev["R2"], "RMSE": ev["RMSE"]}
        colors  = ["#58a6ff", "#3fb950", "#d29922"]
        for i, (name, val) in enumerate(metrics.items()):
            [col1, col2, col3][i].markdown(f"""<div class="metric-card">
                <div class="metric-label">{name}</div>
                <div class="metric-value" style="color:{colors[i]}">{val}</div>
            </div>""", unsafe_allow_html=True)

        # Training curves
        st.markdown('<div class="section-title">Training Loss Curves</div>', unsafe_allow_html=True)
        hist = trainer.history
        epochs_range = list(range(len(hist["train_loss"])))

        fig_loss = go.Figure()
        fig_loss.add_trace(go.Scatter(x=epochs_range, y=hist["train_loss"],
                                      name="Total Loss", line=dict(color="#58a6ff", width=2)))
        fig_loss.add_trace(go.Scatter(x=epochs_range, y=hist["val_loss"],
                                      name="Val Loss", line=dict(color="#3fb950", width=2)))
        fig_loss.add_trace(go.Scatter(x=epochs_range, y=hist["physics_loss"],
                                      name="Physics Loss", line=dict(color="#d29922", width=1.5, dash="dot")))
        fig_loss.add_trace(go.Scatter(x=epochs_range, y=hist["data_loss"],
                                      name="Data Loss", line=dict(color="#8b949e", width=1.5, dash="dash")))
        fig_loss.update_layout(title="PINN Loss Components", **PLOT_LAYOUT,
                               legend=dict(bgcolor="#161b22"))
        st.plotly_chart(fig_loss, use_container_width=True)

        # Predicted vs Actual
        st.markdown('<div class="section-title">Predicted vs Actual Safety Factor</div>', unsafe_allow_html=True)
        y_true, y_pred = ev["y_true"], ev["y_pred"]
        sample_idx = np.random.choice(len(y_true), size=min(500, len(y_true)), replace=False)

        fig_pva = go.Figure()
        fig_pva.add_trace(go.Scatter(
            x=y_true[sample_idx], y=y_pred[sample_idx],
            mode="markers",
            marker=dict(color="#58a6ff", size=4, opacity=0.6),
            name="Predictions"
        ))
        mn, mx = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
        fig_pva.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx],
                                     mode="lines", line=dict(color="#3fb950", dash="dash"),
                                     name="Perfect Fit"))
        fig_pva.update_layout(title="Predicted vs Actual (sample 500)", **PLOT_LAYOUT,
                               xaxis_title="Actual SF", yaxis_title="Predicted SF")
        st.plotly_chart(fig_pva, use_container_width=True)

        # Residual distribution
        residuals = y_pred - y_true
        fig_res = go.Figure(go.Histogram(
            x=residuals, nbinsx=60,
            marker_color="#58a6ff", opacity=0.8
        ))
        fig_res.add_vline(x=0, line_color="#3fb950", line_dash="dash")
        fig_res.update_layout(title="Residual Distribution (Predicted − Actual)", **PLOT_LAYOUT)
        st.plotly_chart(fig_res, use_container_width=True)


# ── TAB 3: PREDICT ────────────────────────────
with tab3:
    if not st.session_state.trained:
        st.info("Train the model first using the sidebar.")
    else:
        trainer = st.session_state.trainer
        cfg = PILLAR_CONFIGS[pillar_type]

        st.markdown('<div class="section-title">Live Sensor Input</div>', unsafe_allow_html=True)
        st.markdown('<div class="info-box">Enter current sensor readings to predict safety factor and failure risk.</div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            axial   = st.number_input("Axial Load (kN)",     *cfg["axial_load_range"],    value=int(np.mean(cfg["axial_load_range"])))
            lateral = st.number_input("Lateral Load (kN)",   *cfg["lateral_load_range"],  value=int(np.mean(cfg["lateral_load_range"])))
            vibr    = st.number_input("Vibration (Hz)",      *map(float, cfg["vibration_range"]),     value=float(np.mean(cfg["vibration_range"])))
            temp    = st.number_input("Temperature (°C)",    *map(float, cfg["temperature_range"]),   value=float(np.mean(cfg["temperature_range"])))
        with col2:
            strain  = st.number_input("Strain (microstrain)",*cfg["strain_range"],        value=int(np.mean(cfg["strain_range"])))
            displ   = st.number_input("Displacement (mm)",   *map(float, cfg["displacement_range"]),  value=float(np.mean(cfg["displacement_range"])))
            load_r  = round(axial / cfg["capacity_kN"], 4)
            st.markdown(f"""<div class="metric-card" style="margin-top:1.9rem">
                <div class="metric-label">Load Ratio (auto)</div>
                <div class="metric-value" style="color:#58a6ff">{load_r:.3f}</div>
            </div>""", unsafe_allow_html=True)

        if st.button("🔮 Run Prediction"):
            result = trainer.predict_single({
                "axial_load_kN": axial, "lateral_load_kN": lateral,
                "vibration_hz": vibr, "temperature_c": temp,
                "strain_microstrain": strain, "displacement_mm": displ,
                "load_ratio": load_r
            })

            st.markdown("---")
            r_col = {"Safe":"safe-color","Monitor":"monitor-color",
                     "Warning":"warning-color","Critical":"critical-color"}[result["risk_level"]]

            c1, c2, c3 = st.columns(3)
            c1.markdown(f"""<div class="metric-card">
                <div class="metric-label">Safety Factor</div>
                <div class="metric-value {r_col}">{result['safety_factor']}</div>
            </div>""", unsafe_allow_html=True)
            c2.markdown(f"""<div class="metric-card">
                <div class="metric-label">Risk Level</div>
                <div class="metric-value {r_col}">{result['risk_level']}</div>
            </div>""", unsafe_allow_html=True)
            c3.markdown(f"""<div class="metric-card">
                <div class="metric-label">Failure Probability</div>
                <div class="metric-value {r_col}">{result['failure_probability_pct']}%</div>
            </div>""", unsafe_allow_html=True)

            # Gauge chart
            fig_g = go.Figure(go.Indicator(
                mode="gauge+number",
                value=result["safety_factor"],
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": "Safety Factor", "font": {"color": "#8b949e", "size": 14}},
                gauge={
                    "axis": {"range": [0, 3], "tickcolor": "#8b949e"},
                    "bar":  {"color": RISK_COLORS[result["risk_level"]]},
                    "steps": [
                        {"range": [0, 1.0], "color": "#2d1b1b"},
                        {"range": [1.0, 1.5], "color": "#2d2410"},
                        {"range": [1.5, 2.0], "color": "#0d1b2d"},
                        {"range": [2.0, 3.0], "color": "#0d2d0f"},
                    ],
                    "threshold": {"line": {"color": "#f85149", "width": 3}, "value": 1.0}
                }
            ))
            fig_g.update_layout(paper_bgcolor="#161b22", font=dict(color="#8b949e"),
                                 height=300, margin=dict(l=30, r=30, t=30, b=10))
            st.plotly_chart(fig_g, use_container_width=True)


# ── TAB 4: PHYSICS ────────────────────────────
with tab4:
    st.markdown('<div class="section-title">Physics Equations Used Per Pillar Type</div>', unsafe_allow_html=True)

    physics_info = {
        "Metro Rail":       ("Miner's Rule — Fatigue Damage",  "D = Σ(n/N)  where  N = (S_limit / S_amp)^m\nFailure when D ≥ 1.0"),
        "Bridge":           ("HEC-18 Scour Formula",           "y_s = K · y₁ · Fr^0.43\nFailure when scour depth > 3× pier width"),
        "Building Column":  ("Euler Buckling",                  "P_cr = π² · E · I / (K·L)²\nFailure when axial load > P_cr"),
        "Mining Pillar":    ("Mohr-Coulomb Failure",            "τ = c + σ · tan(φ)\nFailure when shear stress > shear strength"),
        "Offshore":         ("Morison Wave Equation",           "F = ½·Cd·ρ·D·u|u| + Cm·ρ·(πD²/4)·(du/dt)\nFailure when wave force > structural capacity"),
    }

    for ptype, (eq_name, eq_formula) in physics_info.items():
        active = "🟢" if ptype == pillar_type else "⚪"
        st.markdown(f"""<div class="metric-card" style="margin-bottom:0.8rem">
            <div class="metric-label">{active} {ptype}</div>
            <div style="color:#58a6ff;font-weight:600;margin:0.4rem 0">{eq_name}</div>
            <pre style="color:#8b949e;font-family:'IBM Plex Mono',monospace;font-size:0.8rem;margin:0">{eq_formula}</pre>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<div class="section-title">How PINN Works</div>', unsafe_allow_html=True)
    st.markdown("""<div class="info-box">
        <b>Physics-Informed Neural Network (PINN)</b> combines two loss signals:<br><br>
        <b>1. Data Loss</b> — MSE between predicted and actual safety factors from sensor data.<br>
        <b>2. Physics Loss</b> — Penalizes predictions that violate the physics constraint:
        safety factor must decrease as load ratio increases (∂SF/∂load_ratio &lt; 0).<br><br>
        <b>Total Loss = (1 − α) × Data Loss + α × Physics Loss</b><br>
        where α = physics weight (set in sidebar).
    </div>""", unsafe_allow_html=True)
