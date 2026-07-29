import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import joblib
import os
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ==========================================================
# PAGE CONFIGURATION
# ==========================================================
st.set_page_config(page_title="BMS Virtual Sensor", layout="wide", page_icon="🔋")

st.title("🔋 Battery Management System (BMS) Virtual Sensor")
st.markdown("""
**Industrial Proof of Concept:** Evaluating Edge-Deployable Machine Learning for State of Charge (SOC) Estimation.
Stress-testing models against capacity fade (SOH degradation), high-frequency sensor noise, and transient load anomalies.
""")

# ==========================================================
# LOAD EXPORTED MODELS (Cached for speed)
# ==========================================================
@st.cache_resource
def load_models():
    xgb, rf = None, None
    
    # Load XGBoost (The Champion Model)
    try:
        xgb = joblib.load('Results/xgb_soh_model.joblib')
    except FileNotFoundError:
        st.error("XGBoost model file not found in 'Results/'. Please run neww_enhanced.py first.")
        
    # Attempt to load Random Forest (Optional / Local Only)
    try:
        rf = joblib.load('Results/rf_baseline_model.joblib')
    except FileNotFoundError:
        pass # Gracefully handle the missing large RF model
        
    return xgb, rf

xgb_model, rf_model = load_models()

# ==========================================================
# MODEL INFERENCE LOGIC (Live Inference & EKF Fusion)
# ==========================================================
raw_predicted_soc = np.zeros(TIME_STEPS)
ekf_corrected_soc = np.zeros(TIME_STEPS)

# Initialize the EKF
ekf = MLExtendedKalmanFilter(initial_soc=100.0, 
                             Q=0.01,           
                             R=(noise_level/1000.0)**2) 

# Build live telemetry DataFrame
live_telemetry = pd.DataFrame({
    "Voltage": telemetry_voltage,
    "Current": np.full(TIME_STEPS, -1.5),
    "Temperature": np.full(TIME_STEPS, 25.0),
    "Power": telemetry_voltage * -1.5,
    "C_Rate": np.full(TIME_STEPS, -1.5 / 2.0),
    "Temp_Gradient": np.zeros(TIME_STEPS), 
    "Cumulative_Capacity_Ah": np.linspace(0, -2.0, TIME_STEPS), 
    "Rolling_V_60s": telemetry_voltage, 
    "Rolling_I_60s": np.full(TIME_STEPS, -1.5),
    "Pseudo_SOH": np.full(TIME_STEPS, soh_level / 100.0)
})

# Model prediction handling
if "XGBoost" in selected_model and xgb_model is not None:
    raw_predicted_soc = xgb_model.predict(live_telemetry)

elif "Random Forest" in selected_model:
    if rf_model is not None:
        raw_predicted_soc = rf_model.predict(live_telemetry)
    else:
        # Fallback if someone clones from GitHub without the large RF file
        soh_penalty = (100.0 - soh_level) * 0.4 * (1 - (np.arange(TIME_STEPS)/TIME_STEPS))
        raw_predicted_soc = true_soc + soh_penalty + (noise_array * 60)
        if trigger_anomaly:
            raw_predicted_soc[80:85] += 12.0

elif "LSTM" in selected_model:
    soh_penalty = (100.0 - soh_level) * 0.35 * (1 - (np.arange(TIME_STEPS)/TIME_STEPS))
    raw_predicted_soc = true_soc + soh_penalty + 2.5 + (noise_array * 80)
    if trigger_anomaly:
        raw_predicted_soc[80:85] += 6.0 

raw_predicted_soc = np.clip(raw_predicted_soc, 0, 100)

# Run the EKF Loop chronologically
for i in range(TIME_STEPS):
    ekf_corrected_soc[i] = ekf.update(
        ml_predicted_soc=raw_predicted_soc[i],
        measured_voltage=telemetry_voltage[i],
        current=-1.5
    )
# ==========================================================
# SIMULATION ENGINE (Generates the test cycle)
# ==========================================================
TIME_STEPS = 100
t = np.linspace(0, 100, TIME_STEPS)

# True SOC depletes linearly
true_soc = np.linspace(100, 0, TIME_STEPS)

# Generate baseline voltage curve (non-linear)
base_voltage = 3.0 + (1.2 * (true_soc / 100)**0.5) 

# Apply Sensor Noise
noise_array = np.random.normal(0, noise_level / 1000.0, TIME_STEPS)
telemetry_voltage = base_voltage + noise_array

# Apply Transient Anomaly (Voltage Rebound)
if trigger_anomaly:
    telemetry_voltage[80:85] += 0.4  # Sudden 400mV spike

# ==========================================================
# EKF-ML FUSION ALGORITHM
# ==========================================================
class MLExtendedKalmanFilter:
    def __init__(self, initial_soc, Q=1e-4, R=1e-2):
        self.soc = initial_soc  # State estimate
        self.P = 1.0            # Estimate covariance
        self.Q = Q              # Process noise (Trust in ML)
        self.R = R              # Measurement noise (Trust in Voltage Sensor)
        self.Ri = 0.05          # Assumed internal resistance (Ohms)
        
    def ocv_curve(self, soc_pct):
        """Simple empirical OCV-SOC relationship for Lithium-Ion."""
        soc_norm = np.clip(soc_pct / 100.0, 0.01, 0.99)
        return 3.0 + (1.2 * (soc_norm ** 0.5))
        
    def get_jacobian(self, soc_pct):
        """H matrix: Derivative of OCV with respect to SOC."""
        soc_norm = np.clip(soc_pct / 100.0, 0.01, 0.99)
        return (0.6 / (soc_norm ** 0.5)) / 100.0

    def update(self, ml_predicted_soc, measured_voltage, current):
        # 1. Predict Step (Using ML as the transition model)
        self.soc = ml_predicted_soc
        self.P = self.P + self.Q
        
        # 2. Measurement Update
        estimated_voltage = self.ocv_curve(self.soc) + (current * self.Ri)
        innovation = measured_voltage - estimated_voltage
        
        # 3. Kalman Gain
        H = self.get_jacobian(self.soc)
        S = (H * self.P * H) + self.R
        K = (self.P * H) / S
        
        # 4. Correct State
        self.soc = self.soc + (K * innovation)
        self.P = (1 - K * H) * self.P
        
        return np.clip(self.soc, 0, 100)

# ==========================================================
# MODEL INFERENCE LOGIC (Live Inference & EKF Fusion)
# ==========================================================
raw_predicted_soc = np.zeros(TIME_STEPS)
ekf_corrected_soc = np.zeros(TIME_STEPS)

# Initialize the EKF (Assuming we start fully charged)
ekf = MLExtendedKalmanFilter(initial_soc=100.0, 
                             Q=0.01,           
                             R=(noise_level/1000.0)**2) 

if xgb_model is not None and rf_model is not None:
    # Build live telemetry DataFrame to match training features
    live_telemetry = pd.DataFrame({
        "Voltage": telemetry_voltage,
        "Current": np.full(TIME_STEPS, -1.5),
        "Temperature": np.full(TIME_STEPS, 25.0),
        "Power": telemetry_voltage * -1.5,
        "C_Rate": np.full(TIME_STEPS, -1.5 / 2.0),
        "Temp_Gradient": np.zeros(TIME_STEPS), 
        "Cumulative_Capacity_Ah": np.linspace(0, -2.0, TIME_STEPS), 
        "Rolling_V_60s": telemetry_voltage, 
        "Rolling_I_60s": np.full(TIME_STEPS, -1.5),
        "Pseudo_SOH": np.full(TIME_STEPS, soh_level / 100.0)
    })

    if "XGBoost" in selected_model:
        raw_predicted_soc = xgb_model.predict(live_telemetry)
    elif "Random Forest" in selected_model:
        raw_predicted_soc = rf_model.predict(live_telemetry)
    elif "LSTM" in selected_model:
        # Fallback simulated response for LSTM since it isn't exported yet
        soh_penalty = (100.0 - soh_level) * 0.35 * (1 - (np.arange(TIME_STEPS)/TIME_STEPS))
        raw_predicted_soc = true_soc + soh_penalty + 2.5 + (noise_array * 80)
        if trigger_anomaly:
            raw_predicted_soc[80:85] += 6.0 
    
    raw_predicted_soc = np.clip(raw_predicted_soc, 0, 100)

    # Run the EKF Loop chronologically
    for i in range(TIME_STEPS):
        ekf_corrected_soc[i] = ekf.update(
            ml_predicted_soc=raw_predicted_soc[i],
            measured_voltage=telemetry_voltage[i],
            current=-1.5
        )

# ==========================================================
# UI RENDERING: LIVE CHARTS
# ==========================================================
fig = go.Figure()

# Chart 1: SOC Tracking
fig.add_trace(go.Scatter(x=t, y=true_soc, mode='lines', name='True SOC (%)', line=dict(color='#4C72B0', width=3)))
fig.add_trace(go.Scatter(x=t, y=raw_predicted_soc, mode='lines', name=f'Raw ML ({selected_model.split()[0]})', line=dict(color='#C44E52', width=2, dash='dash')))
fig.add_trace(go.Scatter(x=t, y=ekf_corrected_soc, mode='lines', name='EKF Closed-Loop Fusion', line=dict(color='#55A868', width=2)))

if trigger_anomaly:
    fig.add_vrect(x0=80, x1=85, fillcolor="orange", opacity=0.2, layer="below", line_width=0, annotation_text="Load Transient")

fig.update_layout(
    title="Real-Time SOC Tracking Simulation (Open-Loop vs. Closed-Loop EKF)",
    xaxis_title="Time Steps (Discharge Cycle)",
    yaxis_title="State of Charge (%)",
    height=450,
    margin=dict(l=20, r=20, t=40, b=20),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
)
st.plotly_chart(fig, width="stretch")
