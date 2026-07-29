# 🔋 EV Battery Management System (BMS) Virtual Sensor

**An Edge-Deployable Machine Learning Architecture for State of Charge (SOC) Estimation**

This repository contains an industrial proof of concept for a next-generation Battery Management System (BMS). It bridges the gap between raw electrical telemetry and advanced data analytics by fusing a physics-informed **XGBoost** model with an **Extended Kalman Filter (EKF)**. 

The objective is to provide highly accurate, real-time SOC estimation that is mathematically robust against high-frequency sensor noise (EMI), sudden transient load anomalies, and long-term capacity fade (SOH degradation).

🚀 **Live Interactive Demo:** [Click here to launch the BMS Virtual Sensor](http://localhost:8501/)

---

## ⚙️ Core Architecture & Methodology

Traditional Coulomb counting suffers from compounding integration drift, while pure black-box neural networks lack safety-critical bounding. This project solves these issues using a hybrid Instrumentation & Control (I&C) approach:

*   **Physics-Informed Feature Engineering:** Extracts deep thermodynamic and electrochemical insights, including C-Rates, thermal gradients ($\Delta T/\Delta t$), and Pseudo-SOH rolling memory.
*   **XGBoost State Predictor:** A Gradient Boosted Tree algorithm acts as the core state-transition model, aggressively suppressing extreme outlier predictions (minimizing RMSE) compared to Random Forest and PyTorch LSTM baselines.
*   **Closed-Loop EKF Fusion:** Treats the ML prediction as an open-loop process update, using real-time terminal voltage measurements as a feedback loop to dynamically correct drift.

---

## 📊 Key Results & Diagnostics

Tested against the NASA Prognostics Data Repository (B0018 Lithium-ion dataset) using a strict chronological time-series split to prevent data leakage.

| Model | Mean Absolute Error (MAE) | Root Mean Squared Error (RMSE) | $R^2$ Score |
| :--- | :--- | :--- | :--- |
| **Random Forest (Baseline)** | 0.96% | 2.02% | 0.9959 |
| **XGBoost (Champion)** | 1.10% | 1.84% | 0.9966 |
| **PyTorch LSTM (Baseline)** | 3.26% | 6.11% | 0.9626 |

*Statistical significance of XGBoost's superior outlier suppression was verified via a Wilcoxon Signed-Rank Test (p < 0.05).*

### Forensic Time-Series Analysis
The repository includes advanced diagnostic visualizations (via SHAP and Bland-Altman plots) to isolate edge-case breakdowns. The models maintain an $R^2$ > 0.95 even when subjected to 20% injected signal noise, proving high resilience for harsh industrial hardware environments.

---

## 🖥️ Interactive Edge Simulation (Streamlit)

This project includes a deployable `Streamlit` dashboard acting as a **BMS Virtual Sensor Test Bench**. It allows users to simulate edge-deployment conditions in real-time.

**Interactive Features:**
*   **Degradation Slider:** Dynamically lower the State of Health (SOH) to observe how the model compensates for aged battery capacity.
*   **Noise Injection:** Simulate electromagnetic interference (EMI) on the voltage sensors.
*   **Transient Load Toggle:** Trigger sudden current cut-offs to test the model's reaction to voltage rebound anomalies.

---

## 🚀 Installation & Usage

**1. Clone the repository:**
```bash
git clone [https://github.com/YOUR_USERNAME/ev-battery-soc-estimation-bms.git](https://github.com/YOUR_USERNAME/ev-battery-soc-estimation-bms.git)
cd ev-battery-soc-estimation-bms
