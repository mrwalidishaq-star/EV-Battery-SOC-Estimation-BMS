# ==========================================================
# IMPORTS
# ==========================================================
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg') # Ensures plots can be saved in headless environments
import matplotlib.pyplot as plt
import os
import seaborn as sns
import shap
import scipy.stats as stats
import joblib 

from sklearn.model_selection import train_test_split, cross_val_score, learning_curve
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

import warnings
warnings.filterwarnings('ignore')

# ==========================================================
# CONFIGURATION
# ==========================================================
RESULTS_DIR = 'Results'
os.makedirs(RESULTS_DIR, exist_ok=True)
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
sns.set_theme(style="whitegrid")

print("=" * 60)
print("BATTERY SOC ML ESTIMATION PIPELINE")
print("=" * 60)

# ==========================================================
# ROBUST FEATURE ENGINEERING PIPELINE
# ==========================================================
print("\n[1] Loading and engineering physics-informed features...")

def engineer_features(data, nominal_capacity_ah=2.0):
    """
    Applies physics-based feature engineering safely to any dataset.
    Nominal capacity defaults to 2.0Ah (Standard for 18650 cells like B0018).
    """
    temp_df = data.copy()
    
    # Base Electrical Features
    temp_df["Power"] = temp_df["Voltage"] * temp_df["Current"]
    temp_df["Abs_Current"] = np.abs(temp_df["Current"])
    
    # 1. Advanced Physics: C-Rate
    temp_df["C_Rate"] = temp_df["Current"] / nominal_capacity_ah
    
    # 2. Thermal Dynamics: Temperature Gradient (dT/dt)
    temp_df["Temp_Gradient"] = temp_df["Temperature"].diff().fillna(0)
    
    # 3. Physics-Informed: Cumulative Capacity
    temp_df["Cumulative_Capacity_Ah"] = (temp_df["Current"] / 3600).cumsum()
    
    # 4. System Memory: Rolling Features 
    temp_df["Rolling_V_60s"] = temp_df["Voltage"].rolling(window=60, min_periods=1).mean()
    temp_df["Rolling_I_60s"] = temp_df["Current"].rolling(window=60, min_periods=1).mean()
    
    # 5. State of Health (SOH) / Aging Proxy 
    temp_df['Lifetime_Ah_Processed'] = (temp_df['Abs_Current'] / 3600).cumsum()
    max_lifetime_ah = temp_df['Lifetime_Ah_Processed'].max()
    
    if max_lifetime_ah > 0:
        temp_df['Pseudo_SOH'] = 1.0 - (temp_df['Lifetime_Ah_Processed'] / max_lifetime_ah)
    else:
        temp_df['Pseudo_SOH'] = 1.0
        
    return temp_df.dropna().reset_index(drop=True)

# Load and process raw data
raw_df = pd.read_csv("B0018_SOC_CoulombCounting.csv")
df = engineer_features(raw_df)

FEATURES = [
    "Voltage", "Current", "Temperature", "Power", 
    "C_Rate", "Temp_Gradient", 
    "Cumulative_Capacity_Ah", "Rolling_V_60s", 
    "Rolling_I_60s", "Pseudo_SOH"
]

X = df[FEATURES]
y = df["SOC"]

# ==========================================================
# CHRONOLOGICAL TRAIN/TEST SPLIT
# ==========================================================
print("\n[1B] Executing Chronological Data Split...")
split_idx = int(len(df) * 0.8) # 80/20 time-series split

X_train = X.iloc[:split_idx]
y_train = y.iloc[:split_idx]
X_test = X.iloc[split_idx:]
y_test = y.iloc[split_idx:]

print(f"    Train size: {len(X_train)} (Healthy battery) | Test size: {len(X_test)} (Degraded battery)")

# ==========================================================
# MODEL TRAINING & EXPORTING
# ==========================================================
print("\n[2] Training and Exporting Models for Deployment...")
best_rf = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
best_rf.fit(X_train, y_train)

best_xgb = XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.05, random_state=42, n_jobs=-1)
best_xgb.fit(X_train, y_train)

# EXPORT MODELS FOR STREAMLIT DASHBOARD
joblib.dump(best_rf, os.path.join(RESULTS_DIR, 'rf_baseline_model.joblib'))
joblib.dump(best_xgb, os.path.join(RESULTS_DIR, 'xgb_soh_model.joblib'))
print("    Models successfully exported to .joblib files.")

# ==========================================================
# CORRELATION HEATMAP
# ==========================================================
print("\n[3] Generating Correlation Heatmap...")
plt.figure(figsize=(10, 8))
corr = df[FEATURES + ["SOC"]].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
plt.title("Feature Correlation Heatmap")
plt.savefig(os.path.join(RESULTS_DIR, "fig1_correlation_heatmap.png"), bbox_inches='tight')
plt.close()

# ==========================================================
# MODEL COMPARISON & METRICS
# ==========================================================
print("\n[4] Evaluating Models...")
models = {"Random Forest": best_rf, "XGBoost": best_xgb}
results = []
predictions = {}

for name, model in models.items():
    y_pred = model.predict(X_test)
    predictions[name] = y_pred
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    results.append({"Model": name, "MAE": mae, "RMSE": rmse, "R2": r2})

results_df = pd.DataFrame(results)
results_df.to_csv(os.path.join(RESULTS_DIR, "table1_model_evaluation.csv"), index=False)
print(results_df.to_string(index=False))

# ==========================================================
# WILCOXON SIGNIFICANCE TEST
# ==========================================================
print("\n[5] Performing Statistical Tests...")
rf_errors = np.abs(y_test - predictions["Random Forest"])
xgb_errors = np.abs(y_test - predictions["XGBoost"])

stat, p_value = stats.wilcoxon(rf_errors, xgb_errors)
with open(os.path.join(RESULTS_DIR, "table2_wilcoxon_test.txt"), "w") as f:
    f.write(f"Wilcoxon Signed-Rank Test (RF vs XGBoost Absolute Errors)\n")
    f.write(f"Statistic: {stat}\n")
    f.write(f"P-value: {p_value:.5e}\n")
    if p_value < 0.05:
         f.write("Result: The difference in model performance is statistically significant (p < 0.05).\n")
print(f"    Wilcoxon p-value: {p_value:.5e}")

# ==========================================================
# CROSS VALIDATION
# ==========================================================
print("\n[6] Cross-Validation (10-Fold)...")
cv_results = []
for name, model in models.items():
    scores = cross_val_score(model, X_train, y_train, cv=10, scoring="r2", n_jobs=-1)
    cv_results.append({
        "Model": name, "Mean_CV_R2": scores.mean(), "Std_CV_R2": scores.std()
    })
cv_df = pd.DataFrame(cv_results)
cv_df.to_csv(os.path.join(RESULTS_DIR, "table3_cross_validation.csv"), index=False)

# ==========================================================
# NOISE ROBUSTNESS
# ==========================================================
print("\n[7] Testing Noise Robustness...")
def add_noise(data, noise_level):
    noisy_data = data.copy()
    for col in noisy_data.columns:
        std = noisy_data[col].std()
        noisy_data[col] += np.random.normal(0, noise_level * std, len(noisy_data))
    return noisy_data

noise_results = []
for noise in [0.0, 0.05, 0.10, 0.15, 0.20]:
    X_test_noisy = add_noise(X_test, noise)
    noise_results.append({
        "Noise_Pct": noise * 100,
        "RF_R2": r2_score(y_test, best_rf.predict(X_test_noisy)),
        "XGB_R2": r2_score(y_test, best_xgb.predict(X_test_noisy))
    })

noise_df = pd.DataFrame(noise_results)
noise_df.to_csv(os.path.join(RESULTS_DIR, "table4_noise_robustness.csv"), index=False)

# ==========================================================
# ADVANCED VISUALIZATIONS
# ==========================================================
print("\n[8] Generating Publication Figures...")
primary_model = best_xgb
primary_preds = predictions["XGBoost"]
residuals = y_test - primary_preds

# 2. Learning Curves
train_sizes, train_scores, test_scores = learning_curve(
    primary_model, X_train, y_train, cv=5, scoring='r2', 
    n_jobs=-1, train_sizes=np.linspace(0.1, 1.0, 5)
)
plt.figure(figsize=(8, 6))
plt.plot(train_sizes, np.mean(train_scores, axis=1), 'o-', color="r", label="Training score")
plt.plot(train_sizes, np.mean(test_scores, axis=1), 'o-', color="g", label="Cross-validation score")
plt.fill_between(train_sizes, np.mean(train_scores, axis=1) - np.std(train_scores, axis=1),
                 np.mean(train_scores, axis=1) + np.std(train_scores, axis=1), alpha=0.1, color="r")
plt.fill_between(train_sizes, np.mean(test_scores, axis=1) - np.std(test_scores, axis=1),
                 np.mean(test_scores, axis=1) + np.std(test_scores, axis=1), alpha=0.1, color="g")
plt.xlabel("Training Examples")
plt.ylabel("R² Score")
plt.title("Learning Curves (XGBoost)")
plt.legend(loc="best")
plt.savefig(os.path.join(RESULTS_DIR, "fig2_learning_curves.png"), bbox_inches='tight')
plt.close()

# 3. Error Scatter (Actual vs Predicted)
plt.figure(figsize=(7, 7))
plt.scatter(y_test, primary_preds, alpha=0.4, color='#4C72B0', edgecolor='w', s=40)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel("Actual SOC (%)")
plt.ylabel("Predicted SOC (%)")
plt.title("Actual vs. Predicted SOC (XGBoost)")
plt.savefig(os.path.join(RESULTS_DIR, "fig3_error_scatter.png"), bbox_inches='tight')
plt.close()

# 4. Residual Analysis
plt.figure(figsize=(8, 5))
sns.histplot(residuals, bins=50, kde=True, color='#C44E52')
plt.axvline(0, color='black', linestyle='--', lw=1.5)
plt.xlabel("Residual Error (Actual - Predicted)")
plt.title("Residual Distribution (XGBoost)")
plt.savefig(os.path.join(RESULTS_DIR, "fig4_residual_analysis.png"), bbox_inches='tight')
plt.close()

# 5. Q-Q Plot
plt.figure(figsize=(7, 7))
stats.probplot(residuals, dist="norm", plot=plt)
plt.title("Q-Q Plot of Residuals (XGBoost)")
plt.savefig(os.path.join(RESULTS_DIR, "fig5_qq_plot.png"), bbox_inches='tight')
plt.close()

# 6. Bland-Altman Plot
mean_vals = (y_test + primary_preds) / 2
md = np.mean(residuals)
sd = np.std(residuals, axis=0)

plt.figure(figsize=(8, 6))
plt.scatter(mean_vals, residuals, alpha=0.4, color='purple', s=30)
plt.axhline(md, color='red', linestyle='-', lw=2, label=f'Mean Diff: {md:.2f}')
plt.axhline(md + 1.96*sd, color='blue', linestyle='--', lw=2, label=f'+1.96 SD: {md + 1.96*sd:.2f}')
plt.axhline(md - 1.96*sd, color='blue', linestyle='--', lw=2, label=f'-1.96 SD: {md - 1.96*sd:.2f}')
plt.xlabel("Mean of Actual and Predicted SOC (%)")
plt.ylabel("Difference (Actual - Predicted)")
plt.title("Bland-Altman Plot (XGBoost)")
plt.legend()
plt.savefig(os.path.join(RESULTS_DIR, "fig6_bland_altman.png"), bbox_inches='tight')
plt.close()

# 7. Noise Robustness Curve
plt.figure(figsize=(8, 6))
plt.plot(noise_df["Noise_Pct"], noise_df["RF_R2"], marker='o', lw=2, label='Random Forest')
plt.plot(noise_df["Noise_Pct"], noise_df["XGB_R2"], marker='s', lw=2, label='XGBoost')
plt.xlabel("Injected Noise Level (%)")
plt.ylabel("R² Score")
plt.ylim(0, 1.05)
plt.title("Model Robustness to Sensor Noise")
plt.legend()
plt.savefig(os.path.join(RESULTS_DIR, "fig7_noise_robustness.png"), bbox_inches='tight')
plt.close()

# 8. SHAP Summary Plot
plt.figure(figsize=(8, 6))
explainer = shap.TreeExplainer(primary_model)
shap_values = explainer.shap_values(X_test)
shap.summary_plot(shap_values, X_test, show=False)
plt.savefig(os.path.join(RESULTS_DIR, "fig8_shap_summary.png"), bbox_inches='tight')
plt.close()

# 9. Forensic Time-Series Analysis (The Anomaly Plot)
print("\n[9] Generating Forensic Time-Series Plot...")

# Reconstruct a DataFrame for the test period to keep data aligned
forensic_df = X_test.copy()
forensic_df['Actual_SOC'] = y_test
forensic_df['Predicted_SOC'] = primary_preds
forensic_df['Error'] = np.abs(forensic_df['Actual_SOC'] - forensic_df['Predicted_SOC'])

# Create a sequential index to represent time steps in the test cycle
forensic_df = forensic_df.reset_index(drop=True)
forensic_df['Time_Step'] = forensic_df.index

# Create a 3-panel plot sharing the X-axis (Time)
fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
fig.subplots_adjust(hspace=0.15)

# --- Panel 1: SOC Tracking & Error Highlighting ---
axes[0].plot(forensic_df['Time_Step'], forensic_df['Actual_SOC'], label='Actual SOC', color='#4C72B0', lw=2.5)
axes[0].plot(forensic_df['Time_Step'], forensic_df['Predicted_SOC'], label='Predicted SOC (XGB)', color='#C44E52', lw=2, linestyle='--')
axes[0].set_ylabel('State of Charge (%)', fontweight='bold')
axes[0].set_title('Test Set Time-Series: Forensic Analysis of Prediction Anomaly', fontsize=14, fontweight='bold')
axes[0].legend(loc='upper right')

# Highlight the exact moments where the model breaks down (Error > 4%)
high_error_mask = forensic_df['Error'] > 4.0
if high_error_mask.any():
    axes[0].fill_between(forensic_df['Time_Step'], 0, 100, where=high_error_mask, 
                         color='orange', alpha=0.3, label='Error > 4%')

# --- Panel 2: Raw Voltage ---
axes[1].plot(forensic_df['Time_Step'], forensic_df['Voltage'], color='green', lw=1.5)
axes[1].set_ylabel('Voltage (V)', fontweight='bold')
if high_error_mask.any():
    axes[1].fill_between(forensic_df['Time_Step'], forensic_df['Voltage'].min(), forensic_df['Voltage'].max(), 
                         where=high_error_mask, color='orange', alpha=0.3)

# --- Panel 3: Raw Current ---
axes[2].plot(forensic_df['Time_Step'], forensic_df['Current'], color='purple', lw=1.5)
axes[2].set_ylabel('Current (A)', fontweight='bold')
axes[2].set_xlabel('Time (Sequential Discharge Steps in Test Set)', fontsize=12, fontweight='bold')
if high_error_mask.any():
    axes[2].fill_between(forensic_df['Time_Step'], forensic_df['Current'].min(), forensic_df['Current'].max(), 
                         where=high_error_mask, color='orange', alpha=0.3)

plt.savefig(os.path.join(RESULTS_DIR, "fig9_forensic_timeseries.png"), bbox_inches='tight')
plt.close()
print("    Saved: fig9_forensic_timeseries.png")

# ==========================================================
# ADVANCED BASELINE: PyTorch LSTM SEQUENCE MODEL
# ==========================================================
print("\n[10] Preparing Data for Deep Learning (LSTM)...")
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler

# Neural Networks require strictly scaled features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- 1. Sequence Generator ---
def create_sequences(data, target, seq_length):
    xs, ys = [], []
    for i in range(len(data) - seq_length):
        x = data[i:(i + seq_length)]
        y = target.iloc[i + seq_length]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

SEQUENCE_LENGTH = 60 # Model looks at the past 60 seconds of data

X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train, SEQUENCE_LENGTH)
X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test, SEQUENCE_LENGTH)

# Convert to PyTorch Tensors
X_train_t = torch.tensor(X_train_seq, dtype=torch.float32)
y_train_t = torch.tensor(y_train_seq, dtype=torch.float32).view(-1, 1)
X_test_t = torch.tensor(X_test_seq, dtype=torch.float32)
y_test_t = torch.tensor(y_test_seq, dtype=torch.float32).view(-1, 1)

# Create DataLoaders for batching
train_data = TensorDataset(X_train_t, y_train_t)
train_loader = DataLoader(train_data, batch_size=256, shuffle=False)

# --- 2. LSTM Architecture ---
class BatteryLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super(BatteryLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1) 

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :]) 
        return out

input_dim = X_train_t.shape[2]
lstm_model = BatteryLSTM(input_size=input_dim, hidden_size=64, num_layers=1)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(lstm_model.parameters(), lr=0.005)

# --- 3. Training Loop ---
print(f"    Training LSTM (Seq Length: {SEQUENCE_LENGTH}, Hidden Units: 64)...")
EPOCHS = 20

lstm_model.train()
for epoch in range(EPOCHS):
    epoch_loss = 0
    for batch_x, batch_y in train_loader:
        optimizer.zero_grad()
        outputs = lstm_model(batch_x)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    
    if (epoch+1) % 5 == 0:
        print(f"      Epoch {epoch+1}/{EPOCHS} | Loss: {epoch_loss/len(train_loader):.4f}")

# --- 4. Evaluation ---
print("\n[11] Evaluating LSTM vs XGBoost...")
lstm_model.eval()
with torch.no_grad():
    lstm_preds = lstm_model(X_test_t).numpy()

y_test_aligned = y_test.iloc[SEQUENCE_LENGTH:].values

lstm_mae = mean_absolute_error(y_test_aligned, lstm_preds)
lstm_rmse = np.sqrt(mean_squared_error(y_test_aligned, lstm_preds))
lstm_r2 = r2_score(y_test_aligned, lstm_preds)

print(f"    LSTM MAE:  {lstm_mae:.3f} %")
print(f"    LSTM RMSE: {lstm_rmse:.3f} %")
print(f"    LSTM R²:   {lstm_r2:.4f}")

results.append({"Model": "PyTorch LSTM", "MAE": lstm_mae, "RMSE": lstm_rmse, "R2": lstm_r2})
results_df = pd.DataFrame(results)
print("\nFinal Comparative Table:")
print(results_df.to_string(index=False))
print("\nPipeline complete! All figures and tables have been saved to the 'Results/' directory.")