# ============================================
# SUPPLY CHAIN ANALYSIS
# Phase 8 — Predictive Analysis
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (mean_absolute_error,
                             mean_squared_error, r2_score)
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.seasonal import seasonal_decompose
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import warnings
warnings.filterwarnings('ignore')

from utils.helpers import load_clean_data, save_plot, save_report

# ============================================
# LOAD DATA
# ============================================

df = load_clean_data()

# Recreate SLA_Breach column
sla_targets = {
    'Standard Class' : 4,
    'Second Class'   : 3,
    'First Class'    : 2,
    'Same Day'       : 1
}
df['SLA_Target'] = df['Shipping Mode'].map(sla_targets)
df['SLA_Breach'] = (
    df['Days for shipping (real)'] > df['SLA_Target']
).astype(int)
sns.set_style('whitegrid')

# ============================================
# STEP 1 — MOVING AVERAGES
# ============================================

print("=" * 60)
print("MOVING AVERAGES — REVENUE TREND SMOOTHING")
print("=" * 60)

monthly = df.groupby(['order_year', 'order_month']).agg(
    Total_Revenue   = ('Sales', 'sum'),
    Total_Orders    = ('Order Id', 'count'),
    SLA_Breach_Rate = ('SLA_Breach', 'mean'),
    Late_Rate       = ('is_late', 'mean')
).reset_index()

monthly['Period'] = (
    monthly['order_year'].astype(str) + '-' +
    monthly['order_month'].astype(str).str.zfill(2))
monthly = monthly.sort_values(['order_year', 'order_month'])

monthly['MA_3']  = monthly['Total_Revenue'].rolling(3).mean()
monthly['MA_6']  = monthly['Total_Revenue'].rolling(6).mean()
monthly['MA_12'] = monthly['Total_Revenue'].rolling(12).mean()

print(monthly[['Period', 'Total_Revenue',
               'MA_3', 'MA_6', 'MA_12']].tail(15).to_string(
    index=False))
save_report(monthly, 'monthly_moving_averages.csv')

# ============================================
# STEP 2 — TIME SERIES DECOMPOSITION
# ============================================

print("\n" + "=" * 60)
print("TIME SERIES DECOMPOSITION — REVENUE")
print("=" * 60)

ts     = monthly.set_index('Period')['Total_Revenue']
decomp = seasonal_decompose(ts, model='additive', period=12)

trend_mean   = decomp.trend.dropna().mean()
seasonal_amp = decomp.seasonal.max() - decomp.seasonal.min()
residual_std = decomp.resid.dropna().std()

print(f"Trend Mean         : ${trend_mean:,.2f}")
print(f"Seasonal Amplitude : ${seasonal_amp:,.2f}")
print(f"Residual Std Dev   : ${residual_std:,.2f}")
print(f"\nPeak Seasonal Month  : {decomp.seasonal.idxmax()}")
print(f"Trough Seasonal Month: {decomp.seasonal.idxmin()}")

# ============================================
# STEP 3 — LINEAR REGRESSION
# ============================================

print("\n" + "=" * 60)
print("LINEAR REGRESSION — PREDICT PROFIT PER ORDER")
print("=" * 60)

features = [
    'Days for shipping (real)',
    'Days for shipment (scheduled)',
    'Order Item Discount Rate',
    'Order Item Quantity',
    'Sales',
    'shipping_delay',
    'is_late'
]

reg_df     = df[features + ['Order Profit Per Order']].dropna()
X          = reg_df[features]
y          = reg_df['Order Profit Per Order']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

scaler     = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

lr         = LinearRegression()
lr.fit(X_train_sc, y_train)
y_pred     = lr.predict(X_test_sc)

mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)

print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R²   : {r2:.4f}")

print("\nFeature Coefficients:")
coef_df = pd.DataFrame({
    'Feature'     : features,
    'Coefficient' : lr.coef_.round(4)
}).sort_values('Coefficient', key=abs, ascending=False)
print(coef_df.to_string(index=False))
save_report(coef_df, 'regression_coefficients.csv')

# ============================================
# STEP 4 — RANDOM FOREST + CNN COMPARISON
# ============================================

print("\n" + "=" * 60)
print("RANDOM FOREST — SLA BREACH PREDICTION")
print("=" * 60)

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

rf_features = [
    'Order Item Discount Rate',
    'Order Item Quantity',
    'Order Item Profit Ratio',
    'Order Item Product Price',
    'Sales',
    'Order Profit Per Order',
    'Late_delivery_risk',
    'order_month',
    'order_quarter'
]

rf_df = df[rf_features + ['SLA_Breach']].dropna()
X_rf  = rf_df[rf_features]
y_rf  = rf_df['SLA_Breach']

X_rf_train, X_rf_test, y_rf_train, y_rf_test = train_test_split(
    X_rf, y_rf, test_size=0.2, random_state=42, stratify=y_rf)

scaler_rf     = StandardScaler()
X_rf_train_sc = scaler_rf.fit_transform(X_rf_train)
X_rf_test_sc  = scaler_rf.transform(X_rf_test)

print("Training Random Forest...")
rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)
rf.fit(X_rf_train_sc, y_rf_train)
y_rf_pred = rf.predict(X_rf_test_sc)
y_rf_prob = rf.predict_proba(X_rf_test_sc)[:, 1]

rf_acc  = (y_rf_pred == y_rf_test).mean()
rf_report = classification_report(y_rf_test, y_rf_pred,
                                   target_names=['No Breach',
                                                 'SLA Breach'])
print(f"\nRandom Forest Results:")
print(f"  Accuracy : {rf_acc:.4f} ({rf_acc*100:.1f}%)")
print(f"\nClassification Report:")
print(rf_report)

# Feature importance
feat_imp = pd.DataFrame({
    'Feature'   : rf_features,
    'Importance': rf.feature_importances_.round(4)
}).sort_values('Importance', ascending=False)
print("Feature Importance:")
print(feat_imp.to_string(index=False))
save_report(feat_imp, 'rf_feature_importance.csv')

# Save predictions
rf_results = pd.DataFrame({
    'Actual'      : y_rf_test.values,
    'Predicted'   : y_rf_pred,
    'Probability' : y_rf_prob
})
save_report(rf_results, 'rf_predictions.csv')

# Store for plots
all_preds  = y_rf_prob
all_labels = y_rf_test.values
predicted  = y_rf_pred

# ============================================
# STEP 5 — VISUALIZATIONS
# ============================================

print("\nGenerating predictive plots...")

# --- Plot 1: Moving Averages ---
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(monthly['Period'], monthly['Total_Revenue'],
        alpha=0.4, color='gray', label='Actual', linewidth=1)
ax.plot(monthly['Period'], monthly['MA_3'],
        color='#2196F3', label='3-Month MA', linewidth=2)
ax.plot(monthly['Period'], monthly['MA_6'],
        color='#FF9800', label='6-Month MA', linewidth=2)
ax.plot(monthly['Period'], monthly['MA_12'],
        color='#FF5722', label='12-Month MA', linewidth=2.5)
ax.set_title('Revenue with Moving Averages',
             fontsize=14, fontweight='bold')
ax.set_xlabel('Month')
ax.set_ylabel('Revenue ($)')
ax.set_xticks(range(0, len(monthly), 3))
ax.set_xticklabels(monthly['Period'].iloc[::3],
                   rotation=45, ha='right', fontsize=8)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(
    lambda x, _: f'${x:,.0f}'))
ax.legend()
plt.tight_layout()
save_plot(plt, '08_moving_averages.png')
plt.show()

# --- Plot 2: Time Series Decomposition ---
fig, axes = plt.subplots(4, 1, figsize=(14, 12))
fig.suptitle('Revenue Time Series Decomposition',
             fontsize=14, fontweight='bold')
decomp.observed.plot(ax=axes[0], color='#2196F3')
axes[0].set_ylabel('Observed')
decomp.trend.plot(ax=axes[1], color='#FF9800')
axes[1].set_ylabel('Trend')
decomp.seasonal.plot(ax=axes[2], color='#4CAF50')
axes[2].set_ylabel('Seasonal')
decomp.resid.plot(ax=axes[3], color='#FF5722')
axes[3].set_ylabel('Residual')
for ax in axes:
    ax.set_xlabel('')
plt.tight_layout()
save_plot(plt, '08_time_series_decomposition.png')
plt.show()

# --- Plot 3: Regression Actual vs Predicted ---
sample_idx = np.random.choice(len(y_test), 500, replace=False)
fig, ax    = plt.subplots(figsize=(9, 7))
ax.scatter(y_test.iloc[sample_idx],
           y_pred[sample_idx],
           alpha=0.4, color='#2196F3', s=20)
lims = [min(y_test.min(), y_pred.min()),
        max(y_test.max(), y_pred.max())]
ax.plot(lims, lims, 'r--', linewidth=2, label='Perfect fit')
ax.set_title(
    f'Linear Regression — Actual vs Predicted\nR²={r2:.3f}',
    fontsize=14, fontweight='bold')
ax.set_xlabel('Actual Profit ($)')
ax.set_ylabel('Predicted Profit ($)')
ax.legend()
plt.tight_layout()
save_plot(plt, '08_regression_actual_vs_predicted.png')
plt.show()

# --- Plot 4: Feature Importance ---
fig, ax = plt.subplots(figsize=(10, 6))
feat_imp_sorted = feat_imp.sort_values('Importance')
ax.barh(feat_imp_sorted['Feature'],
        feat_imp_sorted['Importance'],
        color='#2196F3')
ax.set_title('Random Forest — Feature Importance\nfor SLA Breach Prediction',
             fontsize=14, fontweight='bold')
ax.set_xlabel('Importance Score')
plt.tight_layout()
save_plot(plt, '08_feature_importance.png')
plt.show()

# --- Plot 5: Prediction Probability Distribution ---
fig, ax = plt.subplots(figsize=(10, 6))
ax.hist(all_preds[all_labels == 0], bins=50,
        alpha=0.6, color='#4CAF50',
        label='No Breach', edgecolor='white')
ax.hist(all_preds[all_labels == 1], bins=50,
        alpha=0.6, color='#FF5722',
        label='SLA Breach', edgecolor='white')
ax.axvline(0.5, color='black', linestyle='--',
           label='Decision Threshold (0.5)')
ax.set_title('Random Forest — Prediction Probability Distribution',
             fontsize=14, fontweight='bold')
ax.set_xlabel('Predicted Probability of SLA Breach')
ax.set_ylabel('Frequency')
ax.legend()
plt.tight_layout()
save_plot(plt, '08_prediction_distribution.png')
plt.show()

print("\n" + "=" * 60)
print("PHASE 8 PREDICTIVE ANALYSIS COMPLETE")
print("Reports saved in outputs/reports/")
print("Plots saved in outputs/plots/")
print("=" * 60)