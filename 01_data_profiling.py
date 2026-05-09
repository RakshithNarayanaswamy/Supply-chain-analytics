# ============================================
# SUPPLY CHAIN ANALYSIS
# Phase 1 — Data Profiling & Cleaning
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from utils.helpers import load_data, save_plot, save_report

# ============================================
# STEP 1 — LOAD DATA
# ============================================

df = load_data()

print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print(f"Total Rows    : {df.shape[0]:,}")
print(f"Total Columns : {df.shape[1]}")

# ============================================
# STEP 2 — DATA TYPES
# ============================================

print("\n" + "=" * 60)
print("DATA TYPES PER COLUMN")
print("=" * 60)
print(df.dtypes)

# ============================================
# STEP 3 — NULL DETECTION
# ============================================

print("\n" + "=" * 60)
print("NULL VALUE REPORT")
print("=" * 60)
null_report = pd.DataFrame({
    'Column'     : df.columns,
    'Null Count' : df.isnull().sum().values,
    'Null %'     : (df.isnull().sum().values / len(df) * 100).round(2)
})
null_report = null_report[null_report['Null Count'] > 0]
if len(null_report) == 0:
    print("No null values found!")
else:
    print(null_report.to_string(index=False))
    save_report(null_report, 'null_report.csv')

# ============================================
# STEP 4 — DUPLICATE DETECTION
# ============================================

print("\n" + "=" * 60)
print("DUPLICATE REPORT")
print("=" * 60)
total_dupes = df.duplicated().sum()
print(f"Total Duplicate Rows : {total_dupes:,}")
if total_dupes > 0:
    print("Sample duplicates:")
    print(df[df.duplicated()].head())

# ============================================
# STEP 5 — STATISTICAL SUMMARY
# ============================================

print("\n" + "=" * 60)
print("STATISTICAL SUMMARY")
print("=" * 60)
stats = df.describe().round(2).T
print(stats)
save_report(stats.reset_index(), 'statistical_summary.csv')

# ============================================
# STEP 6 — UNIQUE VALUES PER COLUMN
# ============================================

print("\n" + "=" * 60)
print("UNIQUE VALUE COUNT PER COLUMN")
print("=" * 60)
for col in df.columns:
    print(f"{col:<45} {df[col].nunique():>6} unique values")

# ============================================
# STEP 7 — CATEGORICAL COLUMNS
# ============================================

print("\n" + "=" * 60)
print("CATEGORICAL COLUMNS — TOP VALUES")
print("=" * 60)
cat_cols = [
    'Delivery Status', 'Shipping Mode', 'Market',
    'Order Region', 'Customer Segment', 'Order Status', 'Type'
]
for col in cat_cols:
    if col in df.columns:
        print(f"\n--- {col} ---")
        print(df[col].value_counts())

# ============================================
# STEP 8 — OUTLIER DETECTION
# ============================================

print("\n" + "=" * 60)
print("OUTLIER DETECTION — IQR METHOD")
print("=" * 60)
num_cols = [
    'Days for shipping (real)',
    'Days for shipment (scheduled)',
    'Benefit per order',
    'Sales per customer',
    'Order Item Discount',
    'Order Item Profit Ratio',
    'Sales',
    'Order Profit Per Order'
]

outlier_report = []
for col in num_cols:
    if col in df.columns:
        Q1  = df[col].quantile(0.25)
        Q3  = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower   = Q1 - 1.5 * IQR
        upper   = Q3 + 1.5 * IQR
        outliers = df[(df[col] < lower) | (df[col] > upper)]
        outlier_report.append({
            'Column'        : col,
            'Outlier Count' : len(outliers),
            'Outlier %'     : round(len(outliers) / len(df) * 100, 2),
            'Lower Bound'   : round(lower, 2),
            'Upper Bound'   : round(upper, 2)
        })

outlier_df = pd.DataFrame(outlier_report)
print(outlier_df.to_string(index=False))
save_report(outlier_df, 'outlier_report.csv')

# ============================================
# STEP 9 — DISTRIBUTION PLOTS
# ============================================

print("\nGenerating distribution plots...")
fig, axes = plt.subplots(2, 4, figsize=(18, 10))
fig.suptitle('Supply Chain — Numeric Column Distributions', fontsize=16)

for idx, col in enumerate(num_cols):
    if col in df.columns:
        ax = axes[idx // 4][idx % 4]
        df[col].dropna().hist(bins=30, ax=ax,
                              color='steelblue', edgecolor='white')
        ax.set_title(col, fontsize=9)

plt.tight_layout()
save_plot(plt, '01_distributions.png')
plt.show()

# ============================================
# STEP 10 — CORRELATION HEATMAP
# ============================================

print("\nGenerating correlation heatmap...")
fig, ax = plt.subplots(figsize=(12, 8))
corr = df[num_cols].corr()
sns.heatmap(corr, annot=True, fmt='.2f',
            cmap='coolwarm', ax=ax,
            linewidths=0.5)
ax.set_title('Correlation Matrix — Key Numeric Columns', fontsize=14)
plt.tight_layout()
save_plot(plt, '01_correlation_heatmap.png')
plt.show()

print("\n" + "=" * 60)
print("PHASE 1 COMPLETE")
print("Reports saved in outputs/reports/")
print("Plots saved in outputs/plots/")
print("=" * 60)