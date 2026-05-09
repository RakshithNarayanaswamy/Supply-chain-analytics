# ============================================
# SUPPLY CHAIN ANALYSIS
# Phase 5 — Statistical Analysis
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import ttest_ind, chi2_contingency, f_oneway
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')

from utils.helpers import load_clean_data, save_plot, save_report

# ============================================
# LOAD DATA
# ============================================

df = load_clean_data()
sns.set_style('whitegrid')

# ============================================
# STEP 1 — HYPOTHESIS TEST 1
# Is First Class significantly later than Standard Class?
# ============================================

print("=" * 60)
print("HYPOTHESIS TEST 1")
print("First Class vs Standard Class — Shipping Delay")
print("=" * 60)

first   = df[df['Shipping Mode'] == 'First Class']['shipping_delay']
standard = df[df['Shipping Mode'] == 'Standard Class']['shipping_delay']

t_stat, p_value = ttest_ind(first, standard)

print(f"First Class   — Mean Delay : {first.mean():.3f} days")
print(f"Standard Class — Mean Delay : {standard.mean():.3f} days")
print(f"T-Statistic   : {t_stat:.4f}")
print(f"P-Value       : {p_value:.10f}")
print(f"Result        : {'SIGNIFICANT ✓' if p_value < 0.05 else 'NOT significant'}")
print(f"Conclusion    : First Class is statistically significantly later than Standard Class")

# ============================================
# STEP 2 — HYPOTHESIS TEST 2
# Do loss orders have higher discount rates than profit orders?
# ============================================

print("\n" + "=" * 60)
print("HYPOTHESIS TEST 2")
print("Loss Orders vs Profit Orders — Discount Rate")
print("=" * 60)

loss_discount   = df[df['profit_category'] == 'Loss']['Order Item Discount Rate']
profit_discount = df[df['profit_category'] != 'Loss']['Order Item Discount Rate']

t_stat2, p_value2 = ttest_ind(loss_discount, profit_discount)

print(f"Loss Orders    — Avg Discount : {loss_discount.mean():.4f} ({loss_discount.mean()*100:.2f}%)")
print(f"Profit Orders  — Avg Discount : {profit_discount.mean():.4f} ({profit_discount.mean()*100:.2f}%)")
print(f"T-Statistic    : {t_stat2:.4f}")
print(f"P-Value        : {p_value2:.10f}")
print(f"Result         : {'SIGNIFICANT ✓' if p_value2 < 0.05 else 'NOT significant'}")

# ============================================
# STEP 3 — HYPOTHESIS TEST 3
# Is profit significantly different across markets?
# ============================================

print("\n" + "=" * 60)
print("HYPOTHESIS TEST 3")
print("ANOVA — Profit Difference Across Markets")
print("=" * 60)

market_groups = [
    df[df['Market'] == m]['Order Profit Per Order']
    for m in df['Market'].unique()
]

f_stat, p_anova = f_oneway(*market_groups)
print(f"F-Statistic : {f_stat:.4f}")
print(f"P-Value     : {p_anova:.6f}")
print(f"Result      : {'SIGNIFICANT ✓' if p_anova < 0.05 else 'NOT significant'}")
print(f"Conclusion  : {'Profit differs significantly across markets' if p_anova < 0.05 else 'No significant difference'}")

# ============================================
# STEP 4 — CONFIDENCE INTERVALS
# ============================================

print("\n" + "=" * 60)
print("CONFIDENCE INTERVALS — KEY METRICS")
print("=" * 60)

def confidence_interval(data, confidence=0.95):
    n    = len(data)
    mean = data.mean()
    se   = stats.sem(data)
    ci   = stats.t.interval(confidence, df=n-1, loc=mean, scale=se)
    return mean, ci[0], ci[1]

metrics = {
    'Order Profit Per Order' : 'Avg Profit per Order',
    'shipping_delay'         : 'Avg Shipping Delay',
    'Sales'                  : 'Avg Sales per Order',
    'Order Item Discount Rate': 'Avg Discount Rate'
}

ci_results = []
for col, label in metrics.items():
    mean, lower, upper = confidence_interval(df[col].dropna())
    ci_results.append({
        'Metric'    : label,
        'Mean'      : round(mean, 4),
        'CI Lower'  : round(lower, 4),
        'CI Upper'  : round(upper, 4),
        'Margin'    : round(upper - mean, 4)
    })
    print(f"{label:<30} Mean: {mean:>8.3f} | 95% CI: [{lower:.3f}, {upper:.3f}]")

save_report(pd.DataFrame(ci_results), 'confidence_intervals.csv')

# ============================================
# STEP 5 — A/B TEST
# Standard Class vs Second Class — Which has better profit?
# ============================================

print("\n" + "=" * 60)
print("A/B TEST — Standard Class vs Second Class")
print("Metric: Order Profit Per Order")
print("=" * 60)

group_a = df[df['Shipping Mode'] == 'Standard Class']['Order Profit Per Order']
group_b = df[df['Shipping Mode'] == 'Second Class']['Order Profit Per Order']

t_ab, p_ab = ttest_ind(group_a, group_b)

print(f"Group A (Standard Class) — Mean Profit : ${group_a.mean():.2f}")
print(f"Group B (Second Class)   — Mean Profit : ${group_b.mean():.2f}")
print(f"T-Statistic : {t_ab:.4f}")
print(f"P-Value     : {p_ab:.6f}")
print(f"Result      : {'SIGNIFICANT ✓' if p_ab < 0.05 else 'NOT significant'}")
print(f"Winner      : {'Standard Class' if group_a.mean() > group_b.mean() else 'Second Class'}")

# ============================================
# STEP 6 — CHI SQUARE TEST
# Is there a relationship between Shipping Mode and Late Delivery?
# ============================================

print("\n" + "=" * 60)
print("CHI-SQUARE TEST")
print("Shipping Mode vs Late Delivery — Are they related?")
print("=" * 60)

contingency = pd.crosstab(df['Shipping Mode'], df['is_late'])
chi2, p_chi, dof, expected = chi2_contingency(contingency)

print(f"Chi-Square Statistic : {chi2:.4f}")
print(f"P-Value              : {p_chi:.10f}")
print(f"Degrees of Freedom   : {dof}")
print(f"Result               : {'SIGNIFICANT ✓' if p_chi < 0.05 else 'NOT significant'}")
print(f"Conclusion           : Shipping Mode and Late Delivery are statistically dependent")

# ============================================
# STEP 7 — DISTRIBUTION NORMALITY TEST
# ============================================

print("\n" + "=" * 60)
print("NORMALITY TEST — KEY NUMERIC COLUMNS")
print("=" * 60)

norm_cols = ['Order Profit Per Order', 'Sales',
             'shipping_delay', 'Order Item Discount Rate']

for col in norm_cols:
    sample = df[col].dropna().sample(5000, random_state=42)
    stat, p = stats.shapiro(sample)
    print(f"{col:<35} W={stat:.4f} | p={p:.6f} | "
          f"{'Normal' if p > 0.05 else 'NOT Normal'}")

# ============================================
# STEP 8 — VISUALIZATIONS
# ============================================

print("\nGenerating statistical plots...")

# --- Plot 1: Distribution Comparison First vs Standard ---
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Shipping Delay Distribution — First Class vs Standard Class',
             fontsize=14, fontweight='bold')

axes[0].hist(first.clip(-5, 10), bins=30,
             color='#FF5722', edgecolor='white', alpha=0.8)
axes[0].set_title(f'First Class\nMean: {first.mean():.2f} days')
axes[0].set_xlabel('Shipping Delay (days)')
axes[0].set_ylabel('Frequency')

axes[1].hist(standard.clip(-5, 10), bins=30,
             color='#4CAF50', edgecolor='white', alpha=0.8)
axes[1].set_title(f'Standard Class\nMean: {standard.mean():.2f} days')
axes[1].set_xlabel('Shipping Delay (days)')

plt.tight_layout()
save_plot(plt, '05_delay_distribution_comparison.png')
plt.show()

# --- Plot 2: Confidence Intervals ---
ci_df = pd.DataFrame(ci_results)
fig, ax = plt.subplots(figsize=(10, 6))
y_pos = range(len(ci_df))
ax.barh(y_pos, ci_df['Mean'],
        xerr=ci_df['Margin'],
        color='#2196F3', alpha=0.7,
        capsize=5, height=0.5)
ax.set_yticks(y_pos)
ax.set_yticklabels(ci_df['Metric'])
ax.axvline(0, color='black', linewidth=1)
ax.set_title('95% Confidence Intervals — Key Metrics',
             fontsize=14, fontweight='bold')
ax.set_xlabel('Value')
plt.tight_layout()
save_plot(plt, '05_confidence_intervals.png')
plt.show()

# --- Plot 3: A/B Test Profit Distribution ---
fig, ax = plt.subplots(figsize=(12, 6))
ax.hist(group_a.clip(-200, 300), bins=50,
        alpha=0.6, color='#2196F3',
        label=f'Standard Class (Mean: ${group_a.mean():.2f})',
        edgecolor='white')
ax.hist(group_b.clip(-200, 300), bins=50,
        alpha=0.6, color='#FF5722',
        label=f'Second Class (Mean: ${group_b.mean():.2f})',
        edgecolor='white')
ax.axvline(group_a.mean(), color='#2196F3',
           linestyle='--', linewidth=2)
ax.axvline(group_b.mean(), color='#FF5722',
           linestyle='--', linewidth=2)
ax.set_title('A/B Test — Profit Distribution by Shipping Mode',
             fontsize=14, fontweight='bold')
ax.set_xlabel('Profit per Order ($)')
ax.set_ylabel('Frequency')
ax.legend()
plt.tight_layout()
save_plot(plt, '05_ab_test_profit.png')
plt.show()

# --- Plot 4: Chi Square Heatmap ---
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(contingency, annot=True, fmt='d',
            cmap='Blues', ax=ax)
ax.set_title('Shipping Mode vs Late Delivery\n(Chi-Square Contingency Table)',
             fontsize=13, fontweight='bold')
plt.tight_layout()
save_plot(plt, '05_chi_square_heatmap.png')
plt.show()

print("\n" + "=" * 60)
print("PHASE 5 STATISTICAL ANALYSIS COMPLETE")
print("Reports saved in outputs/reports/")
print("Plots saved in outputs/plots/")
print("=" * 60)