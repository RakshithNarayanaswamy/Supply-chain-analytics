# ============================================
# SUPPLY CHAIN ANALYSIS
# Phase 4 — Diagnostic Analysis
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

from utils.helpers import load_clean_data, save_plot, save_report

# ============================================
# LOAD DATA
# ============================================

df = load_clean_data()
sns.set_style('whitegrid')

# ============================================
# STEP 1 — ROOT CAUSE: WHY ARE ORDERS LATE?
# ============================================

print("=" * 60)
print("ROOT CAUSE ANALYSIS — LATE DELIVERIES")
print("=" * 60)

# Late rate by every key dimension
dimensions = {
    'Shipping Mode'    : 'Shipping Mode',
    'Market'           : 'Market',
    'Order Region'     : 'Order Region',
    'Customer Segment' : 'Customer Segment',
    'Type'             : 'Type',
    'order_dow'        : 'Day of Week',
    'order_quarter'    : 'Quarter'
}

for col, label in dimensions.items():
    print(f"\n--- Late Rate by {label} ---")
    summary = df.groupby(col).agg(
        Total_Orders = ('Order Id', 'count'),
        Late_Orders  = ('is_late', 'sum'),
        Late_Rate    = ('is_late', 'mean')
    ).round(3)
    summary['Late_Rate_%'] = (summary['Late_Rate'] * 100).round(1)
    summary = summary.sort_values('Late_Rate_%', ascending=False)
    print(summary[['Total_Orders', 'Late_Orders', 'Late_Rate_%']].to_string())

# ============================================
# STEP 2 — DRILL DOWN: LATE RATE BY REGION + SHIPPING MODE
# ============================================

print("\n" + "=" * 60)
print("DRILL DOWN — REGION x SHIPPING MODE")
print("=" * 60)

drill = df.groupby(['Order Region', 'Shipping Mode']).agg(
    Total_Orders = ('Order Id', 'count'),
    Late_Rate    = ('is_late', 'mean')
).round(3)
drill['Late_Rate_%'] = (drill['Late_Rate'] * 100).round(1)
drill = drill.sort_values('Late_Rate_%', ascending=False)
print(drill[['Total_Orders', 'Late_Rate_%']].head(20).to_string())
save_report(drill.reset_index(), 'drill_region_shipping.csv')

# ============================================
# STEP 3 — PROFIT LOSS ROOT CAUSE
# ============================================

print("\n" + "=" * 60)
print("ROOT CAUSE — LOSS ORDERS ANALYSIS")
print("=" * 60)

loss_df = df[df['profit_category'] == 'Loss']
profit_df = df[df['profit_category'] != 'Loss']

print(f"Total Loss Orders  : {len(loss_df):,} ({len(loss_df)/len(df)*100:.1f}%)")
print(f"Total Loss Amount  : ${loss_df['Order Profit Per Order'].sum():,.2f}")

print("\n--- Loss Orders by Market ---")
loss_market = loss_df.groupby('Market').agg(
    Loss_Orders  = ('Order Id', 'count'),
    Total_Loss   = ('Order Profit Per Order', 'sum')
).round(2)
loss_market['Loss_Per_Order'] = (
    loss_market['Total_Loss'] /
    loss_market['Loss_Orders']).round(2)
print(loss_market.sort_values('Total_Loss').to_string())

print("\n--- Loss Orders by Shipping Mode ---")
loss_ship = loss_df.groupby('Shipping Mode').agg(
    Loss_Orders  = ('Order Id', 'count'),
    Total_Loss   = ('Order Profit Per Order', 'sum'),
    Avg_Discount = ('Order Item Discount Rate', 'mean')
).round(2)
print(loss_ship.sort_values('Total_Loss').to_string())

print("\n--- Loss Orders by Product ---")
loss_prod = loss_df.groupby('Product Name').agg(
    Loss_Orders = ('Order Id', 'count'),
    Total_Loss  = ('Order Profit Per Order', 'sum')
).round(2)
print(loss_prod.sort_values('Total_Loss').head(10).to_string())
save_report(loss_prod.reset_index(), 'loss_by_product.csv')

# ============================================
# STEP 4 — CORRELATION ANALYSIS
# ============================================

print("\n" + "=" * 60)
print("CORRELATION ANALYSIS")
print("=" * 60)

corr_cols = [
    'Days for shipping (real)',
    'Days for shipment (scheduled)',
    'shipping_delay',
    'Order Item Discount Rate',
    'Order Item Profit Ratio',
    'Order Item Quantity',
    'Sales',
    'Order Profit Per Order',
    'is_late'
]

corr_matrix = df[corr_cols].corr().round(3)
print("\nCorrelation with is_late (Late Delivery):")
print(corr_matrix['is_late'].sort_values(ascending=False).to_string())
save_report(corr_matrix.reset_index(), 'correlation_matrix.csv')

# ============================================
# STEP 5 — PARETO ANALYSIS
# ============================================

print("\n" + "=" * 60)
print("PARETO ANALYSIS — WHICH REGIONS DRIVE 80% OF LATE ORDERS")
print("=" * 60)

region_late = df[df['is_late'] == 1].groupby('Order Region').agg(
    Late_Orders = ('Order Id', 'count')
).sort_values('Late_Orders', ascending=False)

region_late['Cumulative_%'] = (
    region_late['Late_Orders'].cumsum() /
    region_late['Late_Orders'].sum() * 100).round(2)

print(region_late.to_string())
save_report(region_late.reset_index(), 'pareto_late_regions.csv')

# Find 80% threshold
pareto_80 = region_late[region_late['Cumulative_%'] <= 80]
print(f"\n{len(pareto_80)} regions drive 80% of all late deliveries")

# ============================================
# STEP 6 — DISCOUNT vs PROFIT ANALYSIS
# ============================================

print("\n" + "=" * 60)
print("DISCOUNT IMPACT ON PROFIT")
print("=" * 60)

discount_bins = [0, 0.05, 0.10, 0.15, 0.20, 0.25, 1.0]
discount_labels = ['0-5%', '5-10%', '10-15%', '15-20%', '20-25%', '25%+']
df['discount_band'] = pd.cut(
    df['Order Item Discount Rate'],
    bins=discount_bins,
    labels=discount_labels
)

discount_analysis = df.groupby('discount_band', observed=True).agg(
    Total_Orders  = ('Order Id', 'count'),
    Avg_Profit    = ('Order Profit Per Order', 'mean'),
    Loss_Rate     = ('profit_category', lambda x: (x == 'Loss').mean())
).round(3)
discount_analysis['Loss_Rate_%'] = (
    discount_analysis['Loss_Rate'] * 100).round(1)
print(discount_analysis[['Total_Orders', 'Avg_Profit', 'Loss_Rate_%']].to_string())
save_report(discount_analysis.reset_index(), 'discount_analysis.csv')

# ============================================
# STEP 7 — ANOMALY DETECTION
# ============================================

print("\n" + "=" * 60)
print("ANOMALY DETECTION — ORDERS WITH UNUSUAL PROFIT LOSS")
print("=" * 60)

df['profit_zscore'] = stats.zscore(df['Order Profit Per Order'])
anomalies = df[df['profit_zscore'].abs() > 3]
print(f"Anomalous Orders (Z > 3): {len(anomalies):,}")
print(f"Total Loss from Anomalies: ${anomalies[anomalies['Order Profit Per Order'] < 0]['Order Profit Per Order'].sum():,.2f}")
print("\nTop 10 Worst Anomalies:")
print(anomalies.nsmallest(10, 'Order Profit Per Order')[
    ['Product Name', 'Market', 'Shipping Mode',
     'Order Profit Per Order', 'Order Item Discount Rate']
].to_string(index=False))
save_report(anomalies, 'anomalies.csv')

# ============================================
# STEP 8 — VISUALIZATIONS
# ============================================

print("\nGenerating diagnostic plots...")

# --- Plot 1: Late Rate by Shipping Mode ---
ship_late = df.groupby('Shipping Mode')['is_late'].mean() * 100
fig, ax = plt.subplots(figsize=(9, 6))
bars = ax.bar(ship_late.index, ship_late.values,
              color=['#4CAF50', '#FF9800', '#FF5722', '#F44336'])
ax.axhline(57.3, linestyle='--', color='gray', label='Avg Late Rate 57.3%')
ax.set_title('Late Delivery Rate by Shipping Mode',
             fontsize=14, fontweight='bold')
ax.set_ylabel('Late Rate (%)')
ax.legend()
for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 1,
            f'{bar.get_height():.1f}%',
            ha='center', fontsize=11)
plt.tight_layout()
save_plot(plt, '04_late_rate_shipping_mode.png')
plt.show()

# --- Plot 2: Correlation Heatmap ---
fig, ax = plt.subplots(figsize=(12, 9))
sns.heatmap(corr_matrix, annot=True, fmt='.2f',
            cmap='coolwarm', ax=ax, linewidths=0.5,
            annot_kws={'size': 9})
ax.set_title('Correlation Matrix — Key Variables',
             fontsize=14, fontweight='bold')
plt.tight_layout()
save_plot(plt, '04_correlation_heatmap.png')
plt.show()

# --- Plot 3: Pareto Chart ---
fig, ax1 = plt.subplots(figsize=(14, 7))
ax2 = ax1.twinx()
ax1.bar(region_late.index,
        region_late['Late_Orders'],
        color='#2196F3', alpha=0.8)
ax2.plot(range(len(region_late)),
         region_late['Cumulative_%'],
         color='red', marker='o', linewidth=2)
ax2.axhline(80, linestyle='--', color='gray', label='80% threshold')
ax1.set_title('Pareto — Regions Driving Late Deliveries',
              fontsize=14, fontweight='bold')
ax1.set_xlabel('Region')
ax1.set_ylabel('Late Orders')
ax2.set_ylabel('Cumulative %')
ax1.set_xticks(range(len(region_late)))
ax1.set_xticklabels(region_late.index, rotation=45, ha='right', fontsize=8)
ax2.legend()
plt.tight_layout()
save_plot(plt, '04_pareto_late_regions.png')
plt.show()

# --- Plot 4: Discount vs Profit ---
fig, ax = plt.subplots(figsize=(10, 6))
ax.bar(discount_analysis.index,
       discount_analysis['Avg_Profit'],
       color=['#4CAF50','#8BC34A','#FF9800','#FF5722','#F44336','#9C27B0'])
ax.axhline(0, color='black', linewidth=1)
ax.set_title('Average Profit per Order by Discount Band',
             fontsize=14, fontweight='bold')
ax.set_xlabel('Discount Band')
ax.set_ylabel('Avg Profit ($)')
for i, (val, loss) in enumerate(zip(
        discount_analysis['Avg_Profit'],
        discount_analysis['Loss_Rate_%'])):
    ax.text(i, val + 0.5,
            f'Loss: {loss}%',
            ha='center', fontsize=9)
plt.tight_layout()
save_plot(plt, '04_discount_vs_profit.png')
plt.show()

print("\n" + "=" * 60)
print("PHASE 4 DIAGNOSTIC COMPLETE")
print("Reports saved in outputs/reports/")
print("Plots saved in outputs/plots/")
print("=" * 60)