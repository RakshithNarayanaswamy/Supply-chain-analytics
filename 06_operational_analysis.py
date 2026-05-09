# ============================================
# SUPPLY CHAIN ANALYSIS
# Phase 7 — Operational Analysis
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from utils.helpers import load_clean_data, save_plot, save_report

# ============================================
# LOAD DATA
# ============================================

df = load_clean_data()
sns.set_style('whitegrid')

# ============================================
# STEP 1 — CYCLE TIME ANALYSIS
# ============================================

print("=" * 60)
print("CYCLE TIME ANALYSIS")
print("=" * 60)

# Overall cycle time stats
print("\n--- Overall Shipping Performance ---")
cycle_stats = df['Days for shipping (real)'].describe().round(2)
print(cycle_stats.to_string())

print("\n--- Scheduled vs Actual Shipping Days ---")
comparison = pd.DataFrame({
    'Metric'    : ['Mean', 'Median', 'Std Dev', 'Min', 'Max'],
    'Scheduled' : [
        df['Days for shipment (scheduled)'].mean().round(2),
        df['Days for shipment (scheduled)'].median(),
        df['Days for shipment (scheduled)'].std().round(2),
        df['Days for shipment (scheduled)'].min(),
        df['Days for shipment (scheduled)'].max()
    ],
    'Actual'    : [
        df['Days for shipping (real)'].mean().round(2),
        df['Days for shipping (real)'].median(),
        df['Days for shipping (real)'].std().round(2),
        df['Days for shipping (real)'].min(),
        df['Days for shipping (real)'].max()
    ]
})
comparison['Gap'] = (comparison['Actual'] -
                     comparison['Scheduled']).round(2)
print(comparison.to_string(index=False))

# Cycle time by shipping mode
print("\n--- Cycle Time by Shipping Mode ---")
cycle_mode = df.groupby('Shipping Mode').agg(
    Avg_Scheduled = ('Days for shipment (scheduled)', 'mean'),
    Avg_Actual    = ('Days for shipping (real)', 'mean'),
    Avg_Delay     = ('shipping_delay', 'mean'),
    Max_Delay     = ('shipping_delay', 'max'),
    Pct_OnTime    = ('is_late', lambda x: (1 - x.mean()) * 100)
).round(2)
print(cycle_mode.to_string())
save_report(cycle_mode.reset_index(), 'cycle_time_by_mode.csv')

# ============================================
# STEP 2 — SLA TRACKING
# ============================================

print("\n" + "=" * 60)
print("SLA BREACH ANALYSIS")
print("=" * 60)

# Define SLA targets per shipping mode
sla_targets = {
    'Standard Class' : 4,
    'Second Class'   : 3,
    'First Class'    : 2,
    'Same Day'       : 1
}

df['SLA_Target'] = df['Shipping Mode'].map(sla_targets)
df['SLA_Breach'] = (
    df['Days for shipping (real)'] > df['SLA_Target']).astype(int)

print("\n--- SLA Breach Rate by Shipping Mode ---")
sla_summary = df.groupby('Shipping Mode').agg(
    Total_Orders  = ('Order Id', 'count'),
    SLA_Breaches  = ('SLA_Breach', 'sum'),
    Breach_Rate   = ('SLA_Breach', 'mean'),
    Avg_Overshoot = ('shipping_delay', lambda x:
                     x[x > 0].mean() if len(x[x > 0]) > 0 else 0)
).round(3)
sla_summary['Breach_Rate_%'] = (
    sla_summary['Breach_Rate'] * 100).round(1)
sla_summary['Revenue_at_Risk'] = df.groupby(
    'Shipping Mode').apply(
    lambda x: x[x['SLA_Breach'] == 1]['Sales'].sum()).values
print(sla_summary[[
    'Total_Orders', 'SLA_Breaches',
    'Breach_Rate_%', 'Avg_Overshoot', 'Revenue_at_Risk'
]].to_string())
save_report(sla_summary.reset_index(), 'sla_breach_summary.csv')

print("\n--- SLA Breach Rate by Market ---")
sla_market = df.groupby('Market').agg(
    Total_Orders = ('Order Id', 'count'),
    SLA_Breaches = ('SLA_Breach', 'sum'),
    Breach_Rate  = ('SLA_Breach', 'mean')
).round(3)
sla_market['Breach_Rate_%'] = (
    sla_market['Breach_Rate'] * 100).round(1)
print(sla_market.sort_values(
    'Breach_Rate_%', ascending=False).to_string())

print("\n--- SLA Breach Rate by Day of Week ---")
sla_dow = df.groupby('order_dow').agg(
    Total_Orders = ('Order Id', 'count'),
    Breach_Rate  = ('SLA_Breach', 'mean')
).round(3)
sla_dow['Breach_Rate_%'] = (
    sla_dow['Breach_Rate'] * 100).round(1)
day_order = ['Monday', 'Tuesday', 'Wednesday',
             'Thursday', 'Friday', 'Saturday', 'Sunday']
sla_dow = sla_dow.reindex(day_order)
print(sla_dow.to_string())

# ============================================
# STEP 3 — BOTTLENECK IDENTIFICATION
# ============================================

print("\n" + "=" * 60)
print("BOTTLENECK IDENTIFICATION")
print("=" * 60)

# Where is the most time being lost?
print("\n--- Average Delay by Shipping Mode ---")
bottleneck = df[df['shipping_delay'] > 0].groupby(
    'Shipping Mode').agg(
    Delayed_Orders   = ('Order Id', 'count'),
    Avg_Delay        = ('shipping_delay', 'mean'),
    Total_Delay_Days = ('shipping_delay', 'sum'),
    Max_Delay        = ('shipping_delay', 'max')
).round(2)
bottleneck['Share_of_Total_Delays_%'] = (
    bottleneck['Total_Delay_Days'] /
    bottleneck['Total_Delay_Days'].sum() * 100).round(1)
print(bottleneck.sort_values(
    'Total_Delay_Days', ascending=False).to_string())
save_report(bottleneck.reset_index(), 'bottleneck_analysis.csv')

# Region bottlenecks
print("\n--- Top 10 Regions by Total Delay Days ---")
region_delay = df[df['shipping_delay'] > 0].groupby(
    'Order Region').agg(
    Delayed_Orders   = ('Order Id', 'count'),
    Avg_Delay        = ('shipping_delay', 'mean'),
    Total_Delay_Days = ('shipping_delay', 'sum')
).round(2)
region_delay['Share_%'] = (
    region_delay['Total_Delay_Days'] /
    region_delay['Total_Delay_Days'].sum() * 100).round(1)
print(region_delay.sort_values(
    'Total_Delay_Days', ascending=False).head(10).to_string())

# ============================================
# STEP 4 — PROCESS PERFORMANCE METRICS
# ============================================

print("\n" + "=" * 60)
print("PROCESS PERFORMANCE METRICS")
print("=" * 60)

# Throughput — orders per month
monthly_throughput = df.groupby(
    ['order_year', 'order_month']).agg(
    Orders_Processed = ('Order Id', 'count'),
    Revenue          = ('Sales', 'sum'),
    Avg_Cycle_Time   = ('Days for shipping (real)', 'mean'),
    SLA_Breach_Rate  = ('SLA_Breach', 'mean')
).round(3)
monthly_throughput['Period'] = (
    monthly_throughput.index.get_level_values('order_year').astype(str) +
    '-' +
    monthly_throughput.index.get_level_values(
        'order_month').astype(str).str.zfill(2))
monthly_throughput['SLA_Breach_%'] = (
    monthly_throughput['SLA_Breach_Rate'] * 100).round(1)

print("\nMonthly Throughput & SLA Performance:")
print(monthly_throughput[[
    'Period', 'Orders_Processed',
    'Avg_Cycle_Time', 'SLA_Breach_%'
]].to_string())
save_report(monthly_throughput.reset_index(),
            'monthly_throughput.csv')

# On-time delivery rate trend
print("\n--- On-Time Delivery Rate by Year ---")
yearly = df.groupby('order_year').agg(
    Total_Orders  = ('Order Id', 'count'),
    On_Time_Rate  = ('is_late', lambda x: (1 - x.mean()) * 100),
    Avg_Delay     = ('shipping_delay', 'mean'),
    SLA_Breach_Rate = ('SLA_Breach', 'mean')
).round(2)
yearly['SLA_Breach_%'] = (
    yearly['SLA_Breach_Rate'] * 100).round(1)
print(yearly[[
    'Total_Orders', 'On_Time_Rate',
    'Avg_Delay', 'SLA_Breach_%'
]].to_string())

# ============================================
# STEP 5 — ORDER STATUS ANALYSIS
# ============================================

print("\n" + "=" * 60)
print("ORDER STATUS ANALYSIS")
print("=" * 60)

status_summary = df.groupby('Order Status').agg(
    Total_Orders  = ('Order Id', 'count'),
    Total_Revenue = ('Sales', 'sum'),
    Avg_Profit    = ('Order Profit Per Order', 'mean'),
    Late_Rate     = ('is_late', 'mean')
).round(3)
status_summary['Order_%'] = (
    status_summary['Total_Orders'] /
    len(df) * 100).round(1)
status_summary['Late_Rate_%'] = (
    status_summary['Late_Rate'] * 100).round(1)
print(status_summary[[
    'Total_Orders', 'Order_%',
    'Total_Revenue', 'Avg_Profit', 'Late_Rate_%'
]].sort_values('Total_Orders', ascending=False).to_string())
save_report(status_summary.reset_index(), 'order_status_summary.csv')

# ============================================
# STEP 6 — VISUALIZATIONS
# ============================================

print("\nGenerating operational plots...")

# --- Plot 1: Scheduled vs Actual Cycle Time ---
fig, ax = plt.subplots(figsize=(10, 6))
modes  = cycle_mode.index
x      = np.arange(len(modes))
width  = 0.35
bars1  = ax.bar(x - width/2, cycle_mode['Avg_Scheduled'],
                width, label='Scheduled', color='#4CAF50', alpha=0.8)
bars2  = ax.bar(x + width/2, cycle_mode['Avg_Actual'],
                width, label='Actual', color='#FF5722', alpha=0.8)
ax.set_title('Scheduled vs Actual Shipping Days by Mode',
             fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(modes)
ax.set_ylabel('Days')
ax.legend()
for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.05,
            f'{bar.get_height():.1f}',
            ha='center', fontsize=9)
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.05,
            f'{bar.get_height():.1f}',
            ha='center', fontsize=9)
plt.tight_layout()
save_plot(plt, '07_scheduled_vs_actual.png')
plt.show()

# --- Plot 2: SLA Breach Rate by Mode ---
fig, ax = plt.subplots(figsize=(9, 6))
colors  = ['#4CAF50', '#FF9800', '#FF5722', '#F44336']
bars    = ax.bar(sla_summary.index,
                 sla_summary['Breach_Rate_%'],
                 color=colors)
ax.axhline(50, linestyle='--', color='gray',
           alpha=0.7, label='50% threshold')
ax.set_title('SLA Breach Rate by Shipping Mode',
             fontsize=14, fontweight='bold')
ax.set_ylabel('Breach Rate (%)')
ax.legend()
for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 1,
            f'{bar.get_height():.1f}%',
            ha='center', fontsize=11)
plt.tight_layout()
save_plot(plt, '07_sla_breach_by_mode.png')
plt.show()

# --- Plot 3: Monthly SLA Breach Trend ---
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(monthly_throughput['Period'],
        monthly_throughput['SLA_Breach_%'],
        marker='o', color='#FF5722', linewidth=2)
ax.axhline(monthly_throughput['SLA_Breach_%'].mean(),
           linestyle='--', color='gray',
           label=f"Avg: {monthly_throughput['SLA_Breach_%'].mean():.1f}%")
ax.set_title('Monthly SLA Breach Rate Trend',
             fontsize=14, fontweight='bold')
ax.set_xlabel('Month')
ax.set_ylabel('SLA Breach Rate (%)')
ax.set_xticks(range(len(monthly_throughput)))
ax.set_xticklabels(monthly_throughput['Period'],
                   rotation=45, ha='right', fontsize=8)
ax.legend()
plt.tight_layout()
save_plot(plt, '07_monthly_sla_trend.png')
plt.show()

# --- Plot 4: Bottleneck — Delay by Mode ---
fig, ax = plt.subplots(figsize=(10, 6))
bottleneck_sorted = bottleneck.sort_values(
    'Total_Delay_Days', ascending=True)
ax.barh(bottleneck_sorted.index,
        bottleneck_sorted['Total_Delay_Days'],
        color=['#4CAF50', '#FF9800', '#FF5722', '#F44336'])
ax.set_title('Total Delay Days by Shipping Mode — Bottleneck View',
             fontsize=14, fontweight='bold')
ax.set_xlabel('Total Delay Days')
for i, val in enumerate(bottleneck_sorted['Total_Delay_Days']):
    ax.text(val + 100, i,
            f"{bottleneck_sorted['Share_of_Total_Delays_%'].iloc[i]:.1f}%",
            va='center', fontsize=10)
plt.tight_layout()
save_plot(plt, '07_bottleneck_delay.png')
plt.show()

# --- Plot 5: Order Status Distribution ---
status_plot = status_summary.sort_values('Total_Orders',
                                          ascending=False)
fig, ax = plt.subplots(figsize=(12, 6))
colors_status = ['#4CAF50', '#2196F3', '#FF9800',
                 '#FF5722', '#9C27B0', '#F44336',
                 '#00BCD4', '#795548', '#607D8B']
ax.bar(status_plot.index,
       status_plot['Total_Orders'],
       color=colors_status)
ax.set_title('Order Status Distribution',
             fontsize=14, fontweight='bold')
ax.set_ylabel('Total Orders')
ax.set_xticklabels(status_plot.index, rotation=30, ha='right')
for i, val in enumerate(status_plot['Total_Orders']):
    ax.text(i, val + 200,
            f'{val:,}', ha='center', fontsize=9)
plt.tight_layout()
save_plot(plt, '07_order_status.png')
plt.show()

print("\n" + "=" * 60)
print("PHASE 7 OPERATIONAL ANALYSIS COMPLETE")
print("Reports saved in outputs/reports/")
print("Plots saved in outputs/plots/")
print("=" * 60)