# ============================================
# SUPPLY CHAIN ANALYSIS
# Phase 6 — Segmentation Analysis
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

from utils.helpers import load_clean_data, save_plot, save_report

# ============================================
# LOAD DATA
# ============================================

df = load_clean_data()
sns.set_style('whitegrid')

# ============================================
# STEP 1 — REGION PERFORMANCE SEGMENTATION
# Score every region on 4 dimensions
# ============================================

print("=" * 60)
print("REGION PERFORMANCE SEGMENTATION")
print("=" * 60)

region_stats = df.groupby('Order Region').agg(
    Total_Orders   = ('Order Id', 'count'),
    Total_Revenue  = ('Sales', 'sum'),
    Total_Profit   = ('Order Profit Per Order', 'sum'),
    Avg_Profit     = ('Order Profit Per Order', 'mean'),
    Late_Rate      = ('is_late', 'mean'),
    Loss_Rate      = ('profit_category', lambda x: (x == 'Loss').mean())
).round(4)

region_stats['Profit_Margin_%'] = (
    region_stats['Total_Profit'] /
    region_stats['Total_Revenue'] * 100).round(2)

# Score each region 1-4 on each dimension
scaler = MinMaxScaler()

# Higher profit margin = better score
region_stats['margin_score'] = pd.qcut(
    region_stats['Profit_Margin_%'], 4,
    labels=[1, 2, 3, 4], duplicates='drop')

# Lower late rate = better score
region_stats['late_score'] = pd.qcut(
    region_stats['Late_Rate'], 4,
    labels=[4, 3, 2, 1], duplicates='drop')

# Lower loss rate = better score
region_stats['loss_score'] = pd.qcut(
    region_stats['Loss_Rate'], 4,
    labels=[4, 3, 2, 1], duplicates='drop')

# Higher revenue = better score
region_stats['revenue_score'] = pd.qcut(
    region_stats['Total_Revenue'], 4,
    labels=[1, 2, 3, 4], duplicates='drop')

region_stats['total_score'] = (
    region_stats['margin_score'].astype(int) +
    region_stats['late_score'].astype(int) +
    region_stats['loss_score'].astype(int) +
    region_stats['revenue_score'].astype(int)
)

def region_segment(score):
    if score >= 13:  return 'Star'
    elif score >= 10: return 'Stable'
    elif score >= 7:  return 'At-Risk'
    else:             return 'Critical'

region_stats['Segment'] = region_stats['total_score'].apply(region_segment)

print(region_stats[['Total_Revenue', 'Profit_Margin_%',
                     'Late_Rate', 'Loss_Rate',
                     'total_score', 'Segment']].sort_values(
    'total_score', ascending=False).to_string())
save_report(region_stats.reset_index(), 'region_segmentation.csv')

print("\nSegment Distribution:")
print(region_stats['Segment'].value_counts())

# ============================================
# STEP 2 — SHIPPING MODE SEGMENTATION
# ============================================

print("\n" + "=" * 60)
print("SHIPPING MODE PERFORMANCE SEGMENTATION")
print("=" * 60)

ship_stats = df.groupby('Shipping Mode').agg(
    Total_Orders  = ('Order Id', 'count'),
    Total_Revenue = ('Sales', 'sum'),
    Total_Profit  = ('Order Profit Per Order', 'sum'),
    Avg_Profit    = ('Order Profit Per Order', 'mean'),
    Late_Rate     = ('is_late', 'mean'),
    Avg_Delay     = ('shipping_delay', 'mean')
).round(4)

ship_stats['Profit_Margin_%'] = (
    ship_stats['Total_Profit'] /
    ship_stats['Total_Revenue'] * 100).round(2)
ship_stats['Late_Rate_%'] = (
    ship_stats['Late_Rate'] * 100).round(1)
ship_stats['Order_Share_%'] = (
    ship_stats['Total_Orders'] /
    ship_stats['Total_Orders'].sum() * 100).round(1)

print(ship_stats[[
    'Total_Orders', 'Order_Share_%', 'Avg_Profit',
    'Profit_Margin_%', 'Late_Rate_%', 'Avg_Delay'
]].sort_values('Late_Rate_%').to_string())
save_report(ship_stats.reset_index(), 'shipping_segmentation.csv')

# ============================================
# STEP 3 — CUSTOMER RFM SEGMENTATION
# ============================================

print("\n" + "=" * 60)
print("CUSTOMER RFM SEGMENTATION")
print("=" * 60)

# Reference date = max order date + 1 day
reference_date = df['order date (DateOrders)'].max() + pd.Timedelta(days=1)

rfm = df.groupby('Order Customer Id').agg(
    Recency   = ('order date (DateOrders)',
                 lambda x: (reference_date - x.max()).days),
    Frequency = ('Order Id', 'count'),
    Monetary  = ('Sales', 'sum')
).round(2)

# Score R, F, M on 1-4 scale
rfm['R_Score'] = pd.qcut(rfm['Recency'], 4,
                          labels=[4, 3, 2, 1],
                          duplicates='drop')
rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), 4,
                          labels=[1, 2, 3, 4],
                          duplicates='drop')
rfm['M_Score'] = pd.qcut(rfm['Monetary'], 4,
                          labels=[1, 2, 3, 4],
                          duplicates='drop')

rfm['RFM_Score'] = (rfm['R_Score'].astype(int) +
                    rfm['F_Score'].astype(int) +
                    rfm['M_Score'].astype(int))

def rfm_segment(score):
    if score >= 10:   return 'Champion'
    elif score >= 8:  return 'Loyal'
    elif score >= 6:  return 'Potential'
    elif score >= 4:  return 'At-Risk'
    else:             return 'Lost'

rfm['Customer_Segment'] = rfm['RFM_Score'].apply(rfm_segment)

print("\nRFM Segment Distribution:")
seg_dist = rfm['Customer_Segment'].value_counts()
seg_pct  = (seg_dist / len(rfm) * 100).round(1)
rfm_summary = pd.DataFrame({
    'Count'      : seg_dist,
    'Percentage' : seg_pct
})
print(rfm_summary.to_string())

print("\nRFM Segment Stats:")
rfm_stats = rfm.groupby('Customer_Segment').agg(
    Avg_Recency   = ('Recency', 'mean'),
    Avg_Frequency = ('Frequency', 'mean'),
    Avg_Monetary  = ('Monetary', 'mean'),
    Total_Revenue = ('Monetary', 'sum')
).round(2)
print(rfm_stats.to_string())
save_report(rfm.reset_index(), 'customer_rfm.csv')
save_report(rfm_stats.reset_index(), 'rfm_segment_stats.csv')

# ============================================
# STEP 4 — CHURN ANALYSIS
# ============================================

print("\n" + "=" * 60)
print("CUSTOMER CHURN ANALYSIS")
print("=" * 60)

# Churn = no order in last 90 days
rfm['Churn_Flag'] = rfm['Recency'].apply(
    lambda x: 1 if x > 90 else 0)

churn_rate = rfm['Churn_Flag'].mean() * 100
churned    = rfm[rfm['Churn_Flag'] == 1]
active     = rfm[rfm['Churn_Flag'] == 0]

print(f"Total Customers    : {len(rfm):,}")
print(f"Active Customers   : {len(active):,}")
print(f"Churned Customers  : {len(churned):,}")
print(f"Churn Rate         : {churn_rate:.1f}%")
print(f"Revenue at Risk    : ${churned['Monetary'].sum():,.2f}")
print(f"Avg Churned Value  : ${churned['Monetary'].mean():,.2f}")

print("\nChurn by RFM Segment:")
churn_seg = rfm.groupby('Customer_Segment')['Churn_Flag'].agg(
    ['sum', 'mean']).round(3)
churn_seg.columns = ['Churned_Count', 'Churn_Rate']
churn_seg['Churn_Rate_%'] = (churn_seg['Churn_Rate'] * 100).round(1)
print(churn_seg.to_string())

# ============================================
# STEP 5 — PRODUCT CATEGORY SEGMENTATION
# ============================================

print("\n" + "=" * 60)
print("PRODUCT CATEGORY SEGMENTATION")
print("=" * 60)

cat_stats = df.groupby('Category Name').agg(
    Total_Orders  = ('Order Id', 'count'),
    Total_Revenue = ('Sales', 'sum'),
    Total_Profit  = ('Order Profit Per Order', 'sum'),
    Avg_Profit    = ('Order Profit Per Order', 'mean'),
    Loss_Rate     = ('profit_category',
                     lambda x: (x == 'Loss').mean())
).round(3)

cat_stats['Profit_Margin_%'] = (
    cat_stats['Total_Profit'] /
    cat_stats['Total_Revenue'] * 100).round(2)
cat_stats['Loss_Rate_%'] = (
    cat_stats['Loss_Rate'] * 100).round(1)

def cat_segment(row):
    if row['Profit_Margin_%'] > 12 and row['Loss_Rate_%'] < 17:
        return 'Star Category'
    elif row['Profit_Margin_%'] > 10:
        return 'Stable Category'
    elif row['Loss_Rate_%'] > 22:
        return 'High Risk Category'
    else:
        return 'Review Needed'

cat_stats['Category_Segment'] = cat_stats.apply(cat_segment, axis=1)

print(cat_stats[[
    'Total_Revenue', 'Profit_Margin_%',
    'Loss_Rate_%', 'Category_Segment'
]].sort_values('Profit_Margin_%', ascending=False).head(20).to_string())
save_report(cat_stats.reset_index(), 'category_segmentation.csv')

# ============================================
# STEP 6 — VISUALIZATIONS
# ============================================

print("\nGenerating segmentation plots...")

# --- Plot 1: Region Segments ---
seg_colors = {
    'Star': '#4CAF50', 'Stable': '#2196F3',
    'At-Risk': '#FF9800', 'Critical': '#FF5722'
}
region_plot = region_stats.sort_values('total_score', ascending=True)
colors = [seg_colors[s] for s in region_plot['Segment']]

fig, ax = plt.subplots(figsize=(12, 9))
bars = ax.barh(region_plot.index,
               region_plot['total_score'],
               color=colors)
ax.set_title('Region Performance Segmentation Score',
             fontsize=14, fontweight='bold')
ax.set_xlabel('Total Score (Higher = Better)')
ax.axvline(13, color='green', linestyle='--',
           alpha=0.5, label='Star threshold')
ax.axvline(10, color='blue', linestyle='--',
           alpha=0.5, label='Stable threshold')
ax.axvline(7, color='orange', linestyle='--',
           alpha=0.5, label='At-Risk threshold')
ax.legend()
plt.tight_layout()
save_plot(plt, '06_region_segmentation.png')
plt.show()

# --- Plot 2: RFM Segment Donut ---
fig, ax = plt.subplots(figsize=(9, 9))
colors_rfm = ['#4CAF50', '#2196F3', '#FF9800', '#FF5722', '#9C27B0']
wedges, texts, autotexts = ax.pie(
    rfm_summary['Count'],
    labels=rfm_summary.index,
    autopct='%1.1f%%',
    colors=colors_rfm,
    startangle=90,
    pctdistance=0.85,
    wedgeprops=dict(width=0.5)
)
ax.set_title('Customer RFM Segmentation',
             fontsize=14, fontweight='bold')
plt.tight_layout()
save_plot(plt, '06_rfm_segments.png')
plt.show()

# --- Plot 3: Revenue by RFM Segment ---
rfm_rev = rfm.groupby('Customer_Segment')['Monetary'].sum().sort_values(
    ascending=False)
fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(rfm_rev.index, rfm_rev.values,
              color=['#4CAF50', '#2196F3', '#FF9800',
                     '#FF5722', '#9C27B0'])
ax.set_title('Total Revenue by RFM Segment',
             fontsize=14, fontweight='bold')
ax.set_ylabel('Revenue ($)')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(
    lambda x, _: f'${x:,.0f}'))
for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 50000,
            f'${bar.get_height():,.0f}',
            ha='center', fontsize=9)
plt.tight_layout()
save_plot(plt, '06_revenue_by_rfm.png')
plt.show()

# --- Plot 4: Category Segments ---
cat_plot = cat_stats.sort_values(
    'Profit_Margin_%', ascending=True).tail(20)
cat_colors = {
    'Star Category': '#4CAF50',
    'Stable Category': '#2196F3',
    'High Risk Category': '#FF5722',
    'Review Needed': '#FF9800'
}
colors_cat = [cat_colors[s] for s in cat_plot['Category_Segment']]

fig, ax = plt.subplots(figsize=(12, 9))
ax.barh(cat_plot.index,
        cat_plot['Profit_Margin_%'],
        color=colors_cat)
ax.set_title('Product Category Profit Margin % — Segmented',
             fontsize=14, fontweight='bold')
ax.set_xlabel('Profit Margin (%)')
plt.tight_layout()
save_plot(plt, '06_category_segmentation.png')
plt.show()

print("\n" + "=" * 60)
print("PHASE 6 SEGMENTATION COMPLETE")
print("Reports saved in outputs/reports/")
print("Plots saved in outputs/plots/")
print("=" * 60)