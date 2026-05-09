# ============================================
# SUPPLY CHAIN ANALYSIS
# Phase 3 — Descriptive Analysis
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
# LOAD CLEAN DATA
# ============================================

df = load_clean_data()

# ============================================
# STEP 1 — CORE KPIs
# ============================================

print("=" * 60)
print("CORE BUSINESS KPIs")
print("=" * 60)

total_orders      = len(df)
total_revenue     = df['Sales'].sum()
total_profit      = df['Order Profit Per Order'].sum()
avg_order_value   = df['Sales'].mean()
avg_profit        = df['Order Profit Per Order'].mean()
late_rate         = df['is_late'].mean() * 100
loss_rate         = (df['profit_category'] == 'Loss').mean() * 100
profit_margin     = (total_profit / total_revenue) * 100

print(f"Total Orders       : {total_orders:,}")
print(f"Total Revenue      : ${total_revenue:,.2f}")
print(f"Total Profit       : ${total_profit:,.2f}")
print(f"Avg Order Value    : ${avg_order_value:,.2f}")
print(f"Avg Profit/Order   : ${avg_profit:,.2f}")
print(f"Late Delivery Rate : {late_rate:.1f}%")
print(f"Loss Order Rate    : {loss_rate:.1f}%")
print(f"Overall Margin     : {profit_margin:.1f}%")

# ============================================
# STEP 2 — REVENUE & PROFIT BY MARKET
# ============================================

print("\n" + "=" * 60)
print("REVENUE & PROFIT BY MARKET")
print("=" * 60)

market_summary = df.groupby('Market').agg(
    Total_Orders   = ('Order Id', 'count'),
    Total_Revenue  = ('Sales', 'sum'),
    Total_Profit   = ('Order Profit Per Order', 'sum'),
    Avg_Profit     = ('Order Profit Per Order', 'mean'),
    Late_Rate      = ('is_late', 'mean')
).round(2)
market_summary['Profit_Margin_%'] = (
    market_summary['Total_Profit'] /
    market_summary['Total_Revenue'] * 100).round(2)
market_summary = market_summary.sort_values('Total_Revenue', ascending=False)
print(market_summary.to_string())
save_report(market_summary.reset_index(), 'market_summary.csv')

# ============================================
# STEP 3 — REVENUE BY SHIPPING MODE
# ============================================

print("\n" + "=" * 60)
print("PERFORMANCE BY SHIPPING MODE")
print("=" * 60)

shipping_summary = df.groupby('Shipping Mode').agg(
    Total_Orders  = ('Order Id', 'count'),
    Total_Revenue = ('Sales', 'sum'),
    Total_Profit  = ('Order Profit Per Order', 'sum'),
    Avg_Delay     = ('shipping_delay', 'mean'),
    Late_Rate     = ('is_late', 'mean')
).round(2)
shipping_summary['Late_Rate_%'] = (
    shipping_summary['Late_Rate'] * 100).round(2)
shipping_summary = shipping_summary.sort_values('Total_Revenue', ascending=False)
print(shipping_summary.to_string())
save_report(shipping_summary.reset_index(), 'shipping_summary.csv')

# ============================================
# STEP 4 — MONTHLY REVENUE TREND (MoM)
# ============================================

print("\n" + "=" * 60)
print("MONTHLY REVENUE TREND")
print("=" * 60)

monthly = df.groupby(['order_year', 'order_month']).agg(
    Total_Revenue = ('Sales', 'sum'),
    Total_Orders  = ('Order Id', 'count'),
    Total_Profit  = ('Order Profit Per Order', 'sum')
).reset_index()
monthly['Period'] = (monthly['order_year'].astype(str) +
                     '-' + monthly['order_month'].astype(str).str.zfill(2))
monthly = monthly.sort_values(['order_year', 'order_month'])
monthly['MoM_Revenue_Change_%'] = monthly['Total_Revenue'].pct_change() * 100
print(monthly[['Period', 'Total_Revenue', 'Total_Orders',
               'Total_Profit', 'MoM_Revenue_Change_%']].to_string(index=False))
save_report(monthly, 'monthly_trend.csv')

# ============================================
# STEP 5 — TOP 10 PRODUCTS BY REVENUE
# ============================================

print("\n" + "=" * 60)
print("TOP 10 PRODUCTS BY REVENUE")
print("=" * 60)

product_summary = df.groupby('Product Name').agg(
    Total_Orders  = ('Order Id', 'count'),
    Total_Revenue = ('Sales', 'sum'),
    Total_Profit  = ('Order Profit Per Order', 'sum'),
    Avg_Discount  = ('Order Item Discount Rate', 'mean')
).round(2)
product_summary['Profit_Margin_%'] = (
    product_summary['Total_Profit'] /
    product_summary['Total_Revenue'] * 100).round(2)
top10_products = product_summary.sort_values(
    'Total_Revenue', ascending=False).head(10)
print(top10_products.to_string())
save_report(product_summary.reset_index(), 'product_summary.csv')

# ============================================
# STEP 6 — DELIVERY STATUS DISTRIBUTION
# ============================================

print("\n" + "=" * 60)
print("DELIVERY STATUS BREAKDOWN")
print("=" * 60)

delivery = df['Delivery Status'].value_counts()
delivery_pct = (delivery / len(df) * 100).round(2)
delivery_df = pd.DataFrame({
    'Count': delivery,
    'Percentage': delivery_pct})
print(delivery_df.to_string())

# ============================================
# STEP 7 — CUSTOMER SEGMENT ANALYSIS
# ============================================

print("\n" + "=" * 60)
print("CUSTOMER SEGMENT ANALYSIS")
print("=" * 60)

segment_summary = df.groupby('Customer Segment').agg(
    Total_Orders   = ('Order Id', 'count'),
    Total_Revenue  = ('Sales', 'sum'),
    Total_Profit   = ('Order Profit Per Order', 'sum'),
    Avg_Order_Val  = ('Sales', 'mean'),
    Late_Rate      = ('is_late', 'mean')
).round(2)
segment_summary['Late_Rate_%'] = (
    segment_summary['Late_Rate'] * 100).round(2)
segment_summary['Revenue_%'] = (
    segment_summary['Total_Revenue'] /
    segment_summary['Total_Revenue'].sum() * 100).round(2)
print(segment_summary.to_string())
save_report(segment_summary.reset_index(), 'segment_summary.csv')

# ============================================
# STEP 8 — VISUALIZATIONS
# ============================================

print("\nGenerating plots...")
sns.set_style('whitegrid')
colors = ['#2196F3', '#4CAF50', '#FF5722', '#9C27B0', '#FF9800']

# --- Plot 1: Revenue by Market ---
fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(market_summary.index,
              market_summary['Total_Revenue'],
              color=colors)
ax.set_title('Total Revenue by Market', fontsize=14, fontweight='bold')
ax.set_xlabel('Market')
ax.set_ylabel('Revenue ($)')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(
    lambda x, _: f'${x:,.0f}'))
for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 50000,
            f'${bar.get_height():,.0f}',
            ha='center', fontsize=9)
plt.tight_layout()
save_plot(plt, '03_revenue_by_market.png')
plt.show()

# --- Plot 2: Monthly Revenue Trend ---
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(monthly['Period'], monthly['Total_Revenue'],
        marker='o', color='#2196F3', linewidth=2)
ax.fill_between(range(len(monthly)),
                monthly['Total_Revenue'],
                alpha=0.1, color='#2196F3')
ax.set_title('Monthly Revenue Trend', fontsize=14, fontweight='bold')
ax.set_xlabel('Month')
ax.set_ylabel('Revenue ($)')
ax.set_xticks(range(len(monthly)))
ax.set_xticklabels(monthly['Period'], rotation=45, ha='right', fontsize=8)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(
    lambda x, _: f'${x:,.0f}'))
plt.tight_layout()
save_plot(plt, '03_monthly_revenue_trend.png')
plt.show()

# --- Plot 3: Delivery Status Pie ---
fig, ax = plt.subplots(figsize=(8, 8))
ax.pie(delivery_df['Count'],
       labels=delivery_df.index,
       autopct='%1.1f%%',
       colors=['#FF5722', '#4CAF50', '#2196F3', '#FF9800'],
       startangle=90)
ax.set_title('Delivery Status Distribution',
             fontsize=14, fontweight='bold')
plt.tight_layout()
save_plot(plt, '03_delivery_status.png')
plt.show()

# --- Plot 4: Profit by Customer Segment ---
fig, ax = plt.subplots(figsize=(8, 6))
bars = ax.bar(segment_summary.index,
              segment_summary['Total_Profit'],
              color=['#2196F3', '#4CAF50', '#FF5722'])
ax.set_title('Total Profit by Customer Segment',
             fontsize=14, fontweight='bold')
ax.set_xlabel('Segment')
ax.set_ylabel('Profit ($)')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(
    lambda x, _: f'${x:,.0f}'))
for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 5000,
            f'${bar.get_height():,.0f}',
            ha='center', fontsize=10)
plt.tight_layout()
save_plot(plt, '03_profit_by_segment.png')
plt.show()

# --- Plot 5: Top 10 Products ---
fig, ax = plt.subplots(figsize=(12, 7))
top10_products['Total_Revenue'].sort_values().plot(
    kind='barh', ax=ax, color='#2196F3')
ax.set_title('Top 10 Products by Revenue',
             fontsize=14, fontweight='bold')
ax.set_xlabel('Revenue ($)')
ax.xaxis.set_major_formatter(mticker.FuncFormatter(
    lambda x, _: f'${x:,.0f}'))
plt.tight_layout()
save_plot(plt, '03_top10_products.png')
plt.show()

print("\n" + "=" * 60)
print("PHASE 3 COMPLETE")
print("Reports saved in outputs/reports/")
print("Plots saved in outputs/plots/")
print("=" * 60)