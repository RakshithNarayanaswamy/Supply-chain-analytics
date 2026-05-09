# ============================================
# SUPPLY CHAIN ANALYSIS
# Phase 2 — Data Cleaning
# ============================================

import pandas as pd
import numpy as np
from utils.helpers import load_data, save_report

# ============================================
# STEP 1 — LOAD
# ============================================

df = load_data()
print(f"Shape before cleaning: {df.shape}")

# ============================================
# STEP 2 — DROP USELESS COLUMNS
# ============================================

drop_cols = [
    'Product Description',  # 100% null
    'Order Zipcode',         # 86% null
    'Customer Email',        # all same value (XXXXXXXXX)
    'Customer Password',     # all same value (XXXXXXXXX)
    'Product Image',         # URL — not useful for analysis
    'Product Status',        # all same value (0)
]

df.drop(columns=drop_cols, inplace=True)
print(f"\nDropped {len(drop_cols)} useless columns")

# ============================================
# STEP 3 — FIX NULL ROWS
# ============================================

# Drop the 8 rows with missing Customer Lname
df.dropna(subset=['Customer Lname'], inplace=True)

# Fill Customer Zipcode nulls with 0
df['Customer Zipcode'] = df['Customer Zipcode'].fillna(0)

print(f"Nulls after cleaning: {df.isnull().sum().sum()}")

# ============================================
# STEP 4 — FIX DATE COLUMNS
# ============================================

df['order date (DateOrders)'] = pd.to_datetime(
    df['order date (DateOrders)'], errors='coerce')

df['shipping date (DateOrders)'] = pd.to_datetime(
    df['shipping date (DateOrders)'], errors='coerce')

print(f"\nDate columns converted successfully")

# ============================================
# STEP 5 — ADD DERIVED COLUMNS
# ============================================

# Actual vs Scheduled shipping gap
df['shipping_delay'] = (
    df['Days for shipping (real)'] -
    df['Days for shipment (scheduled)']
)

# Flag late deliveries as binary
df['is_late'] = df['shipping_delay'].apply(
    lambda x: 1 if x > 0 else 0)

# Extract time features from order date
df['order_year']    = df['order date (DateOrders)'].dt.year
df['order_month']   = df['order date (DateOrders)'].dt.month
df['order_quarter'] = df['order date (DateOrders)'].dt.quarter
df['order_dow']     = df['order date (DateOrders)'].dt.day_name()

print(f"Derived columns added: shipping_delay, is_late, order_year, order_month, order_quarter, order_dow")

# ============================================
# STEP 6 — PROFIT CATEGORY
# ============================================

def profit_category(x):
    if x > 100:   return 'High Profit'
    elif x > 0:   return 'Low Profit'
    elif x == 0:  return 'Break Even'
    else:         return 'Loss'

df['profit_category'] = df['Order Profit Per Order'].apply(profit_category)
print(f"\nProfit Category Distribution:")
print(df['profit_category'].value_counts())

# ============================================
# STEP 7 — FINAL SHAPE & SAVE
# ============================================

print(f"\nShape after cleaning: {df.shape}")
print(f"Columns remaining: {df.columns.tolist()}")

# Save clean dataset
clean_path = '/Users/raks/Documents/Project /SupplyChainAnalysis/data/supply_chain_clean.csv'
df.to_csv(clean_path, index=False)
print(f"\nClean dataset saved to: data/supply_chain_clean.csv")

print("\n" + "=" * 60)
print("PHASE 2 CLEANING COMPLETE")
print("=" * 60)