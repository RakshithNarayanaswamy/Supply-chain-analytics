# ============================================
# SUPPLY CHAIN ANALYSIS
# Phase 9 — AI Prescriptive Layer
# ============================================

import pandas as pd
import numpy as np
from groq import Groq

import time
import warnings
warnings.filterwarnings('ignore')

from utils.helpers import load_clean_data, save_report

# ============================================
# LOAD DATA
# ============================================

df = load_clean_data()

# Recreate needed columns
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

# ============================================
# STEP 1 — BUILD REGION RISK PROFILES
# ============================================

print("=" * 60)
print("BUILDING REGION RISK PROFILES")
print("=" * 60)

region_profile = df.groupby('Order Region').agg(
    Total_Orders    = ('Order Id', 'count'),
    Total_Revenue   = ('Sales', 'sum'),
    Total_Profit    = ('Order Profit Per Order', 'sum'),
    Avg_Profit      = ('Order Profit Per Order', 'mean'),
    Late_Rate       = ('is_late', 'mean'),
    Loss_Rate       = ('profit_category',
                       lambda x: (x == 'Loss').mean()),
    SLA_Breach_Rate = ('SLA_Breach', 'mean'),
    Avg_Delay       = ('shipping_delay', 'mean'),
    Top_Ship_Mode   = ('Shipping Mode',
                       lambda x: x.value_counts().index[0])
).round(4)

region_profile['Profit_Margin_%'] = (
    region_profile['Total_Profit'] /
    region_profile['Total_Revenue'] * 100).round(2)
region_profile['Late_Rate_%'] = (
    region_profile['Late_Rate'] * 100).round(1)
region_profile['Loss_Rate_%'] = (
    region_profile['Loss_Rate'] * 100).round(1)
region_profile['SLA_Breach_%'] = (
    region_profile['SLA_Breach_Rate'] * 100).round(1)

# Risk score — higher = more at risk
region_profile['Risk_Score'] = (
    region_profile['Late_Rate'] * 0.4 +
    region_profile['Loss_Rate'] * 0.3 +
    region_profile['SLA_Breach_Rate'] * 0.3
).round(4)

region_profile = region_profile.sort_values(
    'Risk_Score', ascending=False)

print(region_profile[[
    'Total_Revenue', 'Late_Rate_%',
    'Loss_Rate_%', 'SLA_Breach_%', 'Risk_Score'
]].head(10).to_string())

# Top 5 at-risk regions
top_risk_regions = region_profile.head(3)
print(f"\nTop 5 At-Risk Regions identified")

# ============================================
# STEP 2 — BUILD SHIPPING MODE RISK PROFILES
# ============================================

print("\n" + "=" * 60)
print("BUILDING SHIPPING MODE RISK PROFILES")
print("=" * 60)

ship_profile = df.groupby('Shipping Mode').agg(
    Total_Orders    = ('Order Id', 'count'),
    Total_Revenue   = ('Sales', 'sum'),
    Avg_Profit      = ('Order Profit Per Order', 'mean'),
    Late_Rate       = ('is_late', 'mean'),
    SLA_Breach_Rate = ('SLA_Breach', 'mean'),
    Avg_Delay       = ('shipping_delay', 'mean'),
    Loss_Rate       = ('profit_category',
                       lambda x: (x == 'Loss').mean())
).round(4)

ship_profile['Late_Rate_%'] = (
    ship_profile['Late_Rate'] * 100).round(1)
ship_profile['SLA_Breach_%'] = (
    ship_profile['SLA_Breach_Rate'] * 100).round(1)
ship_profile['Loss_Rate_%'] = (
    ship_profile['Loss_Rate'] * 100).round(1)

print(ship_profile[[
    'Total_Orders', 'Late_Rate_%',
    'SLA_Breach_%', 'Avg_Delay', 'Avg_Profit'
]].to_string())

# ============================================
# STEP 3 — BUILD PRODUCT RISK PROFILES
# ============================================

print("\n" + "=" * 60)
print("BUILDING PRODUCT RISK PROFILES")
print("=" * 60)

product_profile = df.groupby('Product Name').agg(
    Total_Orders  = ('Order Id', 'count'),
    Total_Revenue = ('Sales', 'sum'),
    Total_Profit  = ('Order Profit Per Order', 'sum'),
    Loss_Orders   = ('profit_category',
                     lambda x: (x == 'Loss').sum()),
    Loss_Rate     = ('profit_category',
                     lambda x: (x == 'Loss').mean()),
    Avg_Discount  = ('Order Item Discount Rate', 'mean')
).round(4)

product_profile['Profit_Margin_%'] = (
    product_profile['Total_Profit'] /
    product_profile['Total_Revenue'] * 100).round(2)
product_profile['Loss_Rate_%'] = (
    product_profile['Loss_Rate'] * 100).round(1)

# Products with high revenue but high loss rate
product_profile['Revenue_at_Risk'] = (
    product_profile['Total_Revenue'] *
    product_profile['Loss_Rate']).round(2)

top_risk_products = product_profile.sort_values(
    'Revenue_at_Risk', ascending=False).head(3)

print(top_risk_products[[
    'Total_Revenue', 'Loss_Rate_%',
    'Revenue_at_Risk', 'Avg_Discount'
]].to_string())

# ============================================
# STEP 4 — AI PRESCRIPTIVE ENGINE
# ============================================

print("\n" + "=" * 60)
print("AI PRESCRIPTIVE ENGINE — GENERATING RECOMMENDATIONS")
print("=" * 60)


client = OPENAPI

def generate_region_recommendation(region_name, stats):
    prompt = f"""
You are a senior supply chain analyst providing executive-level recommendations.

REGION PERFORMANCE DATA:
- Region: {region_name}
- Total Revenue: ${stats['Total_Revenue']:,.2f}
- Late Delivery Rate: {stats['Late_Rate_%']}%
- SLA Breach Rate: {stats['SLA_Breach_%']}%
- Loss Order Rate: {stats['Loss_Rate_%']}%
- Average Shipping Delay: {stats['Avg_Delay']:.2f} days
- Profit Margin: {stats['Profit_Margin_%']}%
- Primary Shipping Mode: {stats['Top_Ship_Mode']}
- Risk Score: {stats['Risk_Score']:.4f}

Provide a concise prescriptive recommendation with:
1. ROOT CAUSE (1 sentence — what is most likely driving the poor performance)
2. TOP 3 ACTIONS (specific, ranked, actionable — not generic)
3. EXPECTED IMPACT (quantified estimate of improvement)
4. PRIORITY LEVEL (Critical / High / Medium)

Keep response under 200 words. Be specific and business-focused.
"""
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=300
    )
    return response.choices[0].message.content

def generate_shipping_recommendation(mode, stats):
    prompt = f"""
You are a senior supply chain analyst providing executive-level recommendations.

SHIPPING MODE PERFORMANCE DATA:
- Shipping Mode: {mode}
- Total Orders: {stats['Total_Orders']:,}
- Late Delivery Rate: {stats['Late_Rate_%']}%
- SLA Breach Rate: {stats['SLA_Breach_%']}%
- Average Delay: {stats['Avg_Delay']:.2f} days
- Average Profit per Order: ${stats['Avg_Profit']:.2f}
- Loss Order Rate: {stats['Loss_Rate_%']}%

Provide a concise prescriptive recommendation with:
1. ROOT CAUSE (1 sentence)
2. TOP 3 ACTIONS (specific and ranked)
3. EXPECTED IMPACT (quantified)
4. PRIORITY LEVEL (Critical / High / Medium)

Keep response under 200 words. Be direct and specific.
"""
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=300
    )
    return response.choices[0].message.content

def generate_product_recommendation(product, stats):
    prompt = f"""
You are a senior supply chain analyst providing executive-level recommendations.

PRODUCT PERFORMANCE DATA:
- Product: {product}
- Total Revenue: ${stats['Total_Revenue']:,.2f}
- Loss Order Rate: {stats['Loss_Rate_%']}%
- Revenue at Risk: ${stats['Revenue_at_Risk']:,.2f}
- Average Discount Rate: {stats['Avg_Discount']*100:.1f}%
- Profit Margin: {stats['Profit_Margin_%']}%
- Total Loss Orders: {stats['Loss_Orders']:,}

Provide a concise prescriptive recommendation with:
1. ROOT CAUSE (1 sentence — why is this product generating losses)
2. TOP 3 ACTIONS (specific pricing or operational fixes)
3. EXPECTED IMPACT (quantified revenue recovery estimate)
4. PRIORITY LEVEL (Critical / High / Medium)

Keep response under 200 words. Be direct and specific.
"""
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=300
    )
    return response.choices[0].message.content

# ============================================
# STEP 5 — GENERATE RECOMMENDATIONS
# ============================================

recommendations = []

# Region recommendations
print("\n--- Generating Region Recommendations ---")
for region, stats in top_risk_regions.iterrows():
    print(f"  Processing: {region}...")
    rec = generate_region_recommendation(region, stats)
    recommendations.append({
        'Category'       : 'Region',
        'Name'           : region,
        'Risk_Score'     : stats['Risk_Score'],
        'Late_Rate_%'    : stats['Late_Rate_%'],
        'Loss_Rate_%'    : stats['Loss_Rate_%'],
        'Total_Revenue'  : stats['Total_Revenue'],
        'Recommendation' : rec
    })
    print(f"\n{'='*50}")
    print(f"REGION: {region}")
    print(f"{'='*50}")
    print(rec)
    time.sleep(2)

# Shipping mode recommendations
print("\n--- Generating Shipping Mode Recommendations ---")
for mode, stats in ship_profile.iterrows():
    print(f"  Processing: {mode}...")
    rec = generate_shipping_recommendation(mode, stats)
    recommendations.append({
        'Category'       : 'Shipping Mode',
        'Name'           : mode,
        'Risk_Score'     : stats['Late_Rate'],
        'Late_Rate_%'    : stats['Late_Rate_%'],
        'Loss_Rate_%'    : stats['Loss_Rate_%'],
        'Total_Revenue'  : stats['Total_Revenue'],
        'Recommendation' : rec
    })
    print(f"\n{'='*50}")
    print(f"SHIPPING MODE: {mode}")
    print(f"{'='*50}")
    print(rec)
    time.sleep(2)

# Product recommendations
print("\n--- Generating Product Recommendations ---")
for product, stats in top_risk_products.iterrows():
    print(f"  Processing: {product[:40]}...")
    rec = generate_product_recommendation(product, stats)
    recommendations.append({
        'Category'       : 'Product',
        'Name'           : product,
        'Risk_Score'     : stats['Loss_Rate'],
        'Late_Rate_%'    : 0,
        'Loss_Rate_%'    : stats['Loss_Rate_%'],
        'Total_Revenue'  : stats['Total_Revenue'],
        'Recommendation' : rec
    })
    print(f"\n{'='*50}")
    print(f"PRODUCT: {product[:60]}")
    print(f"{'='*50}")
    print(rec)
    time.sleep(2)

# ============================================
# STEP 6 — SAVE ALL RECOMMENDATIONS
# ============================================

rec_df = pd.DataFrame(recommendations)
save_report(rec_df, 'ai_prescriptive_recommendations.csv')

print("\n" + "=" * 60)
print(f"PHASE 9 COMPLETE")
print(f"Total Recommendations Generated: {len(recommendations)}")
print(f"Saved to outputs/reports/ai_prescriptive_recommendations.csv")
print("=" * 60)