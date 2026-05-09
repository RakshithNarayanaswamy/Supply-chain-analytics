# Supply Chain Analytics & AI Prescriptive Intelligence System

## Project Overview

An end-to-end supply chain analytics platform built on 180,000+ orders from the DataCo Smart Supply Chain dataset. The project covers the full analytical lifecycle — from raw data profiling to AI-generated prescriptive recommendations — uncovering $3.8M in loss orders, a systemic First Class shipping failure, and 70% customer churn risk.

---

## Business Problem

A global supply chain operation was experiencing flat revenue, rising late deliveries, and unidentified profit leakage across markets, shipping modes, and product lines. Leadership lacked visibility into which suppliers, regions, and products were driving operational failures — and had no predictive capability to act before problems escalated.

---

## Key Findings

- **57.3% Late Delivery Rate** — more than half of all orders fail to deliver on time
- **First Class Shipping is 100% Late** — every single First Class order across all 23 regions arrives late, yet customers pay a premium
- **$3.8M in Loss Orders** — 18.7% of all orders generate negative profit
- **11 Regions Drive 80% of Delays** — Central America and Western Europe alone account for 31% of all delay days
- **70.2% Customer Churn Rate** — 14,485 of 20,644 customers have not reordered in 90+ days, putting $35.3M in revenue at risk
- **Revenue Collapsed in Q4 2017** — monthly revenue dropped 41% in November 2017 with no recovery
- **Discounts Do NOT Cause Losses** — statistical testing (p=0.11) proves discount rate has no significant impact on loss orders; the problem is product cost structure

---

## Tech Stack

| Tool                 | Purpose                                                  |
| -------------------- | -------------------------------------------------------- |
| Excel                | Initial data profiling, null detection, outlier flagging |
| Alteryx              | Advanced data profiling and workflow automation          |
| Snowflake            | Cloud database, SQL aggregations, KPI queries            |
| Python (PyCharm)     | Full analysis pipeline — descriptive to predictive       |
| Groq API (LLaMA 3.1) | AI prescriptive recommendations                          |
| Power BI / Tableau   | Final dashboard                                          |

### Python Libraries

```
pandas, numpy, matplotlib, seaborn, scipy, statsmodels,
scikit-learn, torch, google-genai, groq
```

---

## Project Structure

```
SupplyChainAnalysis/
│
├── data/
│   ├── DataCoSupplyChainDataset.csv      # Raw dataset
│   └── supply_chain_clean.csv            # Cleaned dataset
│
├── outputs/
│   ├── plots/                            # All visualizations
│   └── reports/                          # All CSV reports
│
├── utils/
│   └── helpers.py                        # Shared utilities
│
├── 01_data_profiling.py                  # Null, duplicate, outlier detection
├── 02_data_cleaning.py                   # Cleaning, derived columns
├── 03_descriptive_analysis.py            # KPIs, trends, summaries
├── 04_diagnostic_analysis.py             # Root cause, Pareto, correlation
├── 05_statistical_analysis.py            # Hypothesis testing, A/B, Chi-Square
├── 06_segmentation.py                    # RFM, supplier, category segments
├── 07_operational_analysis.py            # Cycle time, SLA, bottlenecks
├── 08_predictive_analysis.py             # Moving averages, regression, Random Forest
└── 08_ai_prescriptive.py                 # Groq LLM prescriptive recommendations
```

---

## Analysis Phases

### Phase 1 — Data Profiling (Excel + Python)

- Profiled 180,519 rows across 53 columns
- Identified 4 null columns including Product Description (100% null) and Order Zipcode (86% null)
- Detected outliers using IQR method — Benefit per Order (10.49%) and Profit Ratio (9.58%)
- Generated distribution plots and correlation heatmap

### Phase 2 — Data Cleaning (Python)

- Dropped 6 irrelevant columns (passwords, images, 100% null fields)
- Converted date columns and engineered derived features:
  - `shipping_delay` — actual minus scheduled days
  - `is_late` — binary late delivery flag
  - `profit_category` — High Profit / Low Profit / Loss / Break Even
  - Time features — year, month, quarter, day of week

### Phase 3 — Descriptive Analysis (Python)

- Core KPIs: $36.8M revenue, $3.97M profit, 10.8% margin
- Revenue breakdown by Market, Shipping Mode, Customer Segment
- Monthly trend showing revenue collapse in Q4 2017
- Top 10 products — Field & Stream Gun Safe drives 18.8% of total revenue alone

### Phase 4 — Diagnostic Analysis (Python)

- Root cause analysis across 7 dimensions — shipping mode, market, region, segment, payment type, day of week, quarter
- Pareto analysis — 11 regions drive 80% of all late deliveries
- Correlation matrix — shipping delay (0.816) is the dominant predictor of late delivery
- Anomaly detection — Dell Laptop generates single-order losses of $2,000–$3,400

### Phase 5 — Statistical Analysis (Python)

- **Hypothesis Test 1** — First Class vs Standard Class delay: T=118, p<0.0001 ✓ Significant
- **Hypothesis Test 2** — Discounts vs Loss Orders: p=0.11 ✗ Not significant
- **ANOVA** — Profit across markets: F=3.33, p=0.009 ✓ Significant
- **Chi-Square** — Shipping Mode vs Late Delivery: χ²=41,856, p<0.0001 ✓ Significant
- **A/B Test** — Standard vs Second Class profit: p=0.29 ✗ No significant difference

### Phase 6 — Segmentation (Python)

- Region segmentation — 4 Star, 12 Stable, 4 At-Risk, 3 Critical regions
- Customer RFM segmentation — Champions (17.3%), Loyal (25%), Potential (45.8%), At-Risk (11.5%), Lost (0.4%)
- Churn analysis — 70.2% churn rate, $35.3M revenue at risk
- Product category segmentation — Golf Bags and Fitness Accessories as Star categories

### Phase 7 — Operational Analysis (Python)

- Cycle time — actual shipping (3.50 days) vs scheduled (2.93 days), gap of 0.57 days
- SLA breach — Second Class 59.7%, Standard Class 39.8%
- Bottleneck — Second Class accounts for 41.9% of all delay days globally
- On-time delivery rate flat at 42.7% for 3 consecutive years — no operational improvement

### Phase 8 — Predictive Analysis (Python)

- Moving averages (3, 6, 12 month) showing revenue trend and Q4 2017 collapse
- Time series decomposition — $116K seasonal amplitude, July peak, February trough
- Linear Regression — R²=0.029, confirming profit is non-linearly driven
- Random Forest — 77.7% accuracy predicting SLA breaches; Late Delivery Risk flag drives 97% of predictive signal

### Phase 9 — AI Prescriptive Layer (Groq + LLaMA 3.1)

- Built risk profiles for 3 at-risk regions, 4 shipping modes, 3 high-risk products
- Auto-generated ranked action plans per entity using LLM API
- Key recommendations:
  - Central Africa — dedicated shipping team projected 25% late rate reduction
  - First Class — activate Standard Class alternatives, projected 60% late rate reduction
  - Field & Stream Gun Safe — 5% price increase projected $1.24M revenue recovery

---

## Snowflake SQL Queries

10 production-grade queries covering:

- Core KPIs aggregation
- Revenue and profit by market
- Shipping mode performance
- Monthly MoM trend with LAG window function
- Top 10 products with loss rate
- Regional late delivery Pareto with cumulative %
- Customer segment analysis
- Loss order deep dive by region x shipping mode
- YoY performance comparison
- SLA breach by region x shipping mode matrix

---

## Model Performance

| Model             | Task                  | Metric   | Score |
| ----------------- | --------------------- | -------- | ----- |
| Linear Regression | Profit prediction     | R²       | 0.029 |
| Random Forest     | SLA breach prediction | Accuracy | 77.7% |
| Random Forest     | SLA breach prediction | Recall   | 96%   |
| Random Forest     | SLA breach prediction | F1 Score | 0.78  |

---

## Business Recommendations

1. **Suspend First Class shipping** until carrier SLA is renegotiated — 100% late rate is operationally unacceptable
2. **Shift Second Class volume** to Standard Class — same profit margin, 40% lower late rate
3. **Focus retention on Champions segment** — 100% churned, $15.3M in recoverable revenue
4. **Review Dell Laptop pricing** — single orders generating $2,000–$3,400 losses, 9 of top 10 worst anomalies
5. **Automate Late Delivery Risk flag** into operational decisions — Random Forest proves it predicts 97% of SLA breaches

---

## Dataset

**DataCo Smart Supply Chain for Big Data Analysis**

- Source: Kaggle
- Rows: 180,519
- Columns: 53
- Date Range: January 2015 — January 2018
- Markets: LATAM, Europe, Pacific Asia, USCA, Africa

---

## How to Run

```bash
# 1. Clone the project
cd SupplyChainAnalysis

# 2. Install dependencies
pip install pandas numpy matplotlib seaborn scipy statsmodels scikit-learn torch groq

# 3. Add your dataset to data/ folder

# 4. Run phases in order
python 01_data_profiling.py
python 02_data_cleaning.py
python 03_descriptive_analysis.py
python 04_diagnostic_analysis.py
python 05_statistical_analysis.py
python 06_segmentation.py
python 07_operational_analysis.py
python 08_predictive_analysis.py
python 08_ai_prescriptive.py
```

---

## Author

**Rakshith Narayanaswamy**
MS Computer Software Engineering — Northeastern University
Data Engineer | Data Analyst
[LinkedIn](https://linkedin.com/in/rakshithnarayanaswamy)
