# ============================================
# UTILS — helpers.py
# Reusable functions across all phases
# ============================================

import os
import pandas as pd

# ============================================
# FILE PATHS — Update project path here once
# ============================================

BASE_DIR    = '/Users/raks/Documents/Project/SupplyChainAnalysis'
DATA_PATH   = '/Users/raks/Documents/Project /SupplyChainAnalysis/data/DataCoSupplyChainDataset.csv'
PLOTS_DIR   = '/Users/raks/Documents/Project /SupplyChainAnalysis/outputs/plots'
REPORTS_DIR = '/Users/raks/Documents/Project /SupplyChainAnalysis/outputs/reports'
# ============================================
# LOAD DATA
# ============================================

def load_data():
    df = pd.read_csv(DATA_PATH, encoding='unicode_escape', low_memory=False)
    print(f"Data loaded: {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df

# ============================================
# SAVE PLOT
# ============================================

def save_plot(plt, filename):
    path = os.path.join(PLOTS_DIR, filename)
    plt.savefig(path, dpi=150, bbox_inches='tight')
    print(f"Plot saved: {path}")

# ============================================
# SAVE REPORT
# ============================================

def save_report(df, filename):
    path = os.path.join(REPORTS_DIR, filename)
    df.to_csv(path, index=False)
    print(f"Report saved: {path}")


CLEAN_DATA_PATH = '/Users/raks/Documents/Project /SupplyChainAnalysis/data/supply_chain_clean.csv'
def load_clean_data():
    df = pd.read_csv(CLEAN_DATA_PATH,
                     encoding='unicode_escape',
                     low_memory=False,
                     parse_dates=['order date (DateOrders)',
                                  'shipping date (DateOrders)'])
    print(f"Clean data loaded: {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df