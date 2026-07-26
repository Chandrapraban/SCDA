"""
EDA on the M5 dataset, subset to store CA_1, before building the ingest/transform pipeline.
Answers the questions that determine downstream design choices:
  - how intermittent is CA_1 demand really (zero-demand ratio)?
  - does sell_prices coverage have gaps that would break a left join?
  - what's the item count / date range / department mix we're working with?
  - are there long zero-runs that look like stockouts vs. genuinely no demand?
"""
from pathlib import Path
import pandas as pd
import numpy as np

RAW_DIR = str(Path(__file__).resolve().parent.parent / "m5-forecasting-accuracy")
STORE_ID = "CA_1"
N_ITEMS = 300

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)

print("Loading calendar.csv...")
calendar = pd.read_csv(f"{RAW_DIR}/calendar.csv", parse_dates=["date"])
print(calendar.shape, calendar["date"].min(), "to", calendar["date"].max())

print("\nLoading sales_train_validation.csv (CA_1 rows only)...")
sales_full = pd.read_csv(f"{RAW_DIR}/sales_train_validation.csv")
sales_ca1 = sales_full[sales_full["store_id"] == STORE_ID].copy()
print("CA_1 rows (SKUs):", sales_ca1.shape[0])
print("dept_id breakdown:\n", sales_ca1["dept_id"].value_counts())
print("cat_id breakdown:\n", sales_ca1["cat_id"].value_counts())

# day columns
day_cols = [c for c in sales_ca1.columns if c.startswith("d_")]
print("\nNumber of day columns:", len(day_cols))

# subset to first N_ITEMS items (sorted for determinism)
item_ids = sorted(sales_ca1["item_id"].unique())[:N_ITEMS]
sub = sales_ca1[sales_ca1["item_id"].isin(item_ids)].copy()
print(f"\nSubset to {len(item_ids)} items -> {sub.shape[0]} rows")

# --- intermittency ---
day_matrix = sub[day_cols].values
zero_ratio_per_sku = (day_matrix == 0).mean(axis=1)
print("\n=== Zero-demand ratio per SKU (fraction of days with 0 units sold) ===")
print(pd.Series(zero_ratio_per_sku).describe())

print("\nSKUs with >90% zero-demand days:", (zero_ratio_per_sku > 0.9).sum(), "/", len(item_ids))
print("SKUs with >50% zero-demand days:", (zero_ratio_per_sku > 0.5).sum(), "/", len(item_ids))
print("SKUs with <10% zero-demand days (fast movers):", (zero_ratio_per_sku < 0.1).sum(), "/", len(item_ids))

# --- longest zero-run per SKU (stockout signal check) ---
def longest_zero_run(row):
    max_run = run = 0
    for v in row:
        if v == 0:
            run += 1
            max_run = max(max_run, run)
        else:
            run = 0
    return max_run

longest_runs = np.apply_along_axis(longest_zero_run, 1, day_matrix)
print("\n=== Longest consecutive zero-day run per SKU ===")
print(pd.Series(longest_runs).describe())
print("SKUs with a zero-run > 90 days (possible discontinued/stockout):", (longest_runs > 90).sum())

# --- total volume distribution (for ABC sanity) ---
total_units = day_matrix.sum(axis=1)
print("\n=== Total units sold over full history, per SKU ===")
print(pd.Series(total_units).describe())

# --- sell_prices coverage check ---
print("\nLoading sell_prices.csv (CA_1 rows only)...")
prices_full = pd.read_csv(f"{RAW_DIR}/sell_prices.csv")
prices_ca1 = prices_full[prices_full["store_id"] == STORE_ID]
prices_sub = prices_ca1[prices_ca1["item_id"].isin(item_ids)]
print("Price rows for subset:", prices_sub.shape[0])
print("Distinct items with at least one price row:", prices_sub["item_id"].nunique(), "/", len(item_ids))

# check wm_yr_wk coverage: does every (item, week) that has sales also have a price?
sales_long_sample = sub.melt(
    id_vars=["item_id", "d"] if False else ["item_id"],
    value_vars=day_cols,
    var_name="d",
    value_name="units_sold",
)
sales_long_sample = sales_long_sample.merge(calendar[["d", "date", "wm_yr_wk"]], on="d", how="left")
merged_check = sales_long_sample.merge(
    prices_sub[["item_id", "wm_yr_wk", "sell_price"]],
    on=["item_id", "wm_yr_wk"],
    how="left",
)
missing_price_rows = merged_check["sell_price"].isna().sum()
print(f"\nDaily rows with no matching sell_price: {missing_price_rows} / {len(merged_check)} "
      f"({missing_price_rows/len(merged_check):.2%})")
missing_price_units = merged_check.loc[merged_check["sell_price"].isna(), "units_sold"].sum()
print(f"Units sold on days with missing price: {missing_price_units} (should be ~0 if missing price == item not yet launched)")

# --- weekly aggregation preview (what transform.py will produce) ---
weekly = merged_check.groupby(["item_id", "wm_yr_wk"], as_index=False).agg(
    units_sold=("units_sold", "sum"),
    unit_price=("sell_price", "mean"),
)
weeks_per_item = weekly.groupby("item_id").size()
print("\n=== Weeks of history per item (after weekly agg) ===")
print(weeks_per_item.describe())

weekly_zero_ratio = weekly.groupby("item_id")["units_sold"].apply(lambda s: (s == 0).mean())
print("\n=== Weekly zero-demand ratio per SKU ===")
print(weekly_zero_ratio.describe())

print("\nDone.")
