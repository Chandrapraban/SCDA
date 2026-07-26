"""
Stage 1: Ingest.

Loads the raw M5 Forecasting Accuracy CSVs, subsets to a single store and a
fixed set of SKUs, reshapes the wide daily-sales matrix into a long
(item_id, date, units_sold, unit_price) table, and writes it to data/raw/.

Design notes from EDA (see notebooks/eda.py):
  - Taking the first N items by sorted item_id is not representative: item_id
    sorts alphabetically by department (FOODS_1 < FOODS_2 < ... < HOUSEHOLD_2),
    so a naive head(N) is 100% FOODS. We stratify the sample across dept_id
    instead so the downstream ABC-XYZ matrix spans a realistic category mix.
  - Rows with no matching sell_price all have units_sold == 0 (items not yet
    listed for sale). We keep those rows here; transform.py is responsible
    for trimming each series to its first actual sale before computing
    demand statistics.
"""

import logging
from pathlib import Path

import pandas as pd

RAW_DATA_DIR = Path(__file__).resolve().parent.parent / "m5-forecasting-accuracy"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
OUTPUT_PATH = OUTPUT_DIR / "sales_long.parquet"

STORE_ID = "CA_1"
N_ITEMS = 300
RANDOM_SEED = 42

logger = logging.getLogger(__name__)


def load_raw_tables(raw_dir=RAW_DATA_DIR):
    """Read sales_train_validation, calendar, and sell_prices CSVs into DataFrames."""
    sales = pd.read_csv(raw_dir / "sales_train_validation.csv")
    calendar = pd.read_csv(raw_dir / "calendar.csv", parse_dates=["date"])
    sell_prices = pd.read_csv(raw_dir / "sell_prices.csv")
    return sales, calendar, sell_prices


def select_item_sample(sales, store_id=STORE_ID, n_items=N_ITEMS, seed=RANDOM_SEED):
    """Return N item_ids for the given store, stratified proportionally across dept_id.

    A plain alphabetical or positional head(N) over-represents departments that
    sort first (FOODS_1/FOODS_2), so we sample proportionally within each
    dept_id group to preserve the store's real category mix.
    """
    store_items = sales.loc[sales["store_id"] == store_id, ["item_id", "dept_id"]].drop_duplicates()
    frac = n_items / len(store_items)

    sampled = (
        store_items.groupby("dept_id", group_keys=False)[["item_id", "dept_id"]]
        .apply(lambda g: g.sample(frac=frac, random_state=seed))
    )

    # rounding in the per-group sample can land a few items short of/over n_items
    if len(sampled) > n_items:
        sampled = sampled.sample(n=n_items, random_state=seed)
    elif len(sampled) < n_items:
        remaining = store_items.loc[~store_items["item_id"].isin(sampled["item_id"])]
        top_up = remaining.sample(n=n_items - len(sampled), random_state=seed)
        sampled = pd.concat([sampled, top_up])

    return sorted(sampled["item_id"].unique())


def melt_to_long(sales, store_id, item_ids):
    """Subset sales to (store_id, item_ids) and melt the d_1..d_N day columns into long format."""
    subset = sales[(sales["store_id"] == store_id) & (sales["item_id"].isin(item_ids))]
    day_cols = [c for c in subset.columns if c.startswith("d_")]

    long_df = subset.melt(
        id_vars=["item_id", "dept_id", "cat_id", "store_id"],
        value_vars=day_cols,
        var_name="d",
        value_name="units_sold",
    )
    return long_df


def join_calendar_and_prices(long_df, calendar, sell_prices, store_id):
    """Attach real calendar dates and the matching weekly unit price to each long-format row."""
    merged = long_df.merge(calendar[["d", "date", "wm_yr_wk"]], on="d", how="left")

    store_prices = sell_prices[sell_prices["store_id"] == store_id][["item_id", "wm_yr_wk", "sell_price"]]
    merged = merged.merge(store_prices, on=["item_id", "wm_yr_wk"], how="left")
    merged = merged.rename(columns={"sell_price": "unit_price"})

    return merged[
        ["item_id", "dept_id", "cat_id", "date", "wm_yr_wk", "units_sold", "unit_price"]
    ].sort_values(["item_id", "date"])


def save(long_df, output_path=OUTPUT_PATH):
    """Write the long-format table to disk as parquet and CSV, creating the output directory if needed."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    long_df.to_parquet(output_path, index=False)
    csv_path = output_path.with_suffix(".csv")
    long_df.to_csv(csv_path, index=False)


def run(raw_dir=RAW_DATA_DIR, store_id=STORE_ID, n_items=N_ITEMS, output_path=OUTPUT_PATH):
    """Execute the full ingest stage and return the long-format DataFrame."""
    logger.info("Loading raw M5 tables from %s", raw_dir)
    sales, calendar, sell_prices = load_raw_tables(raw_dir)

    logger.info("Sampling %d items from store %s (stratified by dept_id)", n_items, store_id)
    item_ids = select_item_sample(sales, store_id, n_items)

    logger.info("Melting wide sales matrix to long format")
    long_df = melt_to_long(sales, store_id, item_ids)

    logger.info("Joining calendar dates and sell prices")
    long_df = join_calendar_and_prices(long_df, calendar, sell_prices, store_id)

    logger.info("Writing %d rows to %s", len(long_df), output_path)
    save(long_df, output_path)

    return long_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    run()
