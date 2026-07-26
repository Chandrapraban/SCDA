"""
Stage 2: Transform.

Reads the raw long-format daily sales table, aggregates to weekly per SKU,
computes demand statistics, and produces the ABC-XYZ segmentation used to
drive inventory policy in inventory.py.

Design notes from EDA (see notebooks/eda.py):
  - Many items have long leading zero-runs before their first real sale
    (item not yet listed; confirmed by unit_price being null on those rows).
    We trim each SKU's series to start at its first actual sale so those
    pre-launch weeks don't deflate demand stats or inflate the intermittence
    ratio and coefficient of variation.

All "assumed" business parameters (lead time by ABC class, lead time
variability, criticality mix) are constants below so they're easy to
justify/change independently of the M5 demand data itself.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

RAW_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "sales_long.parquet"
CLEAN_DIR = Path(__file__).resolve().parent.parent / "data" / "clean"
WEEKLY_DEMAND_PATH = CLEAN_DIR / "weekly_demand.parquet"
SKU_SUMMARY_PATH = CLEAN_DIR / "sku_summary.parquet"

WEEKS_PER_YEAR = 52

# ABC thresholds: classic Pareto split on cumulative share of annual dollar volume
ABC_A_CUTOFF = 0.70
ABC_B_CUTOFF = 0.90  # A: 0-70%, B: 70-90%, C: 90-100%

# XYZ thresholds: textbook coefficient-of-variation bands
XYZ_X_CUTOFF = 0.5   # CV < 0.5  -> X (steady)
XYZ_Y_CUTOFF = 1.0   # 0.5-1.0   -> Y (variable)
                      # CV > 1.0  -> Z (highly erratic / intermittent)

# Synthetic lead time (weeks) by ABC class - assumption, not observed data.
LEAD_TIME_WEEKS_BY_ABC = {"A": 1, "B": 2, "C": 3}
# Synthetic lead time variability, expressed as a coefficient of variation on
# lead time itself, used later by inventory.py's combined demand+lead-time
# safety stock formula.
LEAD_TIME_CV = 0.20

# Synthetic criticality mix (VED: Vital / Essential / Desirable), independent
# of sales volume - mirrors how a service-parts catalog has low-volume parts
# that are still mission-critical. Assigned randomly with fixed weights since
# M5 has no real criticality signal.
CRITICALITY_WEIGHTS = {"Vital": 0.15, "Essential": 0.35, "Desirable": 0.50}
CRITICALITY_SEED = 7

logger = logging.getLogger(__name__)


def load_raw(path=RAW_PATH):
    """Load the long-format raw daily sales table produced by ingest.py."""
    return pd.read_parquet(path)


def trim_pre_launch(df):
    """Drop each SKU's rows before its first non-zero sale (item not yet listed).

    Leading zero-demand days aren't real demand signal - they're periods before
    the item existed on shelf, confirmed by null unit_price on those rows in
    the EDA. Including them would understate mean demand and overstate the
    zero-demand ratio and coefficient of variation.
    """
    first_sale_date = (
        df.loc[df["units_sold"] > 0].groupby("item_id")["date"].min().rename("first_sale_date")
    )
    df = df.merge(first_sale_date, on="item_id", how="left")
    trimmed = df[df["date"] >= df["first_sale_date"]].drop(columns="first_sale_date")
    return trimmed


def aggregate_weekly(df):
    """Aggregate daily rows to weekly per SKU using M5's wm_yr_wk calendar week.

    units_sold is summed (total demand for the week); unit_price is averaged
    (a proxy for the week's typical selling price when price changed mid-week).
    """
    weekly = df.groupby(["item_id", "dept_id", "cat_id", "wm_yr_wk"], as_index=False).agg(
        week_start_date=("date", "min"),
        units_sold=("units_sold", "sum"),
        unit_price=("unit_price", "mean"),
    )
    return weekly.sort_values(["item_id", "week_start_date"])


def compute_demand_stats(weekly):
    """Compute per-SKU mean, std, coefficient of variation, and zero-demand week ratio."""
    stats = weekly.groupby("item_id")["units_sold"].agg(
        mean_weekly_demand="mean",
        std_weekly_demand="std",
    ).reset_index()
    stats["std_weekly_demand"] = stats["std_weekly_demand"].fillna(0.0)
    stats["coefficient_of_variation"] = np.where(
        stats["mean_weekly_demand"] > 0,
        stats["std_weekly_demand"] / stats["mean_weekly_demand"],
        0.0,
    )

    zero_ratio = weekly.groupby("item_id")["units_sold"].apply(lambda s: (s == 0).mean())
    stats = stats.merge(zero_ratio.rename("intermittence_ratio"), on="item_id")

    avg_price = weekly.groupby("item_id")["unit_price"].mean().rename("avg_unit_price")
    stats = stats.merge(avg_price, on="item_id")

    n_weeks = weekly.groupby("item_id").size().rename("n_weeks_observed")
    stats = stats.merge(n_weeks, on="item_id")

    return stats


def segment_abc(stats):
    """Assign ABC class by cumulative share of annual dollar volume (price x demand)."""
    stats = stats.copy()
    stats["annual_dollar_volume"] = (
        stats["avg_unit_price"] * stats["mean_weekly_demand"] * WEEKS_PER_YEAR
    )
    stats = stats.sort_values("annual_dollar_volume", ascending=False)
    total_volume = stats["annual_dollar_volume"].sum()
    stats["cumulative_volume_share"] = stats["annual_dollar_volume"].cumsum() / total_volume

    stats["abc_class"] = np.select(
        [stats["cumulative_volume_share"] <= ABC_A_CUTOFF,
         stats["cumulative_volume_share"] <= ABC_B_CUTOFF],
        ["A", "B"],
        default="C",
    )
    return stats


def segment_xyz(stats):
    """Assign XYZ class by coefficient of variation of weekly demand."""
    stats = stats.copy()
    stats["xyz_class"] = np.select(
        [stats["coefficient_of_variation"] < XYZ_X_CUTOFF,
         stats["coefficient_of_variation"] < XYZ_Y_CUTOFF],
        ["X", "Y"],
        default="Z",
    )
    return stats


def assign_lead_time(stats):
    """Attach synthetic lead time (weeks) and lead time std dev, driven by ABC class.

    Lead time itself is not present in M5 (it's a retail sales dataset, not a
    supply/procurement dataset) - this is a documented assumption standing in
    for a real supplier lead time feed.
    """
    stats = stats.copy()
    stats["lead_time_weeks"] = stats["abc_class"].map(LEAD_TIME_WEEKS_BY_ABC)
    stats["lead_time_std_weeks"] = stats["lead_time_weeks"] * LEAD_TIME_CV
    return stats


def assign_criticality(stats, seed=CRITICALITY_SEED):
    """Attach a synthetic VED criticality tag, independent of sales volume.

    Mirrors a service-parts catalog where a low-volume part can still be
    mission-critical (e.g. it grounds a vehicle) - a dimension pure $-volume
    ABC segmentation misses. No real criticality signal exists in M5, so this
    is randomly assigned with fixed, documented weights.
    """
    stats = stats.copy()
    rng = np.random.default_rng(seed)
    labels = list(CRITICALITY_WEIGHTS.keys())
    weights = list(CRITICALITY_WEIGHTS.values())
    stats["criticality"] = rng.choice(labels, size=len(stats), p=weights)
    return stats


def build_sku_summary(weekly):
    """Run the full stats -> ABC -> XYZ -> lead time -> criticality pipeline on weekly data."""
    stats = compute_demand_stats(weekly)
    stats = segment_abc(stats)
    stats = segment_xyz(stats)
    stats["abc_xyz_segment"] = stats["abc_class"] + stats["xyz_class"]
    stats = assign_lead_time(stats)
    stats = assign_criticality(stats)
    return stats.sort_values("annual_dollar_volume", ascending=False).reset_index(drop=True)


def save(weekly, sku_summary, weekly_path=WEEKLY_DEMAND_PATH, summary_path=SKU_SUMMARY_PATH):
    """Write the weekly demand table and per-SKU summary table to data/clean/ as parquet and CSV."""
    weekly_path.parent.mkdir(parents=True, exist_ok=True)
    weekly.to_parquet(weekly_path, index=False)
    sku_summary.to_parquet(summary_path, index=False)
    weekly.to_csv(weekly_path.with_suffix(".csv"), index=False)
    sku_summary.to_csv(summary_path.with_suffix(".csv"), index=False)


def run(raw_path=RAW_PATH, weekly_path=WEEKLY_DEMAND_PATH, summary_path=SKU_SUMMARY_PATH):
    """Execute the full transform stage and return (weekly_demand, sku_summary)."""
    logger.info("Loading raw data from %s", raw_path)
    df = load_raw(raw_path)

    logger.info("Trimming pre-launch zero-demand periods")
    df = trim_pre_launch(df)

    logger.info("Aggregating daily to weekly per SKU")
    weekly = aggregate_weekly(df)

    logger.info("Computing demand stats and ABC-XYZ segmentation")
    sku_summary = build_sku_summary(weekly)

    logger.info(
        "ABC-XYZ segment counts:\n%s",
        sku_summary["abc_xyz_segment"].value_counts().to_string(),
    )

    logger.info("Writing clean tables to %s", weekly_path.parent)
    save(weekly, sku_summary, weekly_path, summary_path)

    return weekly, sku_summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    run()
