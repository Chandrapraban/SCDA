"""
Stage 4: Inventory policy.

Turns each SKU's winning forecast and forecast error (from forecast.py) plus
its ABC/XYZ segmentation and lead time (from transform.py) into concrete
inventory policy parameters: safety stock, reorder point, EOQ, and a
service-level-vs-cost tradeoff curve per ABC class.

All cost/service assumptions (order cost, holding cost rate, target service
level, stockout cost) are constants below - they are not present in M5 (a
retail sales dataset with no procurement/cost data) and are documented,
easily-changed stand-ins for a real supplier/finance feed.

Safety stock formula: this implementation uses the combined demand+lead-time
uncertainty formula (Silver/Pyke/Peterson) rather than the demand-only
z*sigma*sqrt(LT) formula, since transform.py assigns each SKU a synthetic
lead time *variability* (LEAD_TIME_CV) alongside its lead time - ignoring
that variability would understate safety stock for long-lead-time C-class
parts:
    SS = z * sqrt(LT * sigma_D^2 + D_avg^2 * sigma_LT^2)
This reduces to the simpler z*sigma_D*sqrt(LT) formula when lead time
variability (sigma_LT) is zero.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

CLEAN_DIR = Path(__file__).resolve().parent.parent / "data" / "clean"
SKU_SUMMARY_PATH = CLEAN_DIR / "sku_summary.parquet"
FORECAST_SUMMARY_PATH = CLEAN_DIR / "forecast_summary.parquet"
WEEKLY_DEMAND_PATH = CLEAN_DIR / "weekly_demand.parquet"
INVENTORY_PARAMS_PATH = CLEAN_DIR / "inventory_params.parquet"
COST_CURVE_PATH = CLEAN_DIR / "cost_curve.parquet"

WEEKS_PER_YEAR = 52
TEST_HORIZON_WEEKS = 12  # must match forecast.py's holdout length

ORDER_COST = 50.0             # $ per purchase order, assumed
HOLDING_COST_RATE = 0.20      # fraction of unit price held per year, assumed
TARGET_SERVICE_LEVEL = 0.95   # default cycle service level used for the headline policy
STOCKOUT_COST_MULTIPLIER = 5.0  # stockout cost = this x unit_price per unit short, assumed

SERVICE_LEVELS_FOR_CURVE = np.round(np.arange(0.80, 0.991, 0.01), 2)

logger = logging.getLogger(__name__)


def load_inputs(sku_summary_path=SKU_SUMMARY_PATH, forecast_summary_path=FORECAST_SUMMARY_PATH):
    """Load and join the SKU segmentation table with the winning-method forecast table."""
    sku_summary = pd.read_parquet(sku_summary_path)
    forecast_summary = pd.read_parquet(forecast_summary_path)
    merged = sku_summary.merge(forecast_summary, on="item_id", how="inner")
    merged["annual_demand"] = merged["forecast_weekly_demand"] * WEEKS_PER_YEAR
    return merged


def z_score_for_service_level(service_level):
    """Convert a target cycle service level (e.g. 0.95) into a standard normal z-score."""
    return norm.ppf(service_level)


def normal_loss_function(z):
    """Standard normal unit loss integral L(z) = phi(z) - z*(1 - Phi(z)).

    Used to estimate expected shortage per order cycle for the stockout cost term.
    """
    return norm.pdf(z) - z * (1 - norm.cdf(z))


def compute_safety_stock(df, z_score):
    """Safety stock under combined demand and lead-time uncertainty (see module docstring)."""
    demand_variance_term = df["lead_time_weeks"] * df["forecast_error_std"] ** 2
    lead_time_variance_term = (df["forecast_weekly_demand"] ** 2) * (df["lead_time_std_weeks"] ** 2)
    combined_std = np.sqrt(demand_variance_term + lead_time_variance_term)
    return z_score * combined_std, combined_std


def compute_eoq(df, order_cost=ORDER_COST, holding_cost_rate=HOLDING_COST_RATE):
    """Economic order quantity: sqrt(2 * annual_demand * order_cost / holding_cost)."""
    holding_cost_per_unit = holding_cost_rate * df["avg_unit_price"]
    holding_cost_per_unit = holding_cost_per_unit.clip(lower=0.01)  # guard against $0 items
    eoq = np.sqrt((2 * df["annual_demand"] * order_cost) / holding_cost_per_unit)
    return eoq.clip(lower=1.0)  # never recommend ordering less than 1 unit


def compute_costs(df, safety_stock, combined_std, z_score, eoq):
    """Annual holding + ordering + stockout cost given a policy (safety_stock, eoq) at z_score."""
    holding_cost = HOLDING_COST_RATE * df["avg_unit_price"] * (eoq / 2 + safety_stock)

    orders_per_year = df["annual_demand"] / eoq
    ordering_cost = ORDER_COST * orders_per_year

    expected_shortage_per_cycle = combined_std * normal_loss_function(z_score)
    expected_annual_shortage_units = expected_shortage_per_cycle * orders_per_year
    stockout_cost = STOCKOUT_COST_MULTIPLIER * df["avg_unit_price"] * expected_annual_shortage_units

    total_cost = holding_cost + ordering_cost + stockout_cost
    return holding_cost, ordering_cost, stockout_cost, total_cost


def compute_sku_policy(df, target_service_level=TARGET_SERVICE_LEVEL):
    """Compute the headline inventory policy (safety stock, ROP, EOQ, costs) for every SKU
    at the target service level."""
    df = df.copy()
    z = z_score_for_service_level(target_service_level)
    df["target_service_level"] = target_service_level
    df["z_score"] = z

    df["eoq"] = compute_eoq(df)
    df["safety_stock"], combined_std = compute_safety_stock(df, z)
    df["reorder_point"] = df["forecast_weekly_demand"] * df["lead_time_weeks"] + df["safety_stock"]

    holding, ordering, stockout, total = compute_costs(df, df["safety_stock"], combined_std, z, df["eoq"])
    df["annual_holding_cost"] = holding
    df["annual_ordering_cost"] = ordering
    df["annual_stockout_cost"] = stockout
    df["annual_total_cost"] = total

    return df


def build_cost_curve(df, service_levels=SERVICE_LEVELS_FOR_CURVE):
    """Total inventory cost (holding + ordering + stockout), summed across all SKUs in each
    ABC class, at each service level from 80% to 99%. EOQ is fixed per SKU (service-level
    independent); only safety stock and its resulting costs move with the service level."""
    rows = []
    for service_level in service_levels:
        z = z_score_for_service_level(service_level)
        safety_stock, combined_std = compute_safety_stock(df, z)
        holding, ordering, stockout, total = compute_costs(df, safety_stock, combined_std, z, df["eoq"])

        class_costs = pd.DataFrame({
            "abc_class": df["abc_class"],
            "holding_cost": holding,
            "ordering_cost": ordering,
            "stockout_cost": stockout,
            "total_cost": total,
        }).groupby("abc_class", as_index=False).sum(numeric_only=True)
        class_costs["service_level"] = service_level
        rows.append(class_costs)

    return pd.concat(rows, ignore_index=True)[
        ["abc_class", "service_level", "holding_cost", "ordering_cost", "stockout_cost", "total_cost"]
    ]


def simulate_fill_rate(test_demand, reorder_point, order_qty, lead_time_weeks):
    """Lightweight weekly-review simulation of the (reorder_point, order_qty) policy against
    actual holdout demand, used to sanity-check the achieved fill rate against the target
    service level the policy was designed for.

    Starts with on-hand inventory at reorder_point + order_qty (just-replenished state).
    Each week: demand is deducted; if on-hand falls to/below the reorder point and no order
    is already in flight, a replenishment of order_qty is triggered, arriving after
    lead_time_weeks. Returns the fraction of total demand met from stock (fill rate).
    """
    lead_time = max(1, int(round(lead_time_weeks)))
    on_hand = reorder_point + order_qty
    weeks_until_arrival = None
    total_demand = 0.0
    total_shortfall = 0.0

    for week_demand in test_demand:
        if weeks_until_arrival is not None:
            weeks_until_arrival -= 1
            if weeks_until_arrival <= 0:
                on_hand += order_qty
                weeks_until_arrival = None

        shortfall = max(0.0, week_demand - on_hand)
        on_hand = max(0.0, on_hand - week_demand)
        total_shortfall += shortfall
        total_demand += week_demand

        if on_hand <= reorder_point and weeks_until_arrival is None:
            weeks_until_arrival = lead_time

    if total_demand == 0:
        return 1.0
    return 1.0 - (total_shortfall / total_demand)


def backtest_fill_rate(policy_df, weekly, horizon=TEST_HORIZON_WEEKS):
    """Run simulate_fill_rate per SKU against its actual held-out demand and attach the
    achieved fill rate alongside the target service level for comparison."""
    results = {}
    for item_id, group in weekly.groupby("item_id"):
        series = group.sort_values("week_start_date")["units_sold"].values
        if len(series) <= horizon:
            continue
        test_demand = series[-horizon:]
        row = policy_df.loc[policy_df["item_id"] == item_id]
        if row.empty:
            continue
        row = row.iloc[0]
        results[item_id] = simulate_fill_rate(
            test_demand, row["reorder_point"], row["eoq"], row["lead_time_weeks"]
        )

    fill_rates = pd.Series(results, name="achieved_fill_rate_backtest").rename_axis("item_id").reset_index()
    return policy_df.merge(fill_rates, on="item_id", how="left")


def save(policy_df, cost_curve_df, policy_path=INVENTORY_PARAMS_PATH, cost_curve_path=COST_CURVE_PATH):
    """Write per-SKU inventory parameters and the ABC-class cost curve to data/clean/ as parquet and CSV."""
    policy_path.parent.mkdir(parents=True, exist_ok=True)
    policy_df.to_parquet(policy_path, index=False)
    cost_curve_df.to_parquet(cost_curve_path, index=False)
    policy_df.to_csv(policy_path.with_suffix(".csv"), index=False)
    cost_curve_df.to_csv(cost_curve_path.with_suffix(".csv"), index=False)


def run(target_service_level=TARGET_SERVICE_LEVEL):
    """Execute the full inventory stage and return (policy_df, cost_curve_df)."""
    logger.info("Loading SKU summary and forecast summary")
    df = load_inputs()

    logger.info("Computing safety stock, reorder point, and EOQ at %.0f%% target service level",
                target_service_level * 100)
    policy_df = compute_sku_policy(df, target_service_level)

    logger.info("Building total-cost-vs-service-level curve per ABC class (80%%-99%%)")
    cost_curve_df = build_cost_curve(policy_df)

    logger.info("Backtesting policy fill rate against %d-week holdout demand", TEST_HORIZON_WEEKS)
    weekly = pd.read_parquet(WEEKLY_DEMAND_PATH)
    policy_df = backtest_fill_rate(policy_df, weekly)
    logger.info(
        "Median achieved fill rate vs %.0f%% target: %.1f%%",
        target_service_level * 100,
        policy_df["achieved_fill_rate_backtest"].median() * 100,
    )

    logger.info("Writing inventory tables to %s", INVENTORY_PARAMS_PATH.parent)
    save(policy_df, cost_curve_df)

    return policy_df, cost_curve_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    run()
