"""
Stage 3: Forecast.

Chronological holdout backtest of four intermittent-demand forecasting
methods (Naive, Seasonal Naive, Croston, SBA) per SKU, scored by MASE and
bias, with the lowest-MASE method selected as each SKU's forecast for
inventory.py.

Why not MAPE: MAPE divides each period's error by that period's actual value.
Service-parts/M5-style demand has many zero-demand weeks (see
notebooks/eda.py - post-trim intermittence ratio averages ~21%), so MAPE
divides by zero on every zero-demand period and is undefined/blows up. MASE
instead scales the forecast error by the in-sample mean absolute one-step
naive error, which is well-defined even when many actuals are zero and is
comparable across SKUs with very different demand levels.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

WEEKLY_DEMAND_PATH = Path(__file__).resolve().parent.parent / "data" / "clean" / "weekly_demand.parquet"
CLEAN_DIR = Path(__file__).resolve().parent.parent / "data" / "clean"
FORECAST_SCORES_PATH = CLEAN_DIR / "forecast_scores.parquet"
FORECAST_SUMMARY_PATH = CLEAN_DIR / "forecast_summary.parquet"

TEST_HORIZON_WEEKS = 12
SEASONAL_PERIOD_DEFAULT = 52
CROSTON_ALPHA = 0.1
MASE_EPSILON = 1e-6  # guards against a zero in-sample scaling denominator

logger = logging.getLogger(__name__)


def load_weekly(path=WEEKLY_DEMAND_PATH):
    """Load the weekly per-SKU demand table produced by transform.py."""
    return pd.read_parquet(path).sort_values(["item_id", "week_start_date"])


def train_test_split(series, horizon=TEST_HORIZON_WEEKS):
    """Chronologically split a single SKU's ordered demand series into train/test arrays."""
    values = series.values
    if len(values) <= horizon:
        return values, np.array([])
    return values[:-horizon], values[-horizon:]


def naive_forecast(train, horizon):
    """Forecast = last observed value, repeated for every future period."""
    last_value = train[-1] if len(train) else 0.0
    return np.full(horizon, last_value, dtype=float)


def seasonal_naive_forecast(train, horizon, default_period=SEASONAL_PERIOD_DEFAULT):
    """Forecast by repeating the last full seasonal cycle observed in training data.

    Uses period 52 (weeks/year) when enough history exists, otherwise falls
    back to a shorter period bounded by available training length so the
    method degrades gracefully on short-lived SKUs instead of failing.
    """
    period = min(default_period, len(train)) if len(train) > 0 else 1
    period = max(period, 1)
    last_cycle = train[-period:]
    repeats = int(np.ceil(horizon / period))
    return np.tile(last_cycle, repeats)[:horizon]


def _croston_rate(train, alpha=CROSTON_ALPHA, bias_correct=False):
    """Shared Croston engine: alternating exponential smoothing of demand size
    and inter-demand interval, updated only on non-zero-demand periods.

    Returns the flat demand-rate forecast (z_hat / x_hat), optionally scaled
    by the Syntetos-Boylan Approximation bias correction factor (1 - alpha/2).
    """
    z_hat = None
    x_hat = None
    interval = 0
    for value in train:
        if value == 0:
            interval += 1
            continue
        if z_hat is None:
            z_hat = float(value)
            x_hat = float(interval + 1)
        else:
            z_hat = alpha * value + (1 - alpha) * z_hat
            x_hat = alpha * (interval + 1) + (1 - alpha) * x_hat
        interval = 0

    if z_hat is None or x_hat in (None, 0):
        return 0.0

    rate = z_hat / x_hat
    if bias_correct:
        rate *= (1 - alpha / 2)
    return rate


def croston_forecast(train, horizon, alpha=CROSTON_ALPHA):
    """Croston's method: flat forecast at the smoothed demand-size/interval rate."""
    rate = _croston_rate(train, alpha, bias_correct=False)
    return np.full(horizon, rate, dtype=float)


def sba_forecast(train, horizon, alpha=CROSTON_ALPHA):
    """Syntetos-Boylan Approximation: Croston's rate with a bias-correction factor."""
    rate = _croston_rate(train, alpha, bias_correct=True)
    return np.full(horizon, rate, dtype=float)


FORECAST_METHODS = {
    "naive": naive_forecast,
    "seasonal_naive": seasonal_naive_forecast,
    "croston": croston_forecast,
    "sba": sba_forecast,
}


def mase(actual, forecast, train):
    """Mean Absolute Scaled Error: MAE of the forecast, scaled by the in-sample
    mean absolute one-step naive error. Well-defined with zero-demand actuals,
    unlike MAPE - see module docstring."""
    if len(train) < 2:
        return np.nan
    in_sample_denom = np.mean(np.abs(np.diff(train)))
    if in_sample_denom < MASE_EPSILON:
        in_sample_denom = MASE_EPSILON
    mae = np.mean(np.abs(actual - forecast))
    return mae / in_sample_denom


def mean_bias(actual, forecast):
    """Mean forecast error (forecast - actual): positive means systematic over-forecasting."""
    return np.mean(forecast - actual)


def score_sku(item_id, train, test, horizon=TEST_HORIZON_WEEKS):
    """Run all four methods for one SKU and return a per-method scoring DataFrame."""
    rows = []
    for method_name, method_fn in FORECAST_METHODS.items():
        forecast = method_fn(train, horizon)
        rows.append({
            "item_id": item_id,
            "method": method_name,
            "mase": mase(test, forecast, train),
            "bias": mean_bias(test, forecast),
            "forecast_error_std": np.std(test - forecast) if len(test) else np.nan,
            "forecast_mean": np.mean(forecast),
        })
    return pd.DataFrame(rows)


def score_all_skus(weekly, horizon=TEST_HORIZON_WEEKS):
    """Score all four forecasting methods for every SKU in the weekly demand table."""
    all_scores = []
    for item_id, group in weekly.groupby("item_id"):
        series = group.sort_values("week_start_date")["units_sold"]
        train, test = train_test_split(series, horizon)
        if len(test) == 0:
            logger.warning("Skipping %s: fewer than %d weeks of history", item_id, horizon)
            continue
        all_scores.append(score_sku(item_id, train, test, horizon))
    return pd.concat(all_scores, ignore_index=True)


def select_best_method(scores):
    """Pick the lowest-MASE method per SKU as the forecast summary used downstream."""
    scores = scores.dropna(subset=["mase"])
    best_idx = scores.groupby("item_id")["mase"].idxmin()
    best = scores.loc[best_idx].reset_index(drop=True)
    return best.rename(columns={
        "method": "best_method",
        "mase": "best_mase",
        "bias": "best_bias",
        "forecast_mean": "forecast_weekly_demand",
    })[["item_id", "best_method", "best_mase", "best_bias", "forecast_error_std", "forecast_weekly_demand"]]


def save(scores, summary, scores_path=FORECAST_SCORES_PATH, summary_path=FORECAST_SUMMARY_PATH):
    """Write the full method-comparison scores and the best-method summary to data/clean/ as parquet and CSV."""
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(scores_path, index=False)
    summary.to_parquet(summary_path, index=False)
    scores.to_csv(scores_path.with_suffix(".csv"), index=False)
    summary.to_csv(summary_path.with_suffix(".csv"), index=False)


def run(weekly_path=WEEKLY_DEMAND_PATH, horizon=TEST_HORIZON_WEEKS):
    """Execute the full forecast stage and return (scores, summary) DataFrames."""
    logger.info("Loading weekly demand from %s", weekly_path)
    weekly = load_weekly(weekly_path)

    logger.info("Backtesting %d methods over a %d-week holdout for each SKU",
                len(FORECAST_METHODS), horizon)
    scores = score_all_skus(weekly, horizon)

    logger.info("Selecting best method per SKU by lowest MASE")
    summary = select_best_method(scores)

    logger.info("Best-method distribution:\n%s", summary["best_method"].value_counts().to_string())

    logger.info("Writing forecast tables to %s", FORECAST_SCORES_PATH.parent)
    save(scores, summary)

    return scores, summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    run()
