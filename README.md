# Service Parts Inventory & Demand Analytics Pipeline

> [!NOTE]
> **Disclaimer: This project represents my own understanding and implementation of Supply Chain Management (SCM) concepts, while utilizing agentic AI tools (Google DeepMind's Antigravity) to assist with coding, refactoring, and documentation.**

An end-to-end Python pipeline that turns raw retail sales data into
service-parts-style inventory policy: intermittent demand forecasting,
ABC-XYZ segmentation, and safety stock / reorder point / EOQ calculations,
written to a SQLite database for direct Tableau connection.

It intentionally uses the [M5 Forecasting Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy)
Walmart retail dataset as a stand-in for a real service-parts demand feed,
see **Assumptions & limitations** below for exactly which parts of the
pipeline are real data vs. modeled assumptions.

## Pipeline stages

The pipeline runs five stages in sequence (`src/pipeline.py` orchestrates
stages 1-4):

1. **`ingest.py`** — Loads the raw M5 CSVs (`sales_train_validation.csv`,
   `calendar.csv`, `sell_prices.csv`), subsets to store `CA_1` and 300 items
   sampled proportionally across departments (a naive "first 300 by item_id"
   would be 100% FOODS — see EDA notes), melts the wide daily-sales matrix
   into long format (`item_id`, `date`, `units_sold`, `unit_price`), and
   writes it to `data/raw/`.
2. **`transform.py`** — Trims each SKU's series to start at its first actual
   sale (pre-launch zero-runs aren't real demand — confirmed by null prices
   on those rows), aggregates daily to weekly per SKU, computes demand
   statistics (mean, std, coefficient of variation, intermittence ratio),
   segments SKUs into an ABC (dollar volume) x XYZ (demand variability)
   matrix, and attaches a synthetic lead time and lead-time variability by
   ABC class plus a synthetic VED criticality tag. Writes to `data/clean/`.
3. **`forecast.py`** — Chronological 12-week holdout backtest of four
   methods per SKU: Naive, Seasonal Naive, Croston, and SBA (Syntetos-Boylan
   Approximation). Both Croston and SBA are implemented from scratch —
   alternating exponential smoothing of demand size and inter-demand
   interval. Methods are scored by MASE (not MAPE — see note below) and
   bias, and the lowest-MASE method is selected per SKU.
4. **`inventory.py`** — Uses each SKU's winning forecast and forecast error
   to compute safety stock (combined demand + lead-time uncertainty formula),
   reorder point, and EOQ at a 95% target service level, plus a total cost
   (holding + ordering + stockout) curve across service levels 80%-99% per
   ABC class. Also runs a lightweight backtest simulation of the resulting
   policy against actual holdout demand to sanity-check the achieved fill
   rate against the target.
5. **`pipeline.py`** — Orchestrates all four stages with timestamped logging
   and writes the combined analytics table to `output/analytics.db` as the
   `inventory_analytics` SQLite table (plus a `cost_curve` table), ready for
   Tableau to connect to directly.

### Why MASE instead of MAPE

MAPE divides each period's error by that period's actual demand. With ~21%
of weeks at zero demand (post-launch-trim, CA_1/300-item sample), MAPE
divides by zero routinely and is undefined for intermittent series. MASE
instead scales the forecast error by the in-sample mean absolute one-step
naive error, which stays well-defined with zero-demand periods and is
comparable across SKUs at very different volume levels.

## How to run

```bash
cd service-parts-analytics
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python src/pipeline.py
```

This produces `output/analytics.db` (tables: `inventory_analytics`,
`cost_curve`), CSV exports in `output/tableau/`, and intermediate parquet
files in `data/raw/` and `data/clean/`. Each stage can also be run
standalone (e.g. `python src/forecast.py`) as long as the prior stage's
output already exists.

### Connecting Tableau

- **Tableau Public** (free desktop app) only accepts file-based data
  sources - no live database/ODBC connections. Open Tableau Public, choose
  "Text file" / "Excel" as the connector, and point it at
  `output/tableau/inventory_analytics.csv` and `output/tableau/cost_curve.csv`.
  Re-run `python src/pipeline.py` and refresh the data source in Tableau
  whenever the underlying data changes.
- **Tableau Desktop** (paid) supports live database connections via
  "Other Databases (ODBC)". This repo's setup script configured a local
  SQLite ODBC DSN (`ServicePartsAnalytics`, via Homebrew's `unixodbc` +
  `sqliteodbc`) pointing at `output/analytics.db`, so Desktop users can
  connect live instead of re-exporting CSVs after every pipeline run.

## Assumptions & limitations (read before presenting this as "real" numbers)

M5 is a retail point-of-sale dataset, not a procurement or service-parts
dataset — it has no lead times, holding costs, or criticality data. This
project layers standard inventory-theory assumptions on top of real M5
demand so the *forecasting and demand-statistics* methodology is genuine,
while the *cost and lead-time* inputs are illustrative:


| Parameter                | Value                                      | Status                                  |
| ------------------------ | ------------------------------------------ | --------------------------------------- |
| Store / item subset      | CA_1, 300 items (stratified by department) | Real M5 data                            |
| Weekly demand, price     | Aggregated from real daily M5 sales/prices | Real M5 data                            |
| ABC / XYZ classification | Computed from real demand + price          | Real M5 data                            |
| Lead time by ABC class   | A: 1wk, B: 2wk, C: 3wk                     | **Assumed** (`transform.py`)            |
| Lead time variability    | 20% CV on lead time                        | **Assumed** (`transform.py`)            |
| Criticality (VED) tag    | Random, weighted 15/35/50%                 | **Assumed, synthetic** (`transform.py`) |
| Order cost               | $50/order                                  | **Assumed** (`inventory.py`)            |
| Holding cost rate        | 20% of unit price/year                     | **Assumed** (`inventory.py`)            |
| Target service level     | 95%                                        | **Assumed default**, configurable       |
| Stockout cost            | 5x unit price per unit short               | **Assumed** (`inventory.py`)            |

All assumed constants are defined at the top of their respective module so
they can be swapped for real supplier/finance data without touching the
rest of the pipeline.

One honest empirical finding: Naive is the lowest-MASE method for a
majority of SKUs, including many Z-class (highly erratic) ones, on this
12-week holdout. Croston/SBA don't automatically win on intermittent data —
their advantage shows up more reliably over longer holdouts or when scored
by bias rather than a single short-window MASE. This is a real result from
this backtest, not a simplification.

## Project structure

```
service-parts-analytics/
  data/
    raw/            # long-format daily sales (ingest.py output)
    clean/           # weekly demand, SKU summary, forecast scores, inventory params
  src/
    ingest.py
    transform.py
    forecast.py
    inventory.py
    pipeline.py
  notebooks/
    eda.py           # exploratory analysis that informed the design decisions above
  output/
    analytics.db      # final SQLite output for Tableau
  requirements.txt
  README.md
```
