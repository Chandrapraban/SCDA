"""
Stage 5: Pipeline orchestrator.

Runs ingest -> transform -> forecast -> inventory in sequence and writes the
final combined analytics table to output/analytics.db as the
`inventory_analytics` SQLite table, plus the `cost_curve` table (service
level vs. cost per ABC class) produced as a side effect of the inventory
stage. Also exports both tables as CSVs to output/tableau/, since Tableau
Public (unlike Tableau Desktop) only accepts file-based data sources -
no live database/ODBC connections - so the CSVs, not the .db file, are
what you actually connect Tableau Public to.
"""

import logging
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ingest
import transform
import forecast
import inventory

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"
OUTPUT_DB_PATH = OUTPUT_DIR / "analytics.db"
TABLEAU_EXPORT_DIR = OUTPUT_DIR / "tableau"
ANALYTICS_TABLE_NAME = "inventory_analytics"
COST_CURVE_TABLE_NAME = "cost_curve"

logger = logging.getLogger(__name__)


def _run_stage(name, stage_fn, *args, **kwargs):
    """Run one pipeline stage with a start/finish log line and elapsed time, and return its result."""
    logger.info("=== Stage start: %s ===", name)
    start = time.time()
    result = stage_fn(*args, **kwargs)
    elapsed = time.time() - start
    logger.info("=== Stage complete: %s (%.2fs) ===", name, elapsed)
    return result


def write_to_sqlite(analytics_df, cost_curve_df, db_path=OUTPUT_DB_PATH):
    """Write the combined analytics table and cost curve table to a SQLite database."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        analytics_df.to_sql(ANALYTICS_TABLE_NAME, conn, if_exists="replace", index=False)
        cost_curve_df.to_sql(COST_CURVE_TABLE_NAME, conn, if_exists="replace", index=False)


def write_tableau_csv_exports(analytics_df, cost_curve_df, export_dir=TABLEAU_EXPORT_DIR):
    """Export both tables as CSVs for Tableau Public, which only accepts file-based data
    sources (no live database/ODBC connections, unlike Tableau Desktop)."""
    export_dir.mkdir(parents=True, exist_ok=True)
    analytics_df.to_csv(export_dir / f"{ANALYTICS_TABLE_NAME}.csv", index=False)
    cost_curve_df.to_csv(export_dir / f"{COST_CURVE_TABLE_NAME}.csv", index=False)


def run():
    """Run the full ingest -> transform -> forecast -> inventory pipeline end to end."""
    pipeline_start = time.time()
    logger.info("Pipeline run starting")

    _run_stage("ingest", ingest.run)
    _run_stage("transform", transform.run)
    _run_stage("forecast", forecast.run)
    analytics_df, cost_curve_df = _run_stage("inventory", inventory.run)

    logger.info("Writing combined analytics table (%d rows) to %s", len(analytics_df), OUTPUT_DB_PATH)
    write_to_sqlite(analytics_df, cost_curve_df)

    logger.info("Exporting CSVs for Tableau Public to %s", TABLEAU_EXPORT_DIR)
    write_tableau_csv_exports(analytics_df, cost_curve_df)

    total_elapsed = time.time() - pipeline_start
    logger.info("Pipeline run complete in %.2fs", total_elapsed)
    return analytics_df, cost_curve_df


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    run()
