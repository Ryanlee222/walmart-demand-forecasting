# Walmart M5 Demand Intelligence — DAMG 7250

Academic local implementation: all 10 stores and 30,490 series; 59,181,090 daily observations after unpivoting official evaluation data. No restricted dataset is included. The application is not a production Walmart system and does not place orders.

## Run in PowerShell from the project directory

1. Download the official dataset after accepting the competition rules: https://www.kaggle.com/competitions/m5-forecasting-accuracy/data
2. Extract `sales_train_evaluation.csv`, `calendar.csv`, and `sell_prices.csv` into `data/raw`. Do not use `sales_train_validation.csv` in addition to evaluation; their histories overlap.
3. Run the following commands in order. The explicit virtual environment executable avoids activation policy issues.

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import duckdb,pandas,numpy,pyarrow,lightgbm,streamlit,plotly; print('Imports OK')"
.\.venv\Scripts\python.exe data_pipeline.py
.\.venv\Scripts\python.exe forecasting.py
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Open http://localhost:8501 if the browser does not open. Allow each command to finish before starting the next. The full pipeline can require several GB of free disk space and significant CPU time. Close Streamlit before rebuilding the database or rerunning training. The data pipeline publishes a new DuckDB file only after validation succeeds; previous Parquet runs remain on disk. Keep them for recovery or remove only obsolete runs after verifying backups; never delete the current run referenced by the database.

## Pipeline and data lineage
- Raw files unchanged; SHA-256 source manifest; strict key and row-count reconciliation.
- Paired unnest turns wide daily sales into daily observations; calendar join by day; price join by store/item/calendar price week. Missing price is retained as NULL, not zero. Zero sales is valid and does not prove a stockout.
- Daily per-store compressed Parquet plus DuckDB analytical tables. Weekly totals use Monday-start calendar weeks; retain partial weeks in historical reporting but exclude them from training and evaluation. `daily_sales` view points to the Parquet files' local absolute path; rebuild if project is moved.
- Pooled LightGBM Poisson regression, lagged sales and prices, rolling means, week of year, store/SKU/category identifiers. Last four complete weeks are a fixed-origin holdout. Recursive predictions never consume actual held-out outcomes; baseline is the mean of four weeks immediately before the origin. Refit at latest complete historical week and produce four additional weekly predictions. The last partial historical week is excluded from the origin, so the first projected week may overlap its first few observed days; this is a complete-week forecasting design, not a prediction of present-day sales.
- MAE/WAPE/bias calculated at store/SKU/week level. WAPE/bias undefined for zero actual volume. Revenue estimated only where M5 selling prices are present. Model forecasts observed unit sales as a proxy for demand; unmet demand cannot be identified from M5 alone.
- Operational assumptions are entered manually in the local scenario page, not inferred as actual Walmart inventory, labor, or cost data. Saved decisions are local simulations only. No actual enterprise feeds or order automation.

## Governance and acceptance checklist
- [ ] Successful import check and pipeline; validate 59,181,090 observations, 10 stores, 3,049 products and unit reconciliation in Governance.
- [ ] Training runs to completion and produces both backtest and future predictions (30,490 × 4 each).
- [ ] Verify holdout metrics and compare against baseline, including negative findings.
- [ ] Test dashboard store/category/SKU filters, chart values, and scenario calculations; save one scenario decision and confirm record.
- [ ] Capture actual screenshots and timings for final deck; never claim hypothetical SLOs are measured.
- [ ] Maintain raw data privately; no public repository with raw/processed data, database, models or exports; share code only, subject to license and school requirements.

Proposed production controls not implemented: enterprise IAM, encryption at rest, central notifications, automated daily scheduling, backup restoration testing, production availability monitoring, live POS/inventory/payroll feeds. The local application includes localhost restriction, source classification, data validation, local run logs and SQL timing. No claims of 99.5% availability or two-hour RTO compliance.

If training is too slow, use `python forecasting.py --train-weeks 26 --trees 80` (still trains across all store/SKU series using a shorter window). Report this choice accurately. Do not delete any historical source rows to accelerate training.
