# Amazon supplementary dataset — backend preparation

Run from the existing `walmart-demand-forecasting` project root with the existing `.venv` active. Extract the ZIP directly into that root. This update contains only new Amazon scripts; it does not replace `app.py`, `common.py`, the Walmart database, models or dataset. Stop Streamlit before processing.

```powershell
python amazon_pipeline.py
python amazon_forecasting.py
python verify_amazon.py
```

Expected input: `data/amazon/raw/amazon-purchases.csv`. The verification script checks the exact profiling results supplied for this snapshot. Files created: `database/amazon.duckdb`, `logs/amazon/`, `models/amazon/`. Do not distribute raw purchase histories or derived individual records. Participant identifiers are not imported; analyses describe the research sample, not Amazon-wide sales. Treat source data in accordance with its use terms.

## Data processing
- Use records dated 2018-01-01 to 2022-12-31 with valid nonblank product IDs and positive integer quantity. Invalid prices become unknown and do not remove otherwise valid unit observations. Missing region/category retained as Unknown/Unclassified.
- Raw source file remains unchanged. No deduplication without an order-line identifier: identical-looking records may be legitimate separate purchases. Product titles and category labels may vary; the product dimension retains counts and selects the most common nonblank value, breaking ties alphabetically. Original labels remain in the cleaned transaction table. No Walmart/Amazon ID matching.
- Calendar: U.S. Thanksgiving, Black Friday, Cyber Monday, Christmas, New Year's Day, Valentine's Day, Independence Day, Halloween; dates are calculated independently, not inferred from purchase spikes.

## Forecast evaluation
- Eligibility uses the 52 weeks ending 2022-11-20, before the holdout. Weekly named-product screening requires >=50 purchase records, >=20 active weeks, recent records in the preceding 8 weeks. Daily requires >=100 rows, >=26 active weeks, >=60 active days. Conservative digital/gift keyword screening excludes matching product titles/categories from product forecasts (not from sales analysis); it is not verified product-type classification.
- Category forecasts require >=1,000 purchase records and >=180 observed days in the screening year. Unclassified category excluded from forecasts but kept in descriptive totals.
- Daily holdout: 2022-11-21 through 2022-12-25 (35 days), covering Thanksgiving, Black Friday, Cyber Monday and Christmas. Weekly holdout: five Monday-start weeks 2022-11-21 through 2022-12-19 (last day 2022-12-25). Cohorts frozen using pre-holdout information. No future actual purchases fed into recursive predictions. No purchase recorded after the first observed purchase is represented as zero observed sample purchases, not zero retailer demand or proof of availability. Before first purchase, history is unknown.
- LightGBM pooled Poisson models trained separately for category/product and daily/weekly. Lagged units, trailing averages and calendar-event distances, no future price information. Daily baseline is mean of corresponding weekday over the prior four weeks; weekly baseline is mean of prior four weeks. Compare WAPE (weighted absolute percentage error) on the same held-out records. Model improvement is not guaranteed.
- Daily final forecasts: 2023-01-01 through 2023-01-28 after full available daily history. Weekly final forecasts: 2022-12-26 through 2023-01-16 (Monday starts), as of last complete week ending 2022-12-25; the partial observed week 12/26–12/31 is deliberately omitted from weekly training. Neither is a forecast of today's retail activity.

## Validation and next step
Python syntax and normalization/event-feature/model smoke tests use synthetic data. The real data file and DuckDB execution environment are on the user's computer; SQL and end-to-end runs remain to be validated there. The existing dashboard is not changed by this backend package. After successful runs, integrate the new database and model tables into the existing dark interface and add date/event filters to Sales Analysis. Keep forecast coverage explicit; historical descriptive analysis can use all valid records.
