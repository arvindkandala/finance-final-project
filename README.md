# Bitcoin Return Forecasting

## Summary
Implemented a random forest regression workflow to forecast next-day Bitcoin log returns using historical price and volume indicators, chronological validation, and feature importance analysis.

## Methodology
The documented experiment filters daily observations from January 2023 through November 21, 2025, constructs 19 input features, and targets the next day's log return, ln(close[t+1]/close[t]).

Feature families include moving-average crossovers, MACD, rate of change, relative strength index, Williams %R, changes in on-balance volume, and spot volume. The workflow removes incomplete rolling-window observations, trains a 100-tree random forest on the earliest 90% of observations, and evaluates the remaining 10%.

## Evaluation
The script computes root mean squared error, directional accuracy, feature importance, and predicted versus observed returns. Verified numerical results are not currently documented here.

## Repository structure
- `btc_rf_model.py`: forecasting model
- `btc_daily_raw.csv`: daily input data
- `get_btc_data_new.py`: data acquisition script
- `csv_combiner.py`: data preparation
- `data/`: additional market and on-chain datasets

## Limitations
A single chronological holdout does not establish robustness across market regimes. Compare with naive benchmarks and use rolling validation before making claims about forecasting skill. Predictive accuracy is not evidence of trading profitability.

## Technologies
Python, Polars, NumPy, scikit-learn, matplotlib.
