# finance-final-project
import polars as pl
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, accuracy_score
import matplotlib.pyplot as plt

def calculate_rsi_simple(series, period=14):
    """
    Calculates RSI using Simple Moving Average as defined in the paper.
    Standard RSI typically uses Wilder's Smoothing (EMA), but the paper 
    specifies 'simple mn_t of the up/down movements'.
    """
    delta = series.diff()
    
    # Separate gains and losses
    gains = delta.clip(lower_bound=0)
    losses = delta.clip(upper_bound=0).abs()
    
    # Calculate Simple Moving Averages
    avg_gain = gains.rolling_mean(window_size=period)
    avg_loss = losses.rolling_mean(window_size=period)
    
    # Calculate RS and RSI
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def main():
    # ---------------------------------------------------------
    # 1. Load and Preprocess Data
    # ---------------------------------------------------------
    print("Loading data...")
    df = pl.read_csv("btc_daily_raw.csv")
    
    # Convert date and sort
    df = df.with_columns(pl.col("date").str.to_date())
    df = df.sort("date")
    
    # Filter for specified date range
    start_date = "2023-01-01"
    end_date = "2025-11-21"
    df = df.filter((pl.col("date") >= pl.lit(start_date).str.to_date()) & 
                   (pl.col("date") <= pl.lit(end_date).str.to_date()))

    print(f"Data range: {df['date'].min()} to {df['date'].max()} ({len(df)} rows)")

    # ---------------------------------------------------------
    # 2. Feature Engineering (Constructing the 22 Indicators)
    # ---------------------------------------------------------
    print("Constructing indicators...")
    
    # Helper expressions for rolling calculations
    close = pl.col("Close")
    
    # A. Moving Average Crossovers: MA(n1, n2) = SMA(n1) - SMA(n2)
    # Note: SMA(1) is just the Close price itself.
    df = df.with_columns([
        (close - close.rolling_mean(50)).alias("MA_1_50"),
        (close - close.rolling_mean(150)).alias("MA_1_150"),
        (close - close.rolling_mean(200)).alias("MA_1_200"),
        (close.rolling_mean(2) - close.rolling_mean(200)).alias("MA_2_200"),
        (close.rolling_mean(5) - close.rolling_mean(200)).alias("MA_5_200"),
    ])

    # B. MACD2 (12, 26, 9) - The difference between MACD and Signal
    # Polars doesn't have built-in EMA, so we calculate using ewm_mean
    # MACD = EMA(12) - EMA(26)
    macd_line = close.ewm_mean(span=12, adjust=False) - close.ewm_mean(span=26, adjust=False)
    signal_line = macd_line.ewm_mean(span=9, adjust=False)
    
    df = df.with_columns((macd_line - signal_line).alias("MACD2_12_26_9"))

    # C. Rate of Change: ROC(n)
    for n in [10, 50, 200]:
        # ROC = (Price_t - Price_t-n) / Price_t-n
        roc_expr = (close - close.shift(n)) / close.shift(n)
        df = df.with_columns(roc_expr.alias(f"ROC_{n}"))

    # D. RSI (Simple Moving Average method): RSI(14, 20, 50)
    # We use the custom function defined above, applying it within the DataFrame
    # Note: Polars map_batches allows passing the series to python function, 
    # but for performance we keep it lazy if possible. However, rolling_mean 
    # handles the windowing, so we can just compute columns sequentially.
    # To keep it clean in Polars, we'll calculate columns directly.
    delta = df["Close"].diff()
    gains = delta.clip(lower_bound=0)
    losses = delta.clip(upper_bound=0).abs()
    
    for n in [14, 20, 50]:
        avg_gain = gains.rolling_mean(n)
        avg_loss = losses.rolling_mean(n)
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        df = df.with_columns(rsi.alias(f"RSI_{n}"))

    # E. Williams %R: WLPR(14, 20, 50)
    # Formula from paper: [(Max - Close) / (Max - Min)] * 100
    for n in [14, 20, 50]:
        roll_max = close.rolling_max(n)
        roll_min = close.rolling_min(n)
        wlpr = ((roll_max - close) / (roll_max - roll_min)) * 100
        df = df.with_columns(wlpr.alias(f"WLPR_{n}"))

    # F. On-Balance Volume (OBV) and OBV Changes
    # 1. Calculate direction multiplier (+1 if Close > Prev, -1 if <, 0 if =)
    change = df["Close"].diff()
    direction = pl.when(change > 0).then(1).when(change < 0).then(-1).otherwise(0)
    
    # 2. Calculate OBV cumulative
    obv_val = (direction * df["Volume"]).cum_sum()
    
    # 3. Add OBV changes (OBV_t - OBV_t-n)
    df = df.with_columns([
        (obv_val - obv_val.shift(20)).alias("OBV_20"),
        (obv_val - obv_val.shift(50)).alias("OBV_50"),
        (obv_val - obv_val.shift(100)).alias("OBV_100")
    ])

    # G. Global Spot Volume (Raw)
    df = df.with_columns(pl.col("Volume").alias("Global_Volume_USD"))

    # ---------------------------------------------------------
    # 3. Construct Target Variable
    # ---------------------------------------------------------
    # Target: Next day's log return = ln(Close_t+1 / Close_t)
    # We shift 'Close' BACKWARDS by 1 to get t+1 at row t
    next_close = close.shift(-1)
    df = df.with_columns(
        (np.log(next_close / close)).alias("Target_Next_Return")
    )

    # ---------------------------------------------------------
    # 4. Clean and Split Data
    # ---------------------------------------------------------
    # Drop rows with NaNs (caused by the largest rolling window, 200 days)
    # and the last row (which has no target)
    df_clean = df.drop_nulls()

    print(f"Data after dropping NaNs: {len(df_clean)} rows")

    # Define Feature Columns (22 base indicators)
    feature_cols = [
        "MA_1_50", "MA_1_150", "MA_1_200", "MA_2_200", "MA_5_200",
        "MACD2_12_26_9",
        "ROC_10", "ROC_50", "ROC_200",
        "RSI_14", "RSI_20", "RSI_50",
        "WLPR_14", "WLPR_20", "WLPR_50",
        "OBV_20", "OBV_50", "OBV_100",
        "Global_Volume_USD"
    ]

    # Convert to numpy for sklearn
    X = df_clean.select(feature_cols).to_numpy()
    y = df_clean.select("Target_Next_Return").to_numpy().ravel()
    dates = df_clean.select("date").to_series().to_list()

    # Time-series Split (First 90% train, Last 10% test)
    split_idx = int(len(X) * 0.90)
    
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    test_dates = dates[split_idx:]

    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")

    # ---------------------------------------------------------
    # 5. Train Random Forest Model
    # ---------------------------------------------------------
    # Parameters from paper: 100 trees, max_features=log2(k)+1
    # Note: sklearn 'log2' does log2(n_features). The paper mentions using log2(k)+1. 
    # 'log2' is the closest standard equivalent in sklearn.
    rf = RandomForestRegressor(
        n_estimators=100, 
        max_features="log2", 
        random_state=42,
        n_jobs=-1
    )
    
    print("Training Random Forest...")
    rf.fit(X_train, y_train)

    # ---------------------------------------------------------
    # 6. Evaluation
    # ---------------------------------------------------------
    predictions = rf.predict(X_test)
    
    # Calculate RMSE
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    
    # Calculate Directional Accuracy (Sign)
    # Correct if sign of prediction matches sign of actual
    pred_signs = np.sign(predictions)
    actual_signs = np.sign(y_test)
    accuracy = accuracy_score(actual_signs, pred_signs)

    print("\n--- Model Results ---")
    print(f"Root Mean Squared Error (RMSE): {rmse:.6f}")
    print(f"Directional Accuracy: {accuracy:.2%}")

    # Feature Importance
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]

    print("\n--- Top 10 Important Features ---")
    for f in range(10):
        print(f"{f+1}. {feature_cols[indices[f]]}: {importances[indices[f]]:.4f}")

    # Optional: Plot Prediction vs Actual (First 50 test days)
    plt.figure(figsize=(12, 6))
    plt.plot(test_dates, y_test, label="Actual Return", alpha=0.6)
    plt.plot(test_dates, predictions, label="Predicted Return", alpha=0.8)
    plt.title("Bitcoin Return Prediction (Test Set)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

if __name__ == "__main__":
    main()
