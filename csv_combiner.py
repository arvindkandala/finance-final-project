import pandas as pd
from pathlib import Path
from functools import reduce

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

START_DATE = "2023-01-01"
END_DATE   = "2025-11-21"

def load_with_date(path: Path) -> pd.DataFrame:
    """Read a CSV and standardize its date column to 'date'."""
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    mask = (df["date"] >= START_DATE) & (df["date"] <= END_DATE)
    df = df.loc[mask].copy()
    return df

btc = load_with_date(DATA_DIR / "btc_daily_raw.csv")
active_addr = load_with_date(DATA_DIR / "daily_active_address.csv")
ex_flow = load_with_date(DATA_DIR / "daily_exchange_flow.csv")
ex_reserve = load_with_date(DATA_DIR / "daily_exchange_reserve.csv")
tx = load_with_date(DATA_DIR / "daily_transaction.csv")

dfs = [btc, active_addr, ex_flow, ex_reserve, tx]

# keep dates present in all files
combined = reduce(lambda left, right: pd.merge(left, right, on="date", how="inner"), dfs)

btc_cols = [c for c in btc.columns if c != "date"]
other_cols = [c for c in combined.columns if c not in (["date"] + btc_cols)]

combined = combined[["date"] + btc_cols + other_cols]

out_path = DATA_DIR / "btc_daily_combined.csv"
combined.to_csv(out_path, index=False)

print(f"Combined data saved to: {out_path}")
