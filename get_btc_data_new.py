import yfinance as yf
import pandas as pd
from pathlib import Path

ticker = "BTC-USD"
start_date = "2014-09-17"
end_date = None  # up to today

data = yf.download(ticker, start=start_date, end=end_date, interval="1d")

# 1) Drop the extra "BTC-USD" header level if present
if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

# 2) Make Date a normal column
data = data.reset_index()# 'Date' column appears
data = data.rename(columns={"Date": "date"})

# 4) Save into data/ folder
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

out_path = DATA_DIR / "btc_daily_raw.csv"
data.to_csv(out_path, index=False)
