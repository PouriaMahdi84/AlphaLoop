import pandas as pd
import numba as np

def compute_rsi(series, period=14):
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / (loss + 1e-8)
    return 100 - (100 / (1 + rs))

def get_data(path="AAPL.csv"):
    df = pd.read_csv(path, parse_dates=["Date"])
    df.sort_values("Date", inplace=True)
    df["Close"]  = pd.to_numeric(df["Close"],  errors="coerce")
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce")
    df["SMA_10"] = df["Close"].rolling(10).mean()
    df["SMA_50"] = df["Close"].rolling(50).mean()
    df["RSI"]    = compute_rsi(df["Close"])
    df["Return"] = df["Close"].pct_change()
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df[["Close","Volume","SMA_10","SMA_50","RSI","Return"]].copy()