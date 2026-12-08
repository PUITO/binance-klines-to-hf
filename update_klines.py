#!/usr/bin/env python3
"""
Daily updater for Binance Klines (3m, 5m, 15m, 30m) from data-api.binance.vision
Stores data yearly as optimized Parquet files and pushes to Hugging Face dataset.
"""

import os
import time
import requests
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from datetime import datetime, timedelta, timezone
from huggingface_hub import HfApi, create_repo
from huggingface_hub.utils import RepositoryNotFoundError
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Configuration
HF_TOKEN = os.getenv("HF_TOKEN")
HF_REPO_ID = "puito123/binance-klines-yearly"  # Change if needed
BASE_URL = "https://data-api.binance.vision/api/v3"
INTERVALS = ["3m", "5m", "15m", "30m"]  # Note: 10m is not a standard Binance interval; using 15m instead
SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
    "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "LINKUSDT", "DOTUSDT"
]  # Top pairs; extend as needed
COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"
]
DTYPES = {
    "open_time": "int64",
    "open": "float64",
    "high": "float64",
    "low": "float64",
    "close": "float64",
    "volume": "float64",
    "close_time": "int64",
    "quote_volume": "float64",
    "trades": "int64",
    "taker_buy_base": "float64",
    "taker_buy_quote": "float64",
    "ignore": "float64",
}

def get_exchange_symbols():
    """Fetch all USDT spot symbols (optional, currently using fixed list)."""
    try:
        r = requests.get(f"{BASE_URL}/exchangeInfo", timeout=30)
        r.raise_for_status()
        symbols = [
            s["symbol"] for s in r.json()["symbols"]
            if s["quoteAsset"] == "USDT" and s["status"] == "TRADING" and s["isSpotTradingAllowed"]
        ]
        return sorted(symbols)
    except Exception as e:
        logger.warning(f"Failed to fetch symbols, using default list: {e}")
        return SYMBOLS

def fetch_klines(symbol: str, interval: str, start_ms: int, end_ms: int) -> list:
    """Fetch klines with pagination, respecting rate limits."""
    all_klines = []
    current_start = start_ms
    while current_start < end_ms:
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": current_start,
            "endTime": end_ms,
            "limit": 1000,
        }
        try:
            r = requests.get(f"{BASE_URL}/klines", params=params, timeout=30)
            if r.status_code == 429:
                logger.warning("Rate limited, sleeping 60s")
                time.sleep(60)
                continue
            r.raise_for_status()
            data = r.json()
            if not data:
                break
            all_klines.extend(data)
            # Advance past last open time
            last_open = data[-1][0]
            if last_open <= current_start:
                break
            current_start = last_open + 1
            time.sleep(0.1)  # gentle rate limiting
        except Exception as e:
            logger.error(f"Error fetching {symbol} {interval}: {e}")
            break
    return all_klines

def klines_to_df(klines: list, symbol: str, interval: str) -> pd.DataFrame:
    if not klines:
        return pd.DataFrame()
    df = pd.DataFrame(klines, columns=COLUMNS)
    df["symbol"] = symbol
    df["interval"] = interval
    for col, dtype in DTYPES.items():
        df[col] = df[col].astype(dtype)
    # Drop ignore if not needed
    df = df.drop(columns=["ignore"], errors="ignore")
    return df

def get_year_range(year: int):
    start = datetime(year, 1, 1, tzinfo=timezone.utc)
    end = datetime(year + 1, 1, 1, tzinfo=timezone.utc)
    return int(start.timestamp() * 1000), int(end.timestamp() * 1000)

def update_year_data(year: int, symbols: list, intervals: list):
    """Fetch or update data for a given year and save as Parquet."""
    start_ms, end_ms = get_year_range(year)
    # For current year, limit to yesterday to avoid incomplete data
    now = datetime.now(timezone.utc)
    if year == now.year:
        end_ms = min(end_ms, int((now - timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0).timestamp() * 1000))

    all_dfs = []
    for interval in intervals:
        for symbol in symbols:
            logger.info(f"Fetching {symbol} {interval} for {year}")
            klines = fetch_klines(symbol, interval, start_ms, end_ms)
            df = klines_to_df(klines, symbol, interval)
            if not df.empty:
                all_dfs.append(df)

    if not all_dfs:
        logger.warning(f"No data for year {year}")
        return None

    df_year = pd.concat(all_dfs, ignore_index=True)
    df_year = df_year.sort_values(["symbol", "interval", "open_time"]).drop_duplicates(
        subset=["symbol", "interval", "open_time"], keep="last"
    )

    # Optimize storage: use categorical for symbol/interval
    df_year["symbol"] = df_year["symbol"].astype("category")
    df_year["interval"] = df_year["interval"].astype("category")

    out_path = f"/tmp/klines_{year}.parquet"
    # Compression: snappy is fast, zstd better compression
    table = pa.Table.from_pandas(df_year)
    pq.write_table(table, out_path, compression="zstd", use_dictionary=True)
    logger.info(f"Saved {len(df_year)} rows to {out_path} (compressed)")
    return out_path

def ensure_hf_repo():
    api = HfApi(token=HF_TOKEN)
    try:
        api.repo_info(HF_REPO_ID, repo_type="dataset")
        logger.info(f"Dataset {HF_REPO_ID} exists")
    except RepositoryNotFoundError:
        logger.info(f"Creating dataset {HF_REPO_ID}")
        create_repo(HF_REPO_ID, repo_type="dataset", token=HF_TOKEN, private=False, exist_ok=True)
        # Create a simple README
        readme = """---
license: mit
task_categories:
- time-series-forecasting
tags:
- binance
- crypto
- klines
- ohlcv
---

# Binance Klines Yearly Dataset

Daily updated klines data for major USDT pairs at intervals 3m, 5m, 15m, 30m.

Data is stored per year as optimized Parquet files: `data/{year}.parquet`

Columns: symbol, interval, open_time, open, high, low, close, volume, close_time, quote_volume, trades, taker_buy_base, taker_buy_quote

Source: https://data-api.binance.vision
"""
        api.upload_file(
            path_or_fileobj=readme.encode(),
            path_in_repo="README.md",
            repo_id=HF_REPO_ID,
            repo_type="dataset",
            commit_message="Initial README",
        )

def upload_to_hf(year: int, local_path: str):
    api = HfApi(token=HF_TOKEN)
    remote_path = f"data/{year}.parquet"
    logger.info(f"Uploading {local_path} to {HF_REPO_ID}/{remote_path}")
    api.upload_file(
        path_or_fileobj=local_path,
        path_in_repo=remote_path,
        repo_id=HF_REPO_ID,
        repo_type="dataset",
        commit_message=f"Update klines for year {year}",
    )
    logger.info("Upload complete")

def main():
    if not HF_TOKEN:
        raise ValueError("HF_TOKEN environment variable is required")

    ensure_hf_repo()
    symbols = SYMBOLS  # or get_exchange_symbols() for all
    current_year = datetime.now(timezone.utc).year

    # For daily run: update current year (and previous if near year boundary)
    years_to_update = [current_year]
    if datetime.now(timezone.utc).month == 1 and datetime.now(timezone.utc).day <= 2:
        years_to_update.append(current_year - 1)

    for year in years_to_update:
        path = update_year_data(year, symbols, INTERVALS)
        if path:
            upload_to_hf(year, path)
            os.remove(path)  # cleanup

if __name__ == "__main__":
    main()
