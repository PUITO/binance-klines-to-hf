# Binance Klines Daily Updater to Hugging Face

This repository runs a GitHub Action daily to fetch kline data from Binance's public market data API (`https://data-api.binance.vision`) for intervals **3m, 5m, 15m, 30m** (note: 10m is not a supported Binance interval) for major USDT pairs.

Data is organized **by year** as highly compressed Parquet files and uploaded to the Hugging Face dataset: `puito123/binance-klines-yearly`.

## Setup

1. In this GitHub repo, go to **Settings → Secrets and variables → Actions** and add a secret named `HF_TOKEN` with your Hugging Face access token.

2. The workflow is already configured to run daily at 02:00 UTC.

3. You can also trigger it manually via the Actions tab.

## Dataset structure on Hugging Face

```
data/
  2023.parquet
  2024.parquet
  2025.parquet
  ...
```

Each file contains columns: `symbol`, `interval`, `open_time`, `open`, `high`, `low`, `close`, `volume`, `close_time`, `quote_volume`, `trades`, `taker_buy_base`, `taker_buy_quote`.

Storage is optimized with Zstd compression and categorical encoding for symbol/interval.

## Notes

- Only complete previous-day data is fetched for the current year.
- Rate limits are respected with gentle delays.
- Initial historical years can be backfilled by running the script locally with modified year range (or extend the code).

Source: Binance public data API.
