import logging

import pandas as pd
import yfinance as yf

from core.config import config

logger = logging.getLogger(__name__)

ASSETS = {
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDCHF": "USDCHF=X",
}


def expected_csv_paths() -> dict[str, str]:
    return {
        "EUR": str(config.csv_dir / "eurusd_m5.csv"),
        "GBP": str(config.csv_dir / "gbpusd_m5.csv"),
        "CHF": str(config.csv_dir / "usdchf_m5.csv"),
    }


def download_all_data() -> dict[str, int]:
    """
    Downloads 60 days of 5-minute FX candles from Yahoo Finance, merges them with
    any previously accumulated CSV (allowing history > 60 days over time), and
    writes atomically via a temporary file. Returns {asset_name: total_candles}.
    """
    config.csv_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, int] = {}

    for name, ticker in ASSETS.items():
        try:
            data = yf.download(
                ticker,
                interval="5m",
                period="60d",
                progress=False,
                auto_adjust=True,
            )
            if data is None or data.empty:
                raise ValueError(f"Yahoo Finance returned empty data for {ticker}")

            data = data.reset_index()
            data.columns = [
                col[0].lower() if isinstance(col, tuple) else str(col).lower()
                for col in data.columns
            ]
            if "datetime" in data.columns:
                data = data.rename(columns={"datetime": "time"})
            elif "index" in data.columns:
                data = data.rename(columns={"index": "time"})

            required = ["time", "open", "high", "low", "close"]
            missing = [c for c in required if c not in data.columns]
            if missing:
                raise ValueError(f"Missing columns in {ticker} data: {missing}")

            new_df = data[required].copy()
            new_df["time"] = pd.to_datetime(new_df["time"], utc=True)
            new_df = new_df.dropna(subset=required)
            if new_df.empty:
                raise ValueError(f"No valid candles remained after cleaning {ticker}")

            filepath = config.csv_dir / f"{name.lower()}_m5.csv"
            if filepath.exists():
                try:
                    old_df = pd.read_csv(filepath)
                    old_df["time"] = pd.to_datetime(old_df["time"], utc=True)
                    combined = pd.concat([old_df[required], new_df], ignore_index=True)
                except Exception as exc:
                    logger.warning(
                        "Could not read existing %s (%s); rewriting from fresh download",
                        filepath.name,
                        exc,
                    )
                    combined = new_df
            else:
                combined = new_df

            combined = (
                combined.drop_duplicates(subset=["time"], keep="last")
                .sort_values("time")
                .reset_index(drop=True)
            )

            tmp_path = filepath.with_suffix(".csv.tmp")
            combined.to_csv(tmp_path, index=False)
            tmp_path.replace(filepath)

            summary[name] = len(combined)
            logger.info("Updated %s: %d candles", filepath.name, len(combined))
        except Exception as exc:
            logger.error("Failed to download quotes for %s (%s): %s: %s", name, ticker, type(exc).__name__, exc)
            raise

    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    result = download_all_data()
    print("Market data updated:", result)
