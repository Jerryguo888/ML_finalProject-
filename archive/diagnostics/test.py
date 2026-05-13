from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import yfinance as yf
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = ROOT / "data" / "raw"
DIAGNOSTICS_DIR = Path(__file__).resolve().parent

INPUT_CSV = RAW_DATA_DIR / "SP 500 ESG Risk Ratings.csv"
OUTPUT_DETAIL_CSV = DIAGNOSTICS_DIR / "price_fetch_test_detail.csv"
OUTPUT_SUMMARY_CSV = DIAGNOSTICS_DIR / "price_fetch_test_summary.csv"
YFINANCE_CACHE_DIR = ROOT / ".yfinance_cache"

START_DATE = "2023-01-01"
END_DATE = "2024-01-01"
BATCH_SIZE = 50
SLEEP_SECONDS = 2
MAX_SYMBOLS = 30  # Set to None to test all symbols.


def to_yahoo_symbol(symbol: str) -> str:
    """Convert common S&P 500 tickers to Yahoo Finance format."""
    return str(symbol).strip().replace(".", "-")


def get_adj_or_close(downloaded: pd.DataFrame) -> pd.DataFrame:
    if downloaded.empty:
        return pd.DataFrame()

    if isinstance(downloaded.columns, pd.MultiIndex):
        if "Adj Close" in downloaded.columns.get_level_values(0):
            return downloaded["Adj Close"]
        if "Close" in downloaded.columns.get_level_values(0):
            return downloaded["Close"]
        return pd.DataFrame()

    if "Adj Close" in downloaded.columns:
        return downloaded[["Adj Close"]]
    if "Close" in downloaded.columns:
        return downloaded[["Close"]]
    return pd.DataFrame()


def save_csv_with_fallback(df: pd.DataFrame, output_path: Path) -> Path:
    try:
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
        return output_path
    except PermissionError:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        fallback_path = output_path.with_name(
            f"{output_path.stem}_{timestamp}{output_path.suffix}"
        )
        df.to_csv(fallback_path, index=False, encoding="utf-8-sig")
        print(f"Could not write {output_path}; saved to {fallback_path} instead.")
        return fallback_path


def test_price_download(
    input_csv: Path = INPUT_CSV,
    start_date: str = START_DATE,
    end_date: str = END_DATE,
    batch_size: int = BATCH_SIZE,
    max_symbols: int | None = MAX_SYMBOLS,
) -> pd.DataFrame:
    YFINANCE_CACHE_DIR.mkdir(exist_ok=True)
    yf.cache.set_cache_location(str(YFINANCE_CACHE_DIR.resolve()))

    df = pd.read_csv(input_csv)

    if "Symbol" not in df.columns:
        raise ValueError("CSV must contain a 'Symbol' column.")

    symbols = (
        df["Symbol"]
        .dropna()
        .astype(str)
        .str.strip()
        .drop_duplicates()
        .sort_values()
        .tolist()
    )
    if max_symbols is not None:
        symbols = symbols[:max_symbols]

    symbol_map = {symbol: to_yahoo_symbol(symbol) for symbol in symbols}
    yahoo_symbols = list(symbol_map.values())

    print(f"Loaded {len(symbols)} symbols from {input_csv}")
    print(f"Testing price download from {start_date} to {end_date}")
    print("Examples:", list(symbol_map.items())[:10])

    all_results: list[dict] = []

    for batch_start in tqdm(range(0, len(yahoo_symbols), batch_size), desc="Downloading"):
        batch = yahoo_symbols[batch_start : batch_start + batch_size]

        try:
            raw = yf.download(
                tickers=batch,
                start=start_date,
                end=end_date,
                group_by="column",
                auto_adjust=False,
                progress=False,
                threads=False,
            )
            prices = get_adj_or_close(raw)
        except Exception as exc:
            for yahoo_symbol in batch:
                original_symbol = next(k for k, v in symbol_map.items() if v == yahoo_symbol)
                all_results.append(
                    {
                        "Symbol": original_symbol,
                        "YahooSymbol": yahoo_symbol,
                        "Status": "failed",
                        "Rows": 0,
                        "FirstDate": None,
                        "LastDate": None,
                        "FirstPrice": None,
                        "LastPrice": None,
                        "Return": None,
                        "Error": repr(exc),
                    }
                )
            time.sleep(SLEEP_SECONDS)
            continue

        for original_symbol, yahoo_symbol in symbol_map.items():
            if yahoo_symbol not in batch:
                continue

            if prices.empty:
                series = pd.Series(dtype=float)
            elif len(batch) == 1 and yahoo_symbol not in prices.columns:
                series = prices.iloc[:, 0].dropna()
            elif yahoo_symbol in prices.columns:
                series = prices[yahoo_symbol].dropna()
            else:
                series = pd.Series(dtype=float)

            if len(series) >= 2:
                first_price = float(series.iloc[0])
                last_price = float(series.iloc[-1])
                total_return = last_price / first_price - 1
                status = "ok"
                error = None
            else:
                first_price = None
                last_price = None
                total_return = None
                status = "no_price_data"
                error = None

            all_results.append(
                {
                    "Symbol": original_symbol,
                    "YahooSymbol": yahoo_symbol,
                    "Status": status,
                    "Rows": int(len(series)),
                    "FirstDate": series.index[0].date().isoformat() if len(series) else None,
                    "LastDate": series.index[-1].date().isoformat() if len(series) else None,
                    "FirstPrice": first_price,
                    "LastPrice": last_price,
                    "Return": total_return,
                    "Error": error,
                }
            )

        time.sleep(SLEEP_SECONDS)

    result_df = pd.DataFrame(all_results).sort_values(["Status", "Symbol"])
    detail_path = save_csv_with_fallback(result_df, OUTPUT_DETAIL_CSV)

    summary_df = (
        result_df.groupby("Status", dropna=False)
        .size()
        .reset_index(name="Count")
        .sort_values("Status")
    )
    summary_path = save_csv_with_fallback(summary_df, OUTPUT_SUMMARY_CSV)

    print("\nSummary")
    print(summary_df.to_string(index=False))
    print(f"\nDetail saved to: {detail_path}")
    print(f"Summary saved to: {summary_path}")

    failures = result_df[result_df["Status"] != "ok"]
    if not failures.empty:
        print("\nFirst failed symbols")
        print(failures.head(20).to_string(index=False))

    return result_df


if __name__ == "__main__":
    test_price_download()
