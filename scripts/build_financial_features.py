# 從 Yahoo Finance 擷取 2024 公司財務特徵，並合併到既有 ESG 股價資料集做延伸實驗。
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import yfinance as yf
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DATA_DIR = ROOT / "data" / "processed"

INPUT_DATASET_CSV = PROCESSED_DATA_DIR / "ml_dataset_2024.csv"
OUTPUT_FINANCIAL_CSV = PROCESSED_DATA_DIR / "financial_features.csv"
OUTPUT_MERGED_CSV = PROCESSED_DATA_DIR / "ml_dataset_2024_with_financials.csv"
YFINANCE_CACHE_DIR = ROOT / ".yfinance_cache"

SLEEP_SECONDS = 0.5


FINANCIAL_FIELDS = [
    "marketCap",
    "enterpriseValue",
    "trailingPE",
    "forwardPE",
    "priceToBook",
    "profitMargins",
    "operatingMargins",
    "grossMargins",
    "returnOnEquity",
    "returnOnAssets",
    "debtToEquity",
    "currentRatio",
    "quickRatio",
    "revenueGrowth",
    "earningsGrowth",
    "totalRevenue",
    "revenuePerShare",
    "ebitda",
    "netIncomeToCommon",
    "freeCashflow",
    "operatingCashflow",
    "totalCash",
    "totalDebt",
    "bookValue",
    "beta",
    "dividendYield",
    "payoutRatio",
    "heldPercentInstitutions",
]

# Yahoo裡面的Ticker是用-來表示的，例如BRK.B會變成BRK-B
def to_yahoo_symbol(symbol: str) -> str:
    return str(symbol).strip().replace(".", "-") 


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


def fetch_financial_features(tickers: list[str]) -> pd.DataFrame:
    rows: list[dict] = []

    for ticker in tqdm(tickers, desc="Financials"):
        yahoo_ticker = to_yahoo_symbol(ticker)
        row = {
            "Ticker": ticker,
            "YahooTicker": yahoo_ticker,
            "FinancialStatus": "ok",
            "FinancialError": None,
        }

        try:
            info = yf.Ticker(yahoo_ticker).info
            for field in FINANCIAL_FIELDS:
                row[field] = info.get(field)
        except Exception as exc:
            row["FinancialStatus"] = "failed"
            row["FinancialError"] = repr(exc)
            for field in FINANCIAL_FIELDS:
                row[field] = None

        rows.append(row)
        time.sleep(SLEEP_SECONDS)

    return pd.DataFrame(rows)


def build_financial_dataset() -> pd.DataFrame:
    YFINANCE_CACHE_DIR.mkdir(exist_ok=True)
    yf.cache.set_cache_location(str(YFINANCE_CACHE_DIR.resolve()))

    dataset = pd.read_csv(INPUT_DATASET_CSV)
    usable = dataset[dataset["Status"] == "ok"].copy()
    tickers = usable["Ticker"].dropna().drop_duplicates().sort_values().tolist()

    print(f"Loaded {len(dataset)} rows from {INPUT_DATASET_CSV}")
    print(f"Fetching financial features for {len(tickers)} tickers with valid stock returns")

    financials = fetch_financial_features(tickers)

    numeric_fields = [field for field in FINANCIAL_FIELDS if field in financials.columns]
    for field in numeric_fields:
        financials[field] = pd.to_numeric(financials[field], errors="coerce")

    merged = dataset.merge(
        financials.drop(columns=["YahooTicker"], errors="ignore"),
        on="Ticker",
        how="left",
    )

    financial_path = save_csv_with_fallback(financials, OUTPUT_FINANCIAL_CSV)
    merged_path = save_csv_with_fallback(merged, OUTPUT_MERGED_CSV)

    print("\nFinancial fetch summary")
    print(financials.groupby("FinancialStatus").size().reset_index(name="Count").to_string(index=False))

    missing_summary = (
        financials[numeric_fields]
        .isna()
        .mean()
        .sort_values(ascending=False)
        .reset_index()
    )
    missing_summary.columns = ["Feature", "MissingRate"]
    print("\nTop missing financial features")
    print(missing_summary.head(12).to_string(index=False))

    print(f"\nSaved financial features to: {financial_path}")
    print(f"Saved merged dataset to: {merged_path}")

    return merged


if __name__ == "__main__":
    build_financial_dataset()
