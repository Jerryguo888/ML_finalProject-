# 建立 2024 年 ESG、公司產業資訊與股價報酬資料集，並產生是否打敗 S&P 500 的分類目標。
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import yfinance as yf
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = ROOT / "data" / "raw"
INTERIM_DATA_DIR = ROOT / "data" / "interim"
PROCESSED_DATA_DIR = ROOT / "data" / "processed"

ESG_CSV = RAW_DATA_DIR / "sp500_esg_ceo_info-filtered.csv"
COMPANIES_CSV = RAW_DATA_DIR / "sp500_companies.csv"

OUTPUT_DATASET_CSV = PROCESSED_DATA_DIR / "ml_dataset_2024.csv"
OUTPUT_PRICE_DETAIL_CSV = INTERIM_DATA_DIR / "price_returns_2024_detail.csv"
YFINANCE_CACHE_DIR = ROOT / ".yfinance_cache"

START_DATE = "2024-01-01"
END_DATE = "2025-01-01"
BATCH_SIZE = 50
SLEEP_SECONDS = 2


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


def extract_close_prices(downloaded: pd.DataFrame, batch: list[str]) -> pd.DataFrame:
    if downloaded.empty:
        return pd.DataFrame()

    if isinstance(downloaded.columns, pd.MultiIndex):
        if "Close" in downloaded.columns.get_level_values(0):
            return downloaded["Close"]
        if "Adj Close" in downloaded.columns.get_level_values(0):
            return downloaded["Adj Close"]
        return pd.DataFrame()

    if "Close" in downloaded.columns:
        close = downloaded[["Close"]].copy()
        close.columns = batch[:1]
        return close
    if "Adj Close" in downloaded.columns:
        close = downloaded[["Adj Close"]].copy()
        close.columns = batch[:1]
        return close
    return pd.DataFrame()


def calculate_return(series: pd.Series) -> dict:
    series = series.dropna()
    if len(series) < 2:
        return {
            "Status": "no_price_data",
            "TradingDays": int(len(series)),
            "FirstTradeDate": None,
            "LastTradeDate": None,
            "FirstClose": None,
            "LastClose": None,
            "Return_2024": None,
        }

    first_close = float(series.iloc[0])
    last_close = float(series.iloc[-1])
    return {
        "Status": "ok",
        "TradingDays": int(len(series)),
        "FirstTradeDate": series.index[0].date().isoformat(),
        "LastTradeDate": series.index[-1].date().isoformat(),
        "FirstClose": first_close,
        "LastClose": last_close,
        "Return_2024": last_close / first_close - 1,
    }


def download_returns(symbols: list[str]) -> pd.DataFrame:
    symbol_map = {symbol: to_yahoo_symbol(symbol) for symbol in symbols}
    yahoo_symbols = list(symbol_map.values())
    rows: list[dict] = []

    for batch_start in tqdm(range(0, len(yahoo_symbols), BATCH_SIZE), desc="Prices"):
        batch = yahoo_symbols[batch_start : batch_start + BATCH_SIZE]

        try:
            raw = yf.download(
                tickers=batch,
                start=START_DATE,
                end=END_DATE,
                group_by="column",
                auto_adjust=True,
                progress=False,
                threads=False,
            )
            close_prices = extract_close_prices(raw, batch)
        except Exception as exc:
            for original_symbol, yahoo_symbol in symbol_map.items():
                if yahoo_symbol in batch:
                    rows.append(
                        {
                            "Ticker": original_symbol,
                            "YahooTicker": yahoo_symbol,
                            "Status": "failed",
                            "TradingDays": 0,
                            "FirstTradeDate": None,
                            "LastTradeDate": None,
                            "FirstClose": None,
                            "LastClose": None,
                            "Return_2024": None,
                            "Error": repr(exc),
                        }
                    )
            time.sleep(SLEEP_SECONDS)
            continue

        for original_symbol, yahoo_symbol in symbol_map.items():
            if yahoo_symbol not in batch:
                continue

            if close_prices.empty:
                series = pd.Series(dtype=float)
            elif yahoo_symbol in close_prices.columns:
                series = close_prices[yahoo_symbol]
            elif len(batch) == 1:
                series = close_prices.iloc[:, 0]
            else:
                series = pd.Series(dtype=float)

            result = calculate_return(series)
            result.update(
                {
                    "Ticker": original_symbol,
                    "YahooTicker": yahoo_symbol,
                    "Error": None,
                }
            )
            rows.append(result)

        time.sleep(SLEEP_SECONDS)

    return pd.DataFrame(rows)


def build_dataset() -> pd.DataFrame:
    YFINANCE_CACHE_DIR.mkdir(exist_ok=True)
    yf.cache.set_cache_location(str(YFINANCE_CACHE_DIR.resolve()))

    esg = pd.read_csv(ESG_CSV)
    companies = pd.read_csv(COMPANIES_CSV)

    esg["Ticker"] = esg["Ticker"].astype(str).str.strip()
    companies["symbol"] = companies["symbol"].astype(str).str.strip()

    companies = companies.rename(
        columns={
            "symbol": "Ticker",
            "company": "Company",
            "sector": "Sector",
            "sub_industry": "SubIndustry",
            "headquarters": "Headquarters",
            "date_added": "DateAdded",
            "founded": "Founded",
        }
    )

    esg["ESG Score Date"] = pd.to_datetime(
        esg["ESG Score Date"], errors="coerce", format="%m/%d/%Y"
    )

    numeric_columns = [
        "ESG Score",
        "Governance Score",
        "Environment Score",
        "Social Score",
        "Year",
    ]
    for column in numeric_columns:
        esg[column] = pd.to_numeric(esg[column], errors="coerce")

    tickers = esg["Ticker"].dropna().drop_duplicates().sort_values().tolist()
    print(f"Loaded {len(tickers)} ESG tickers from {ESG_CSV}")
    print(f"Downloading 2024 returns from {START_DATE} to {END_DATE}")

    stock_returns = download_returns(tickers)
    sp500_return = download_returns(["^GSPC"])

    ok_sp500 = sp500_return[sp500_return["Status"] == "ok"]
    if ok_sp500.empty:
        raise RuntimeError("Could not download ^GSPC benchmark return.")

    benchmark_return = float(ok_sp500.iloc[0]["Return_2024"])
    print(f"S&P 500 (^GSPC) 2024 return: {benchmark_return:.4%}")

    dataset = (
        esg.merge(companies, on="Ticker", how="left")
        .merge(stock_returns, on="Ticker", how="left")
    )

    dataset["SP500_Return_2024"] = benchmark_return
    dataset["Beat_SP500_2024"] = (
        dataset["Return_2024"] > dataset["SP500_Return_2024"]
    ).astype("Int64")
    dataset.loc[dataset["Return_2024"].isna(), "Beat_SP500_2024"] = pd.NA

    preferred_columns = [
        "Ticker",
        "Company",
        "Sector",
        "SubIndustry",
        "DateAdded",
        "Founded",
        "ESG Score",
        "Governance Score",
        "Environment Score",
        "Social Score",
        "ESG Score Date",
        "ESG Status",
        "CEO Gender",
        "Year",
        "YahooTicker",
        "Status",
        "TradingDays",
        "FirstTradeDate",
        "LastTradeDate",
        "FirstClose",
        "LastClose",
        "Return_2024",
        "SP500_Return_2024",
        "Beat_SP500_2024",
    ]
    dataset = dataset[[column for column in preferred_columns if column in dataset.columns]]

    detail_path = save_csv_with_fallback(stock_returns, OUTPUT_PRICE_DETAIL_CSV)
    dataset_path = save_csv_with_fallback(dataset, OUTPUT_DATASET_CSV)

    print("\nPrice download summary")
    print(stock_returns.groupby("Status").size().reset_index(name="Count").to_string(index=False))

    print("\nDataset target distribution")
    print(
        dataset["Beat_SP500_2024"]
        .value_counts(dropna=False)
        .rename_axis("Beat_SP500_2024")
        .reset_index(name="Count")
        .to_string(index=False)
    )

    print(f"\nSaved price detail to: {detail_path}")
    print(f"Saved ML dataset to: {dataset_path}")

    return dataset


if __name__ == "__main__":
    build_dataset()
