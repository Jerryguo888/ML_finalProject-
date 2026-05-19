# 建立 2019-2022 ESG 文本分數的 panel dataset，將永續報告特徵連結到下一年度股價表現。
from __future__ import annotations # 用於支援型別註解，如 list[str] 和 dict[str, int]。

import time # 控制下載的間隔時間，怕被伺服器擋住
from pathlib import Path # 用於處理檔案路徑，讓程式在不同作業系統上更具可移植性

import pandas as pd # 用於資料處理，讀取和寫入 CSV 檔案，以及進行資料清洗和轉換
import yfinance as yf # 用於從 Yahoo Finance 下載股票價格資料，提供方便的 API 來獲取歷史價格和其他財務資訊
from tqdm import tqdm # 有下載進度條

''' 用來定義檔案的根目錄ROOT
    __file__ 是 Python 內建變數，代表目前執行的腳本檔案路徑。
    .resolve()可以取得絕對路徑，就像./src/main.py 變成 /Users/name/Project/src/main.py
    .parents[1] 代表往上兩層目錄，從 /Users/name/Project/src/main.py 變成 /Users/name/Project
    (.parents[0]是上層的目錄，就是檔案所在的資料夾)
'''
ROOT = Path(__file__).resolve().parents[1]

# 定義原始資料、處理中資料和最終資料的目錄路徑，指向不同階段的資料存放位置，方便管理和區分資料的處理狀態。
RAW_DATA_DIR = ROOT / "data" / "raw" # 原始資料目錄，存放未經處理的資料檔案
INTERIM_DATA_DIR = ROOT / "data" / "interim" # 處理中資料目錄，存放在處理過程中產生的中間檔案
PROCESSED_DATA_DIR = ROOT / "data" / "processed" # 最終資料目錄，放清洗和轉換後的最終資料集檔案，未來可以直接餵給模型訓練的資料

# 定義具體的CSV檔案路徑
PANEL_SOURCE_CSV = RAW_DATA_DIR / "preprocessed_content.csv" # Jerry的那份多年份的ESG檔案
COMPANIES_CSV = RAW_DATA_DIR / "sp500_companies.csv" # 存有S&P500公司清單，包含代碼以及產業別

OUTPUT_DATASET_CSV = PROCESSED_DATA_DIR / "panel_dataset_2019_2022.csv" # 最終輸出的訓練集檔案，ESG score, stock returns...，直接用來訓練模型。
OUTPUT_PRICE_DETAIL_CSV = INTERIM_DATA_DIR / "panel_price_returns_detail.csv" # 中間檔案，存有詳細股價計算過程的檔案，主要用來檢查以及未來debug用
YFINANCE_CACHE_DIR = ROOT / ".yfinance_cache" # 開一個隱藏的資料夾來存yfinance的快取，這樣重複下載同一支股票的資料時就會從快取讀取，節省時間和頻寬，也可以避免一直重複請求被鎖IP

# 全域設定
SOURCE_YEARS = [2019, 2020, 2021, 2022] # 大概就是定義我們要分析的"特徵年份"，例如2019會對應到2020的stock returns
BATCH_SIZE = 100 # 每一批次會下載股票的數量，分批處理比較不會導致網路問題或者被伺服器阻擋
SLEEP_SECONDS = 1 # 每次批次下載完成之後強制暫停一秒，避免瘋狂請求被伺服器reject


# 格式轉換，用於將CSV檔案中的股票代碼轉換為Yahoo Finance使用的格式。如CSV中"BRK.B"轉成"BRK-B"。
def to_yahoo_symbol(symbol: str) -> str: # 
    """ Yahoo Finance uses BRK-B, while many CSVs use BRK.B.
        str(symbol)是為了防呆，確保輸入是字串類型以避免後面出現錯誤
        strip()可以移除字串開頭和結尾的空白、換行符號(\n)或是縮排(\t)
        replace(".", "-")把字串中所有的"."改成"-"，最後return出處理好而且乾淨，又符合Yahoo規範的字串
    """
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
            "PriceStatus": "no_price_data",
            "TradingDays": int(len(series)),
            "FirstTradeDate": None,
            "LastTradeDate": None,
            "FirstClose": None,
            "LastClose": None,
            "Return_NextYear": None,
        }

    first_close = float(series.iloc[0])
    last_close = float(series.iloc[-1])
    return {
        "PriceStatus": "ok",
        "TradingDays": int(len(series)),
        "FirstTradeDate": series.index[0].date().isoformat(),
        "LastTradeDate": series.index[-1].date().isoformat(),
        "FirstClose": first_close,
        "LastClose": last_close,
        "Return_NextYear": last_close / first_close - 1,
    }


def download_returns_for_year(symbols: list[str], target_year: int) -> pd.DataFrame:
    """下載某一個 target_year 的年度報酬。

    例如 SourceYear=2019 時，我們需要預測 2020 的報酬，
    所以 target_year 會是 2020，下載區間是 2020-01-01 到 2021-01-01。
    """
    start_date = f"{target_year}-01-01"
    end_date = f"{target_year + 1}-01-01"
    symbol_map = {symbol: to_yahoo_symbol(symbol) for symbol in symbols}
    yahoo_symbols = list(symbol_map.values())
    rows: list[dict] = []

    for batch_start in tqdm(
        range(0, len(yahoo_symbols), BATCH_SIZE),
        desc=f"Prices {target_year}",
    ):
        batch = yahoo_symbols[batch_start : batch_start + BATCH_SIZE]

        try:
            raw = yf.download(
                tickers=batch,
                start=start_date,
                end=end_date,
                group_by="column",
                auto_adjust=True,
                progress=False,
                threads=False,
                timeout=20,
            )
            close_prices = extract_close_prices(raw, batch)
        except Exception as exc:
            for original_symbol, yahoo_symbol in symbol_map.items():
                if yahoo_symbol in batch:
                    rows.append(
                        {
                            "Ticker": original_symbol,
                            "YahooTicker": yahoo_symbol,
                            "TargetYear": target_year,
                            "PriceStatus": "failed",
                            "TradingDays": 0,
                            "FirstTradeDate": None,
                            "LastTradeDate": None,
                            "FirstClose": None,
                            "LastClose": None,
                            "Return_NextYear": None,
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
                    "TargetYear": target_year,
                    "Error": None,
                }
            )
            rows.append(result)

        time.sleep(SLEEP_SECONDS)

    return pd.DataFrame(rows)


def yearly_price_cache_path(target_year: int) -> Path:
    return INTERIM_DATA_DIR / f"panel_price_returns_{target_year}.csv"


def load_or_download_returns(symbols: list[str], target_year: int) -> pd.DataFrame:
    """每個 target year 都單獨存成快取檔。

    這樣如果 2020 已經下載完成，但 2021 因網路失敗，
    下次重跑時就不需要重新下載 2020。
    """
    cache_path = yearly_price_cache_path(target_year)
    if cache_path.exists():
        print(f"Using cached price detail for {target_year}: {cache_path}")
        return pd.read_csv(cache_path)

    returns = download_returns_for_year(symbols, target_year)
    save_csv_with_fallback(returns, cache_path)
    return returns


def load_panel_scores() -> pd.DataFrame:
    panel = pd.read_csv(PANEL_SOURCE_CSV)

    panel["ticker"] = panel["ticker"].astype(str).str.strip()
    panel["year"] = pd.to_numeric(panel["year"], errors="coerce")

    score_columns = ["e_score", "s_score", "g_score", "total_score"]
    for column in score_columns:
        panel[column] = pd.to_numeric(panel[column], errors="coerce")

    # 只保留目前資料量最集中的 2019-2022。
    # 這樣可以避免把零星年份硬混進模型，讓報告主軸比較乾淨。
    panel = panel[panel["year"].isin(SOURCE_YEARS)].copy()
    panel["year"] = panel["year"].astype(int)

    # 同一家公司同一年可能有多份報告或多筆文字資料。
    # 第一版先把 ESG/text 分數取平均，並保留筆數讓我們知道資料來源多不多。
    grouped = (
        panel.groupby(["ticker", "year"], as_index=False)
        .agg(
            e_score=("e_score", "mean"),
            s_score=("s_score", "mean"),
            g_score=("g_score", "mean"),
            total_score=("total_score", "mean"),
            PanelRows=("filename", "size"),
            SourceFiles=("filename", "nunique"),
        )
        .rename(columns={"ticker": "Ticker", "year": "SourceYear"})
    )
    grouped["TargetYear"] = grouped["SourceYear"] + 1
    return grouped


def load_company_info() -> pd.DataFrame:
    companies = pd.read_csv(COMPANIES_CSV)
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
    keep_columns = [
        "Ticker",
        "Company",
        "Sector",
        "SubIndustry",
        "Headquarters",
        "DateAdded",
        "Founded",
    ]
    return companies[[column for column in keep_columns if column in companies.columns]]


def build_dataset() -> pd.DataFrame:
    YFINANCE_CACHE_DIR.mkdir(exist_ok=True)
    yf.cache.set_cache_location(str(YFINANCE_CACHE_DIR.resolve()))
    INTERIM_DATA_DIR.mkdir(exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(exist_ok=True)

    panel_scores = load_panel_scores()
    companies = load_company_info()

    print(f"Loaded {len(panel_scores)} ticker-year rows from {PANEL_SOURCE_CSV}")
    print(
        f"Loaded {panel_scores['Ticker'].nunique()} unique tickers "
        "for panel return download"
    )

    yearly_returns = []
    benchmark_rows = []
    for target_year in sorted(panel_scores["TargetYear"].unique()):
        target_tickers = (
            panel_scores.loc[panel_scores["TargetYear"] == target_year, "Ticker"]
            .drop_duplicates()
            .sort_values()
            .tolist()
        )
        print(f"\nDownloading company returns for target year {target_year}")
        print(f"Need {len(target_tickers)} tickers for {target_year}")
        returns = load_or_download_returns(target_tickers, int(target_year))
        yearly_returns.append(returns)

        print(f"Downloading S&P 500 benchmark return for {target_year}")
        benchmark = download_returns_for_year(["^GSPC"], int(target_year))
        ok_benchmark = benchmark[benchmark["PriceStatus"] == "ok"]
        if ok_benchmark.empty:
            raise RuntimeError(f"Could not download ^GSPC return for {target_year}.")

        benchmark_rows.append(
            {
                "TargetYear": int(target_year),
                "SP500_Return_NextYear": float(ok_benchmark.iloc[0]["Return_NextYear"]),
            }
        )

    stock_returns = pd.concat(yearly_returns, ignore_index=True)
    benchmarks = pd.DataFrame(benchmark_rows)

    dataset = (
        panel_scores.merge(companies, on="Ticker", how="left")
        .merge(stock_returns, on=["Ticker", "TargetYear"], how="left")
        .merge(benchmarks, on="TargetYear", how="left")
    )

    dataset["Beat_SP500_NextYear"] = (
        dataset["Return_NextYear"] > dataset["SP500_Return_NextYear"]
    ).astype("Int64")
    dataset.loc[dataset["Return_NextYear"].isna(), "Beat_SP500_NextYear"] = pd.NA

    preferred_columns = [
        "Ticker",
        "Company",
        "Sector",
        "SubIndustry",
        "SourceYear",
        "TargetYear",
        "e_score",
        "s_score",
        "g_score",
        "total_score",
        "PanelRows",
        "SourceFiles",
        "YahooTicker",
        "PriceStatus",
        "TradingDays",
        "FirstTradeDate",
        "LastTradeDate",
        "FirstClose",
        "LastClose",
        "Return_NextYear",
        "SP500_Return_NextYear",
        "Beat_SP500_NextYear",
    ]
    dataset = dataset[[column for column in preferred_columns if column in dataset.columns]]

    detail_path = save_csv_with_fallback(stock_returns, OUTPUT_PRICE_DETAIL_CSV)
    dataset_path = save_csv_with_fallback(dataset, OUTPUT_DATASET_CSV)

    print("\nPanel source-year distribution")
    print(
        dataset.groupby("SourceYear")
        .size()
        .reset_index(name="Rows")
        .to_string(index=False)
    )

    print("\nPrice download summary")
    print(
        stock_returns.groupby(["TargetYear", "PriceStatus"])
        .size()
        .reset_index(name="Count")
        .to_string(index=False)
    )

    print("\nDataset target distribution")
    print(
        dataset.groupby(["TargetYear", "Beat_SP500_NextYear"], dropna=False)
        .size()
        .reset_index(name="Count")
        .to_string(index=False)
    )

    print(f"\nSaved price detail to: {detail_path}")
    print(f"Saved panel ML dataset to: {dataset_path}")

    return dataset


if __name__ == "__main__":
    build_dataset()
