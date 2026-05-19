# 整合 2024 baseline、ESG/text panel 與 Kaggle 基本面資料，建立最終公司層級訓練資料集。
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = ROOT / "data" / "raw"
PROCESSED_DATA_DIR = ROOT / "data" / "processed"

BASE_2024_CSV = PROCESSED_DATA_DIR / "ml_dataset_2024.csv"
PANEL_CSV = PROCESSED_DATA_DIR / "panel_dataset_2019_2022.csv"
KAGGLE_SNAPSHOT_CSV = RAW_DATA_DIR / "snp500_companies_description.csv"

OUTPUT_CSV = PROCESSED_DATA_DIR / "ultimate_dataset_2024.csv"
SUMMARY_CSV = PROCESSED_DATA_DIR / "ultimate_dataset_2024_summary.csv"

TARGET_COLUMN = "Beat_SP500_2024"
SCORE_COLUMNS = ["e_score", "s_score", "g_score", "total_score"]


def save_csv_with_fallback(df: pd.DataFrame, output_path: Path) -> Path:
    try:
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
        return output_path
    except PermissionError:
        fallback_path = output_path.with_name(f"{output_path.stem}_new{output_path.suffix}")
        df.to_csv(fallback_path, index=False, encoding="utf-8-sig")
        print(f"Could not write {output_path}; saved to {fallback_path} instead.")
        return fallback_path


def clean_column_name(column: str) -> str:
    text = str(column).replace("<br><br>", " ").replace("BMO = Before Market Open", "")
    text = text.replace("AMC = After Market Close", "")
    text = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")
    text = re.sub(r"_+", "_", text)
    return text


def parse_numeric_value(value: object) -> float:
    if pd.isna(value):
        return np.nan

    text = str(value).strip().replace(",", "")
    if text in {"", "-", "nan", "NaN", "None"}:
        return np.nan

    multiplier = 1.0
    if text[-1:] in {"T", "B", "M", "K"}:
        suffix = text[-1]
        text = text[:-1]
        multiplier = {
            "T": 1_000_000_000_000.0,
            "B": 1_000_000_000.0,
            "M": 1_000_000.0,
            "K": 1_000.0,
        }[suffix]

    text = text.replace("%", "")
    try:
        return float(text) * multiplier
    except ValueError:
        match = re.search(r"-?\d+(?:\.\d+)?", text)
        if match is None:
            return np.nan
        return float(match.group(0)) * multiplier


def split_two_numbers(value: object) -> tuple[float, float]:
    if pd.isna(value):
        return np.nan, np.nan

    text = str(value).replace(",", "")
    matches = re.findall(r"-?\d+(?:\.\d+)?", text)
    if len(matches) < 2:
        return np.nan, np.nan
    return float(matches[0]), float(matches[1])


def load_base_2024() -> pd.DataFrame:
    base = pd.read_csv(BASE_2024_CSV)
    base["Ticker"] = base["Ticker"].astype(str).str.strip()
    return base


def build_panel_summary() -> pd.DataFrame:
    panel = pd.read_csv(PANEL_CSV)
    panel["Ticker"] = panel["Ticker"].astype(str).str.strip()
    panel = panel[panel["SourceYear"].between(2019, 2022)].copy()

    summary_parts: list[pd.DataFrame] = []
    grouped = panel.sort_values(["Ticker", "SourceYear"]).groupby("Ticker")

    score_summary = grouped[SCORE_COLUMNS].agg(["mean", "std", "min", "max", "first", "last"])
    score_summary.columns = [
        f"Panel_{column}_{stat}" for column, stat in score_summary.columns.to_flat_index()
    ]
    summary_parts.append(score_summary.reset_index())

    count_summary = grouped.agg(
        Panel_SourceYears=("SourceYear", "nunique"),
        Panel_TotalRows=("PanelRows", "sum"),
        Panel_TotalSourceFiles=("SourceFiles", "sum"),
        Panel_HistoricalReturn_mean=("Return_NextYear", "mean"),
        Panel_HistoricalReturn_std=("Return_NextYear", "std"),
        Panel_HistoricalBeatRate=("Beat_SP500_NextYear", "mean"),
    ).reset_index()
    summary_parts.append(count_summary)

    change_rows = []
    for ticker, ticker_df in grouped:
        ticker_df = ticker_df.sort_values("SourceYear")
        row = {"Ticker": ticker}
        for column in SCORE_COLUMNS:
            first_value = ticker_df[column].iloc[0]
            last_value = ticker_df[column].iloc[-1]
            row[f"Panel_{column}_change_first_to_last"] = last_value - first_value
        change_rows.append(row)
    summary_parts.append(pd.DataFrame(change_rows))

    panel_summary = summary_parts[0]
    for part in summary_parts[1:]:
        panel_summary = panel_summary.merge(part, on="Ticker", how="outer")

    return panel_summary


def build_kaggle_snapshot_features() -> pd.DataFrame:
    raw = pd.read_csv(KAGGLE_SNAPSHOT_CSV)
    raw = raw.rename(columns={"Company": "Ticker"})
    raw["Ticker"] = raw["Ticker"].astype(str).str.strip()

    features = pd.DataFrame({"Ticker": raw["Ticker"]})

    for column in raw.columns:
        if column == "Ticker":
            continue

        clean_name = f"Kaggle_{clean_column_name(column)}"
        series = raw[column]

        if column == "52-Week trading range":
            low_high = series.apply(split_two_numbers)
            features["Kaggle_52_Week_trading_range_low"] = [item[0] for item in low_high]
            features["Kaggle_52_Week_trading_range_high"] = [item[1] for item in low_high]
        elif column == "Short interest share / ratio":
            short_values = series.apply(split_two_numbers)
            features["Kaggle_Short_interest_share_pct"] = [item[0] for item in short_values]
            features["Kaggle_Short_interest_ratio"] = [item[1] for item in short_values]
        elif column == "Volatility (Week, Month)":
            volatility = series.apply(split_two_numbers)
            features["Kaggle_Volatility_Week_pct"] = [item[0] for item in volatility]
            features["Kaggle_Volatility_Month_pct"] = [item[1] for item in volatility]
        elif series.dropna().astype(str).str.strip().isin(["Yes", "No"]).all():
            features[clean_name] = series.map({"Yes": 1, "No": 0})
        elif column == "Major index membership":
            features[clean_name] = series.astype(str).str.strip()
        elif "Earnings date" in column:
            features[clean_name] = series.astype(str).str.strip()
        else:
            features[clean_name] = series.apply(parse_numeric_value)

    return features


def build_ultimate_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    base = load_base_2024()
    panel_summary = build_panel_summary()
    kaggle_features = build_kaggle_snapshot_features()

    ultimate = (
        base.merge(panel_summary, on="Ticker", how="left", indicator="PanelMergeStatus")
        .merge(kaggle_features, on="Ticker", how="left", indicator="KaggleMergeStatus")
    )

    source_groups = {
        "base_2024_columns": base.columns.tolist(),
        "panel_summary_columns": [column for column in panel_summary.columns if column != "Ticker"],
        "kaggle_snapshot_columns": [
            column for column in kaggle_features.columns if column != "Ticker"
        ],
    }

    rows = [
        {"Metric": "Base rows", "Value": len(base)},
        {"Metric": "Ultimate rows", "Value": len(ultimate)},
        {
            "Metric": "Usable target rows",
            "Value": int(ultimate[TARGET_COLUMN].notna().sum()),
        },
        {
            "Metric": "Rows with panel summary",
            "Value": int(ultimate["PanelMergeStatus"].eq("both").sum()),
        },
        {
            "Metric": "Rows with Kaggle snapshot",
            "Value": int(ultimate["KaggleMergeStatus"].eq("both").sum()),
        },
    ]
    for group_name, columns in source_groups.items():
        rows.append({"Metric": group_name, "Value": len(columns)})

    summary = pd.DataFrame(rows)
    return ultimate, summary


def main() -> None:
    PROCESSED_DATA_DIR.mkdir(exist_ok=True)
    ultimate, summary = build_ultimate_dataset()

    output_path = save_csv_with_fallback(ultimate, OUTPUT_CSV)
    summary_path = save_csv_with_fallback(summary, SUMMARY_CSV)

    print(f"Saved ultimate dataset to: {output_path}")
    print(f"Saved summary to: {summary_path}")
    print("\nSummary")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
