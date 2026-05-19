# AGENTS.md

## 1. 專案身份

這是一個機器學習期末專案，工作目錄為：

```text
C:\Users\enkai\Desktop\Kai\NeverCareU\大二下\機器學習概論\ML_FinalProject
```

專案主題：

```text
使用 S&P 500 公司 ESG、產業分類、歷史 ESG/text、財務與基本面特徵，
預測公司 2024 年股票報酬是否打敗 S&P 500 指數。
```

請把這個專案視為「資料處理 + 機器學習分類 + 結果解釋」專案。

## 2. 使用者偏好

- 使用者偏好中文說明。
- 回答時先講結論，再講依據。
- 優先連回「專案目標」與「目前檔案在流程中的角色」。
- 若要修改檔案，避免直接刪除資料。
- 若要執行 Python，優先使用：

```powershell
.\.venv\Scripts\python.exe
```

## 3. 重要操作規則

### 3.1 禁止批量刪除

禁止批量刪除文件或目錄。

不要使用：

- `del /s`
- `rd /s`
- `rmdir /s`
- `Remove-Item -Recurse`
- `rm -rf`

需要刪除文件時，只能一次刪除一個明確路徑的文件。

正確示範：

```powershell
Remove-Item "C:\path\to\file.txt"
```

如果需要批量刪除文件，應停止操作，並向使用者請求，讓使用者手動刪除。

### 3.2 執行位置

所有主線指令都應該從專案根目錄執行，不要 `cd scripts` 後再跑。

正確：

```powershell
.\.venv\Scripts\python.exe scripts\train_model_2024.py
```

不建議：

```powershell
cd scripts
..\.venv\Scripts\python.exe train_model_2024.py
```

### 3.3 路徑設計

目前主要腳本都用類似以下方式定位專案根目錄：

```python
ROOT = Path(__file__).resolve().parents[1]
```

因此腳本可以放在 `scripts/`，但仍能讀寫專案根目錄底下的 `data/`、`results/`、`.yfinance_cache/`。

## 4. 目前資料夾結構

```text
ML_FinalProject/
├── README.md
├── AGENTS.md
├── scripts/
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
├── results/
└── archive/
    ├── course_examples/
    ├── diagnostics/
    ├── generated_outputs/
    ├── progress_logs/
    └── reference_jerry/
```

`archive/` 是封存區，包含課堂範例、診斷腳本、過程紀錄、舊結果與 Jerry 參考資料。主線開發與執行應優先看 `scripts/`、`data/`、`results/`。

## 5. 主要結果定位

| 類型 | 檔案 |
| --- | --- |
| 最終資料集 | `data/processed/ultimate_dataset_2024.csv` |
| 主線結果 | `results/cross_validation_ultimate_2024_clean_summary.csv` |
| Jerry-style 延伸結果 | `results/cross_validation_jerry_style_ultimate_2024_summary.csv` |
| 報告用整理 | `archive/progress_logs/PROGRESS_LOG_CLEAN.md` |

## 6. 主要腳本用途

| 腳本 | 角色 | 定位 |
| --- | --- | --- |
| `scripts/build_dataset_2024.py` | 建立 2024 ESG baseline 資料集 | baseline |
| `scripts/train_model_2024.py` | 訓練 2024 ESG baseline 模型 | baseline |
| `scripts/build_financial_features.py` | 抓 Yahoo Finance 財務特徵 | 延伸 |
| `scripts/train_model_2024_with_financials.py` | 訓練加入 Yahoo Finance 財務特徵的模型 | 延伸 |
| `scripts/build_panel_dataset.py` | 建立 2019-2022 ESG/text panel dataset | 延伸 |
| `scripts/train_panel_model.py` | 訓練 panel branch 模型 | 延伸 |
| `scripts/tune_panel_model.py` | panel threshold tuning 與 cross-validation | 延伸 |
| `scripts/build_ultimate_dataset_2024.py` | 建立最終整合資料集 | 主線 |
| `scripts/train_ultimate_model_2024_clean.py` | 訓練 clean ultimate model | 主線 |
| `scripts/cross_validate_ultimate_model_2024_clean.py` | clean ultimate model 5-fold cross-validation | 主線 |
| `scripts/train_jerry_style_ultimate_model_2024.py` | Jerry-style Extra Trees + Keras + Ensemble | 延伸 |
| `archive/diagnostics/test.py` | 測試 Yahoo Finance 抓價狀態 | 診斷 |
| `archive/reference_jerry/train_esg_returns.py` | Jerry 原始參考實驗 | 封存參考 |

## 7. 最終模型結論

目前最穩定主模型：

```text
Feature Set: ESG + industry
Model: Logistic Regression
5-fold ROC_AUC_mean: 0.756
F1_mean: 0.612
BalancedAccuracy_mean: 0.707
```

Jerry-style 延伸最佳模型：

```text
Feature Set: ESG + industry + clean Kaggle fundamentals
Model: Jerry-style Ensemble
5-fold ROC_AUC_mean: 0.748
F1_mean: 0.539
BalancedAccuracy_mean: 0.660
```

最終判斷：

```text
ESG + industry Logistic Regression 是正式報告主模型。
Jerry-style Ensemble 是延伸實驗，不能取代主結論。
```

## 8. 已知注意事項

### 8.1 Yahoo Finance 可能失敗

股價與部分財務資料來自 `yfinance`。若下載失敗，優先檢查：

- 網路是否正常。
- `.venv` 是否有安裝 `yfinance`。
- `data/interim/price_returns_2024_detail.csv`
- `data/interim/price_returns_2025_detail.csv`

若 `Status` 出現大量 `no_price_data` 或 `failed`，應先處理資料下載問題，不要直接改模型。

### 8.2 `preprocessed_content.csv`

`preprocessed_content.csv` 是 ESG / sustainability report 的文字前處理資料，適合做 panel 或 NLP 延伸。它不是 2024 baseline 的直接輸入資料。

### 8.3 單次切分與 cross-validation

不要只報單次 train/test split 的最高分。

例子：

```text
Random Forest + clean fundamentals 單次 ROC_AUC = 0.838
但 5-fold ROC_AUC_mean = 0.739
```

正式結論應以 cross-validation 為主。

## 9. 接下來方向

目前技術實驗已足夠，接下來應該以報告與簡報整理為主：

1. 整理最終結果表。
2. 製作 ROC_AUC 比較圖。
3. 製作特徵重要性圖。
4. 撰寫結論與限制。
5. 保持主線清楚，不再盲目新增模型或資料。
