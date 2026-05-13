# 機器學習期末專案：ESG 與 S&P 500 報酬預測

## 1. 專案目標

本專案想回答的核心問題是：

> S&P 500 公司本身的 ESG 分數、產業分類，以及可選的財務特徵，是否能用來預測該公司年度股票報酬是否打敗 S&P 500 指數？

目前專案定位是「資料處理 + 機器學習分類 + 結果解釋」，不是單純資料清洗，也不是單純股價分析。

目前整體策略採用雙線並行：

1. **主線一：2024 ESG snapshot classification**
   - 使用 `sp500_esg_ceo_info-filtered.csv`。
   - 以 2024 年是否打敗 S&P 500 作為主要分類目標。
   - 比較 ESG、產業分類、財務特徵等不同特徵組合。

2. **主線二：2019-2022 ESG/text panel extension**
   - 使用 `preprocessed_content.csv`。
   - 利用多年 ESG/text 衍生分數，嘗試建立 `ESG year t -> next-year return` 的延伸實驗。
   - 這條線目前是支線，目標是檢查 ESG 分數是否在不同年度仍有預測力。

3. **最終整合實驗**
   - 若時間足夠，挑出兩條主線共同涵蓋的公司。
   - 比較 snapshot ESG、panel ESG/text scores、industry、financial features 合併後是否能得到更完整的模型結果。

## 2. 目前資料夾結構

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
    ├── diagnostics/
    └── course_examples/
```

## 3. 檔案角色

### 3.1 `scripts/`

正式可執行 Python 腳本都放在這裡。

| 檔案 | 用途 | 角色 |
|---|---|---|
| `build_dataset_2024.py` | 建立 2024 年 ESG + 股價報酬資料集 | 主線一 |
| `train_model_2024.py` | 使用 2024 資料訓練基本模型 | 主線一 |
| `build_dataset_2025.py` | 建立 2025 年 ESG + 股價報酬資料集 | 延伸驗證 |
| `train_model_2025.py` | 使用 2025 資料訓練基本模型 | 延伸驗證 |
| `build_financial_features.py` | 從 Yahoo Finance 抓財務特徵，並合併到 2024 資料集 | 主線一延伸 |
| `train_model_2024_with_financials.py` | 使用 2024 ESG + 財務特徵訓練模型 | 主線一延伸 |
| `build_panel_dataset.py` | 從 `preprocessed_content.csv` 建立 2019-2022 panel 資料集 | 主線二 |
| `train_panel_model.py` | 訓練主線二 panel 模型，比較 B1/B2 與不同分類模型 | 主線二 |

未來若繼續整合實驗，建議新增：

| 建議檔案 | 用途 |
|---|---|
| `train_model_comparison.py` | 統一比較不同特徵組合與模型 |

### 3.2 `data/raw/`

原始資料或手動整理後的基礎輸入資料。

| 檔案 | 用途 |
|---|---|
| `SP 500 ESG Risk Ratings.csv` | 原始 S&P 500 ESG 風險資料 |
| `sp500_companies.csv` | S&P 500 公司基本資料、產業分類、成立年份等 |
| `sp500_esg_ceo_info-filtered.csv` | 主線一使用的 ESG 與 CEO 資訊 |
| `preprocessed_content.csv` | 主線二使用的 PDF/文字前處理資料，包含多年 ESG/text 衍生分數 |

`preprocessed_content.csv` 目前欄位包含：

- `filename`
- `ticker`
- `year`
- `preprocessed_content`
- `ner_entities`
- `e_score`
- `s_score`
- `g_score`
- `total_score`

這個檔案目前不直接混入主線一，除非要做主線二或最終整合實驗。

### 3.3 `data/interim/`

中間輸出，主要用來檢查股價下載與資料建立過程。

| 檔案 | 用途 |
|---|---|
| `price_returns_2024_detail.csv` | 2024 年每個 ticker 的股價下載與報酬細節 |
| `price_returns_2025_detail.csv` | 2025 年每個 ticker 的股價下載與報酬細節 |

主線二已建立：

| 檔案 | 用途 |
|---|---|
| `panel_price_returns_2020.csv` | 2020 年公司報酬下載快取 |
| `panel_price_returns_2021.csv` | 2021 年公司報酬下載快取 |
| `panel_price_returns_2022.csv` | 2022 年公司報酬下載快取 |
| `panel_price_returns_2023.csv` | 2023 年公司報酬下載快取 |
| `panel_price_returns_detail.csv` | panel 年度報酬計算與下載狀態彙整 |

### 3.4 `data/processed/`

模型會直接使用的處理後資料。

| 檔案 | 用途 |
|---|---|
| `ml_dataset_2024.csv` | 2024 年主要 ML 資料集 |
| `ml_dataset_2025.csv` | 2025 年延伸 ML 資料集 |
| `financial_features.csv` | Yahoo Finance 財務特徵 |
| `ml_dataset_2024_with_financials.csv` | 合併財務特徵後的 2024 資料集 |

主線二已建立：

| 檔案 | 用途 |
|---|---|
| `panel_dataset_2019_2022.csv` | 主線二模型使用的 panel ML 資料集 |
| `integrated_dataset.csv` | 兩條主線共同 ticker 的整合資料集 |

### 3.5 `results/`

模型輸出結果。

| 檔案 | 用途 |
|---|---|
| `model_results_2024.csv` | 2024 基本模型比較結果 |
| `random_forest_feature_importance_2024.csv` | 2024 Random Forest 特徵重要性 |
| `confusion_matrix_random_forest_2024.png` | 2024 Random Forest 混淆矩陣 |
| `model_results_2024_with_financials.csv` | 2024 加入財務特徵後的模型比較結果 |
| `feature_importance_2024_with_financials.csv` | 2024 加入財務特徵後的特徵重要性 |
| `confusion_matrix_2024_with_financials.png` | 2024 加入財務特徵後的混淆矩陣 |

主線二已建立：

| 檔案 | 用途 |
|---|---|
| `model_results_panel.csv` | 主線二 panel 模型比較結果 |
| `feature_importance_panel.csv` | 主線二特徵重要性 |
| `confusion_matrix_panel_random_forest.png` | 主線二 Random Forest 混淆矩陣 |
| `model_results_integrated.csv` | 最終整合實驗模型結果 |

### 3.6 `archive/diagnostics/`

暫時測試或診斷用檔案，不屬於正式主線流程。

| 檔案 | 用途 |
|---|---|
| `test.py` | 測試 Yahoo Finance 股價下載是否正常 |

### 3.7 `archive/course_examples/`

老師上課提供的範例程式碼。這些檔案是課程參考，不是本專案正式 pipeline。

目前範例可用來參考：

- `train_test_split`
- `LogisticRegression`
- `DecisionTreeClassifier`
- `RandomForestClassifier`
- `LinearRegression`
- `accuracy_score`
- `precision_score`
- `recall_score`
- `confusion_matrix`
- `r2_score`
- `joblib.dump/load`
- 基本 EDA、缺失值處理、類別編碼與視覺化

本專案不需要完全照老師範例寫，但可以在報告中說明：模型設計與評估方式有參考課堂中分類模型的實作流程。

## 4. 執行方式

請在專案根目錄執行指令，不要先 `cd scripts`。

專案根目錄是：

```powershell
C:\Users\enkai\Desktop\Kai\NeverCareU\大二下\機器學習概論\ML_FinalProject
```

建議使用專案內的虛擬環境：

```powershell
.\.venv\Scripts\python.exe
```

## 5. 主線一：2024 ESG snapshot classification

### 5.1 建立 2024 資料集

```powershell
.\.venv\Scripts\python.exe scripts\build_dataset_2024.py
```

輸出：

- `data/processed/ml_dataset_2024.csv`
- `data/interim/price_returns_2024_detail.csv`

### 5.2 訓練 2024 基本模型

```powershell
.\.venv\Scripts\python.exe scripts\train_model_2024.py
```

輸出：

- `results/model_results_2024.csv`
- `results/random_forest_feature_importance_2024.csv`
- `results/confusion_matrix_random_forest_2024.png`

### 5.3 加入財務特徵

```powershell
.\.venv\Scripts\python.exe scripts\build_financial_features.py
.\.venv\Scripts\python.exe scripts\train_model_2024_with_financials.py
```

用途：

- 比較「只有 ESG + 產業」和「ESG + 產業 + 財務特徵」的表現。
- 判斷 ESG 特徵在加入財務變數後是否仍有解釋力。

## 6. 主線一可比較的實驗設計

| 實驗 | 特徵組合 | 建議模型 |
|---|---|---|
| A1 | ESG only | Logistic Regression / Decision Tree / Random Forest |
| A2 | ESG + industry | Logistic Regression / Decision Tree / Random Forest |
| A3 | ESG + industry + financial | Logistic Regression / Decision Tree / Random Forest |
| A4 | financial only | Logistic Regression / Decision Tree / Random Forest |

評估指標建議固定使用：

- Accuracy
- Precision
- Recall
- F1
- ROC_AUC
- Confusion Matrix

這樣報告可以清楚回答：

1. ESG 本身是否有預測力。
2. 產業分類是否補充 ESG 分數。
3. 財務特徵是否改善模型表現。
4. 不同模型在同一組特徵下表現是否不同。

## 7. 主線二：2019-2022 ESG/text panel extension

主線二使用：

```text
data/raw/preprocessed_content.csv
```

建議問題設定：

> 使用某一年公司的 ESG/text 衍生分數，預測下一年股票報酬是否打敗 S&P 500。

也就是：

```text
2019 ESG/text score -> 2020 return
2020 ESG/text score -> 2021 return
2021 ESG/text score -> 2022 return
2022 ESG/text score -> 2023 return
```

主線二可比較的特徵組合：

| 實驗 | 特徵組合 | 目標 |
|---|---|---|
| B1 | `e_score`, `s_score`, `g_score`, `total_score` | 下一年是否打敗 S&P 500 |
| B2 | B1 + industry | 下一年是否打敗 S&P 500 |
| B3 | B2 + financial | 下一年是否打敗 S&P 500 |

目前已完成第一版 B1/B2 模型比較：

```powershell
.\.venv\Scripts\python.exe scripts\train_panel_model.py
```

目前比較的特徵組合：

| 實驗 | 特徵組合 |
|---|---|
| B1 | `e_score`, `s_score`, `g_score`, `total_score` |
| B1 + year | B1 + `SourceYear` |
| B2 | B1 + `Sector`, `SubIndustry` |
| B2 + year | B1 + `SourceYear`, `Sector`, `SubIndustry` |

目前比較的模型：

- Logistic Regression
- Decision Tree
- Random Forest

第一版結果顯示，單純 ESG/text 分數的 B1 表現較弱；加入年份與產業分類後，模型指標有改善。目前最佳組合是：

```text
Decision Tree (B2 ESG text scores + year + industry)
```

這代表在 panel 支線中，ESG/text 分數可能需要搭配年度與產業脈絡，才比較能解釋下一年是否打敗 S&P 500。

## 8. 2025 延伸驗證

2025 可以作為主線一的延伸驗證，但不建議取代 2024 主實驗。

```powershell
.\.venv\Scripts\python.exe scripts\build_dataset_2025.py
.\.venv\Scripts\python.exe scripts\train_model_2025.py
```

用途：

- 用 2025 年資料做延伸比較。
- 檢查 2024 模型想法是否能延伸到另一個年度。

## 9. 目前模型特徵

主線一基本模型使用：

- `ESG Score`
- `Governance Score`
- `Environment Score`
- `Social Score`
- `Sector`
- `SubIndustry`

財務延伸模型另外加入：

- `marketCap`
- `enterpriseValue`
- `trailingPE`
- `forwardPE`
- `priceToBook`
- `profitMargins`
- `operatingMargins`
- `grossMargins`
- `returnOnEquity`
- `returnOnAssets`
- `debtToEquity`
- `currentRatio`
- `quickRatio`
- `revenueGrowth`
- `earningsGrowth`
- `totalRevenue`
- `revenuePerShare`
- `ebitda`
- `netIncomeToCommon`
- `freeCashflow`
- `operatingCashflow`
- `totalCash`
- `totalDebt`
- `bookValue`
- `beta`
- `dividendYield`
- `payoutRatio`
- `heldPercentInstitutions`

主線二可用特徵：

- `e_score`
- `s_score`
- `g_score`
- `total_score`
- `year`
- `ticker`
- 未來可合併 `Sector`、`SubIndustry`

## 10. 注意事項

- 所有 Python 腳本應使用 `ROOT = Path(__file__).resolve().parents[1]` 來定位專案根目錄。
- 腳本可以放在 `scripts/`，但執行時請從專案根目錄執行。
- Yahoo Finance 下載可能因網路、API 或 ticker 狀態而失敗；若資料集產生異常，優先檢查 `data/interim/price_returns_*_detail.csv`。
- `archive/diagnostics/test.py` 是診斷工具，不是正式主線流程。
- `archive/course_examples/` 是課堂參考，不是正式主線流程。
- `preprocessed_content.csv` 是主線二原始資料，不要直接混入 2024 snapshot 主線。
- 財務特徵目前多半來自 Yahoo Finance 現況快照，報告中要避免把它說成嚴格的歷史財務資料。

## 11. 報告可以採用的主軸

建議報告主軸可以寫成：

> 本研究以 S&P 500 公司為樣本，結合 ESG 指標、產業分類與可選財務特徵，建立機器學習模型預測公司年度報酬是否能超越 S&P 500 指數。第一階段使用 2024 年 ESG snapshot 建立主要分類模型；第二階段使用 2019-2022 年 ESG/text panel data 進行延伸驗證；最後視時間嘗試整合兩條資料線，檢查多來源 ESG 特徵是否能提升模型表現與解釋力。

這樣可以把專案聚焦在：

1. ESG 指標是否具有預測力。
2. 產業分類是否補充 ESG 分數。
3. 財務特徵是否讓模型表現更好。
4. 多年 ESG/text 分數是否能支持更穩定的年度預測。
5. Random Forest 的特徵重要性可以用來輔助解釋模型結果。

## 12. 建議下一步

短期優先順序：

1. 確認主線一目前結果可以穩定重跑。
2. 補齊主線一的特徵組合比較，例如 ESG only、ESG + industry、financial only、ESG + industry + financial。
3. 開始主線二的第一步：建立 `panel_dataset_2019_2022.csv`。
4. 先完成主線二 B1，再考慮加入 industry 或 financial。
5. 最後才做共同 ticker 的整合實驗。
