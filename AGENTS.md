# AGENTS.md

## 1. 專案身份

這是一個機器學習期末專案，工作目錄為：

```text
C:\Users\enkai\Desktop\Kai\NeverCareU\大二下\機器學習概論\ML_FinalProject
```

專案主題是：

> 使用 S&P 500 公司 ESG、產業分類與可選財務特徵，預測公司年度股票報酬是否打敗 S&P 500 指數。

請把這個專案視為「資料處理 + 機器學習分類 + 結果解釋」專案，不要把它誤判成單純資料清洗或單純股價分析專案。

## 2. 使用者目前的狀態與偏好

- 使用者正在整理專案方向，擔心檔案太多導致主線不清楚。
- 回答時應該優先連回「專案目標」與「目前檔案在流程中的角色」。
- 使用者偏好中文說明，格式要清楚、具體、可直接照著做。
- 若要修改檔案，應避免直接刪除資料；優先搬移、歸檔或清楚說明用途。
- 若要執行 Python，優先使用：

```powershell
.\.venv\Scripts\python.exe
```

## 3. 目前資料夾結構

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
    └── diagnostics/
```

## 4. 重要規則

### 4.1 執行位置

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

### 4.2 路徑設計

目前主要腳本都用類似以下方式定位專案根目錄：

```python
ROOT = Path(__file__).resolve().parents[1]
```

因此腳本可以放在 `scripts/`，但仍能讀寫專案根目錄底下的 `data/`、`results/`、`.yfinance_cache/`。

### 4.3 不要輕易刪除的資料

以下資料對專案可追溯性有用，不要未經確認就刪除：

- `data/raw/`
- `data/processed/ml_dataset_2024.csv`
- `data/processed/ml_dataset_2025.csv`
- `data/processed/ml_dataset_2024_with_financials.csv`
- `results/`

若需要清理，優先移到 `archive/` 或先詢問使用者。

## 5. 主線流程

### 5.1 2024 基本流程

```powershell
.\.venv\Scripts\python.exe scripts\build_dataset_2024.py
.\.venv\Scripts\python.exe scripts\train_model_2024.py
```

資料流：

```text
data/raw/sp500_esg_ceo_info-filtered.csv
data/raw/sp500_companies.csv
        ↓
scripts/build_dataset_2024.py
        ↓
data/processed/ml_dataset_2024.csv
data/interim/price_returns_2024_detail.csv
        ↓
scripts/train_model_2024.py
        ↓
results/model_results_2024.csv
results/random_forest_feature_importance_2024.csv
results/confusion_matrix_random_forest_2024.png
```

### 5.2 2025 延伸流程

```powershell
.\.venv\Scripts\python.exe scripts\build_dataset_2025.py
.\.venv\Scripts\python.exe scripts\train_model_2025.py
```

資料流：

```text
data/raw/sp500_esg_ceo_info-filtered.csv
data/raw/sp500_companies.csv
        ↓
scripts/build_dataset_2025.py
        ↓
data/processed/ml_dataset_2025.csv
data/interim/price_returns_2025_detail.csv
        ↓
scripts/train_model_2025.py
        ↓
results/model_results_2025.csv
results/random_forest_feature_importance_2025.csv
results/confusion_matrix_random_forest_2025.png
```

注意：目前資料夾裡已存在 2025 processed dataset，但不一定已存在 2025 模型輸出結果。

### 5.3 財務特徵延伸流程

```powershell
.\.venv\Scripts\python.exe scripts\build_financial_features.py
.\.venv\Scripts\python.exe scripts\train_model_2024_with_financials.py
```

資料流：

```text
data/processed/ml_dataset_2024.csv
        ↓
scripts/build_financial_features.py
        ↓
data/processed/financial_features.csv
data/processed/ml_dataset_2024_with_financials.csv
        ↓
scripts/train_model_2024_with_financials.py
        ↓
results/model_results_2024_with_financials.csv
results/feature_importance_2024_with_financials.csv
results/confusion_matrix_2024_with_financials.png
```

## 6. 腳本用途

| 腳本 | 角色 | 是否主線 |
|---|---|---|
| `scripts/build_dataset_2024.py` | 建立 2024 ML 資料集 | 是 |
| `scripts/train_model_2024.py` | 訓練 2024 基本模型 | 是 |
| `scripts/build_dataset_2025.py` | 建立 2025 ML 資料集 | 延伸 |
| `scripts/train_model_2025.py` | 訓練 2025 基本模型 | 延伸 |
| `scripts/build_financial_features.py` | 抓財務特徵並合併資料 | 延伸 |
| `scripts/train_model_2024_with_financials.py` | 訓練加入財務特徵的模型 | 延伸 |
| `archive/diagnostics/test.py` | 測試 Yahoo Finance 抓價狀態 | 診斷用 |

## 7. 資料欄位重點

### 7.1 目標欄位

- `Beat_SP500_2024`
- `Beat_SP500_2025`

意義：

- `1`：該公司年度報酬高於 S&P 500。
- `0`：該公司年度報酬未高於 S&P 500。
- 空值：股價資料不足或下載失敗，模型訓練時會排除。

### 7.2 基本模型特徵

數值特徵：

- `ESG Score`
- `Governance Score`
- `Environment Score`
- `Social Score`

類別特徵：

- `Sector`
- `SubIndustry`

### 7.3 財務延伸特徵

財務延伸模型加入 Yahoo Finance 的公司財務欄位，例如：

- `marketCap`
- `enterpriseValue`
- `trailingPE`
- `forwardPE`
- `priceToBook`
- `profitMargins`
- `returnOnEquity`
- `debtToEquity`
- `revenueGrowth`
- `totalRevenue`
- `freeCashflow`
- `totalDebt`
- `beta`
- `dividendYield`

完整欄位清單請看 `scripts/train_model_2024_with_financials.py` 的 `FINANCIAL_FEATURES`。

## 8. 模型設定

目前基本模型比較：

- Logistic Regression
- Random Forest

目前 train/test split：

- `test_size=0.25`
- `random_state=42`
- 使用 `stratify=y`

前處理：

- 數值欄位：median imputation + standard scaling。
- 類別欄位：most frequent imputation + one-hot encoding。

## 9. 已知注意事項

### 9.1 Yahoo Finance 可能失敗

股價與財務資料來自 `yfinance`。若下載失敗，請優先檢查：

- 網路是否正常。
- `.venv` 是否有安裝 `yfinance`。
- `data/interim/price_returns_2024_detail.csv`
- `data/interim/price_returns_2025_detail.csv`

若 `Status` 出現大量 `no_price_data` 或 `failed`，應先處理資料下載問題，不要直接改模型。

### 9.2 `preprocessed_content.csv`

`data/processed/preprocessed_content.csv` 是大型文字/PDF 前處理資料，欄位包含：

- `filename`
- `ticker`
- `year`
- `preprocessed_content`
- `ner_entities`
- `e_score`
- `s_score`
- `g_score`
- `total_score`

目前主線模型沒有使用這個檔案。除非要做 NLP 或永續報告文本分析，否則不要把它混進目前 ESG + 股價報酬分類流程。

### 9.3 Git 狀態

最近一次整理把根目錄檔案搬到 `scripts/`、`data/`、`results/`、`archive/`。Git 可能會顯示舊位置刪除、新位置新增；這是搬檔造成的，不代表資料被刪掉。

## 10. 建議未來工作方向

若使用者問「接下來怎麼做」，建議優先順序：

1. 確認 `train_model_2024.py` 的結果是否足夠作為 baseline。
2. 比較 `train_model_2024_with_financials.py` 的結果是否明顯改善。
3. 檢查 Random Forest feature importance，挑出能寫進報告的特徵。
4. 若時間足夠，再跑 2025 模型作為延伸驗證。
5. 最後整理報告敘事，不要先擴張太多新資料來源。

## 11. 回答使用者時的建議口吻

- 用中文。
- 先講結論，再講依據。
- 優先指出「這個檔案在流程中的角色」。
- 若發現問題，直接連到具體檔案與欄位。
- 避免抽象泛談機器學習；這個專案目前更需要清楚的資料流與報告主線。

