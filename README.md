# ESG + S&P 500 機器學習期末專案

本專案使用 S&P 500 公司 ESG、產業分類、歷史 ESG/text、財務與基本面特徵，預測公司 2024 年股票報酬是否打敗 S&P 500 指數。

這是一個「資料處理 + 機器學習分類 + 結果解釋」專案。最終重點不是追求單次最高分，而是用 cross-validation 找出穩定、可解釋、適合寫進報告的模型。

## 1. 最終結論

目前最穩定的主模型是 `ESG + industry / Logistic Regression`。

| 定位 | Feature Set | Model | BalancedAccuracy Mean | F1 Mean | ROC_AUC Mean |
| --- | --- | --- | ---: | ---: | ---: |
| 最終主模型 | ESG + industry | Logistic Regression | 0.707 | 0.612 | 0.756 |
| Jerry-style 延伸最佳 | ESG + industry + clean Kaggle fundamentals | Jerry-style Ensemble | 0.660 | 0.539 | 0.748 |

最大結論：

```text
模型不是越複雜越好。
ESG + industry 的 Logistic Regression 最穩定，也最適合作為正式報告主結論。
Jerry-style Extra Trees + Keras + Ensemble 有延伸價值，但沒有穩定超越主模型。
```

## 2. 專案結構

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

目前根目錄只保留主線文件、主線程式、核心資料與最終結果。過程紀錄、課堂範例、診斷腳本、舊模型輸出與 Jerry 參考資料都已封存在 `archive/`。

## 3. 核心資料

| 路徑 | 用途 |
| --- | --- |
| `data/raw/sp500_esg_ceo_info-filtered.csv` | ESG snapshot 與公司基本資料 |
| `data/raw/sp500_companies.csv` | S&P 500 公司與產業分類 |
| `data/raw/preprocessed_content.csv` | ESG / sustainability report 文字前處理資料 |
| `data/raw/snp500_companies_description.csv` | Kaggle 公司財務、估值與基本面資料 |
| `data/processed/ml_dataset_2024.csv` | 2024 ESG baseline 資料集 |
| `data/processed/panel_dataset_2019_2022.csv` | 2019-2022 ESG/text panel 資料集 |
| `data/processed/ultimate_dataset_2024.csv` | 最終整合資料集 |
| `data/processed/ultimate_dataset_2024_summary.csv` | 最終整合資料集摘要 |

## 4. 主要腳本

| 腳本 | 用途 |
| --- | --- |
| `scripts/build_dataset_2024.py` | 建立 2024 ESG baseline 資料集 |
| `scripts/train_model_2024.py` | 訓練 2024 baseline 模型 |
| `scripts/build_financial_features.py` | 抓取 Yahoo Finance 財務特徵 |
| `scripts/train_model_2024_with_financials.py` | 訓練加入 Yahoo Finance 財務特徵的模型 |
| `scripts/build_panel_dataset.py` | 建立 2019-2022 ESG/text panel dataset |
| `scripts/train_panel_model.py` | 訓練 panel branch 模型 |
| `scripts/tune_panel_model.py` | panel threshold tuning 與 cross-validation |
| `scripts/build_ultimate_dataset_2024.py` | 建立最終整合資料集 |
| `scripts/train_ultimate_model_2024_clean.py` | 訓練排除高風險 market snapshot 欄位的 clean 模型 |
| `scripts/cross_validate_ultimate_model_2024_clean.py` | clean 模型 5-fold cross-validation |
| `scripts/train_jerry_style_ultimate_model_2024.py` | Jerry-style Extra Trees + Keras + Ensemble 延伸模型 |

## 5. 建議執行順序

所有指令都應從專案根目錄執行。

```powershell
.\.venv\Scripts\python.exe scripts\build_dataset_2024.py
.\.venv\Scripts\python.exe scripts\train_model_2024.py
.\.venv\Scripts\python.exe scripts\build_panel_dataset.py
.\.venv\Scripts\python.exe scripts\build_ultimate_dataset_2024.py
.\.venv\Scripts\python.exe scripts\train_ultimate_model_2024_clean.py
.\.venv\Scripts\python.exe scripts\cross_validate_ultimate_model_2024_clean.py
.\.venv\Scripts\python.exe scripts\train_jerry_style_ultimate_model_2024.py
```

## 6. 最終結果檔案

| 檔案 | 用途 |
| --- | --- |
| `results/cross_validation_ultimate_2024_clean_summary.csv` | 主線 clean 模型 cross-validation 摘要 |
| `results/cross_validation_ultimate_2024_clean_folds.csv` | 主線 clean 模型每一 fold 詳細結果 |
| `results/model_results_ultimate_2024_clean.csv` | clean 模型單次 train/test split 結果 |
| `results/feature_importance_ultimate_2024_clean.csv` | clean Random Forest 特徵重要性 |
| `results/cross_validation_jerry_style_ultimate_2024_summary.csv` | Jerry-style 模型 cross-validation 摘要 |
| `results/cross_validation_jerry_style_ultimate_2024_folds.csv` | Jerry-style 模型每一 fold 詳細結果 |
| `results/confusion_matrix_ultimate_2024_clean.png` | clean 模型混淆矩陣圖 |

舊版 baseline、panel、未清理 ultimate、threshold tuning 與中間股價下載明細已封存在：

- `archive/generated_outputs/results/`
- `archive/generated_outputs/interim/`

## 7. 報告建議主表

| 定位 | Feature Set | Model | BalancedAccuracy Mean | F1 Mean | ROC_AUC Mean |
| --- | --- | --- | ---: | ---: | ---: |
| 最終主模型 | ESG + industry | Logistic Regression | 0.707 | 0.612 | 0.756 |
| 延伸模型最佳 | ESG + industry + clean Kaggle fundamentals | Jerry-style Ensemble | 0.660 | 0.539 | 0.748 |
| 樹模型延伸 | ESG + industry + clean Kaggle fundamentals | Extra Trees | 0.644 | 0.513 | 0.742 |
| 財務基本面延伸 | ESG + industry + clean Kaggle fundamentals | Random Forest | 0.654 | 0.501 | 0.739 |
| 全部特徵延伸 | Clean ultimate all | Jerry-style Ensemble | 0.664 | 0.543 | 0.734 |

## 8. 報告敘事

建議報告按照以下順序：

1. 研究動機：ESG 是否能幫助判斷公司是否打敗 S&P 500。
2. 資料來源：ESG snapshot、公司產業、Yahoo Finance、ESG/text panel、Kaggle fundamentals。
3. 資料處理：建立 2024 target、處理 ticker、下載股價、建立終極版公司層級資料集。
4. Baseline：先用 ESG + industry 建立可解釋分類模型。
5. 延伸資料：加入 panel summary 與 clean fundamentals。
6. 模型比較：Logistic Regression、Random Forest、Extra Trees、Keras、Jerry-style Ensemble。
7. Cross-validation：用 5-fold 驗證模型穩定性。
8. 結論：簡單且可解釋的 baseline 最穩定，複雜模型有潛力但未穩定超越。

## 9. 注意事項

- 不要只報單次 train/test split 的最高分。
- `ROC_AUC = 0.838` 是 clean Random Forest 在單次切分中的結果，不是最終 cross-validation 主結論。
- 最終主結論應以 `cross_validation_ultimate_2024_clean_summary.csv` 為主。
- Jerry-style 結果是延伸模型比較，不是取代主模型。
- Yahoo Finance 財務特徵可能有時間點不嚴格的問題，報告中要保守描述。
- `archive/` 是封存區，不是主線執行入口；主線執行請以 `scripts/`、`data/`、`results/` 為主。
- `.venv/`、`.yfinance_cache/`、`__pycache__/` 已被 `.gitignore` 排除，不應上傳到 GitHub。

## 10. 最終報告可用結論

```text
本研究整合 ESG 分數、產業分類、歷史 ESG/text 摘要、財務與基本面資料，
預測 S&P 500 公司在 2024 年是否打敗 S&P 500。

5-fold cross-validation 顯示，ESG + industry 的 Logistic Regression
表現最穩定，ROC_AUC_mean = 0.756、F1_mean = 0.612、
BalancedAccuracy_mean = 0.707。

加入 clean fundamentals、Extra Trees、Keras 與 ensemble 後，
模型雖然展現延伸潛力，但沒有穩定超越 ESG + industry baseline。

因此，本研究認為 ESG 與產業分類已經提供穩定且可解釋的預測訊號；
更複雜的財務與深度學習模型可作為未來延伸，但目前不應取代主模型。
```
