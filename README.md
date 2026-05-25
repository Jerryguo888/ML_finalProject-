# ESG 與 S&P 500 超額報酬預測系統

本專案以 S&P 500 成分股為研究對象，結合 ESG 分數、產業資訊、歷史 ESG panel 資料與財務基本面特徵，預測公司在 2024 年是否能打敗 S&P 500。

系統包含三個主要部分：

- Clean Ultimate 模型：Random Forest、Decision Tree、Logistic Regression
- Jerry Style 模型：Extra Trees + Keras Neural Network 加權融合
- Flask + 前端視覺化：推論沙盒、模型比較、ROC、機率分佈、特徵重要度與混淆矩陣

## 專案結構

```text
ML_FinalProject/
├── app.py
├── frontend/
│   └── index.html
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
├── scripts/
│   ├── build_dataset_2024.py
│   ├── build_financial_features.py
│   ├── build_panel_dataset.py
│   ├── build_ultimate_dataset_2024.py
│   ├── train_ultimate_model_2024_clean.py
│   ├── cross_validate_ultimate_model_2024_clean.py
│   ├── train_jerry_style_ultimate_model_2024.py
│   └── utils_plot.py
└── results/
    ├── clean_ultimate_random_forest_model.pkl
    ├── clean_ultimate_decision_tree_model.pkl
    ├── clean_ultimate_logistic_regression_model.pkl
    ├── jerry_extra_trees_model.pkl
    ├── jerry_keras_model.h5
    ├── jerry_preprocessor.pkl
    └── *.csv / *.png
```

## 模型設計

### Clean Ultimate

Clean Ultimate 提供三個可切換模型：

- Random Forest：保留完整 clean ultimate 特徵，用於非線性表格資料預測
- Decision Tree：提供較容易解釋的樹狀分類模型
- Logistic Regression：採用 `ESG + industry` 作為主線模型，對應交叉驗證中較穩定、可解釋的設定

訓練完成後，模型會以 sklearn pipeline 形式儲存為 pkl。pipeline 內包含前處理器與分類器，因此後端可直接載入並推論。

```python
joblib.dump(pipeline_fs, model_pkl_path)
```

### Jerry Style

Jerry Style 是融合模型，由三個檔案組成：

- `jerry_extra_trees_model.pkl`：Extra Trees 模型
- `jerry_keras_model.h5`：Keras 神經網路模型
- `jerry_preprocessor.pkl`：訓練時使用的前處理器

推論流程：

```text
前端輸入 ESG / 產業 / 財務欄位
→ preprocessor 轉成數字矩陣
→ Extra Trees 預測勝率
→ Keras 預測勝率
→ 加權融合得到最終勝率
```

融合公式：

```python
combined_prob = (w_tree * prob_tree) + ((1.0 - w_tree) * prob_keras)
```

預設權重為 Extra Trees 75%、Keras 25%。

## 後端 API

後端使用 Flask，主要負責：

- 載入模型檔案
- 對齊前端輸入欄位
- 檢查 data leakage
- 執行模型推論
- 提供前端圖表資料

主要 API：

```text
GET  /api/form_options
POST /api/predict_unified
GET  /api/sandbox/company_predictions
GET  /api/charts/raw_predictions
GET  /api/charts/feature_importance/<model_type>
GET  /api/charts/model_comparison
```

## 前端功能

前端位於 `frontend/index.html`，使用 Chart.js 做視覺化。

主要頁面：

- 決策推論沙盒：輸入 ESG 與產業等變數，取得模型預測勝率
- Clean Ultimate 評估：查看 ROC、機率分佈、Feature Importance、Confusion Matrix
- Model PK：比較不同模型的 ROC AUC 與 F1-score
- Jerry Style 評估：查看 Extra Trees、Keras 與融合結果

前端會透過 `fetch` 呼叫 Flask API：

```js
fetch(`${API_URL}/api/predict_unified`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
})
```

## 執行方式

安裝環境後，在專案根目錄執行：

```powershell
.\.venv\Scripts\python.exe app.py
```

啟動後開啟：

```text
http://127.0.0.1:5000/
```

若要重新訓練模型：

```powershell
.\.venv\Scripts\python.exe scripts\train_ultimate_model_2024_clean.py
.\.venv\Scripts\python.exe scripts\train_jerry_style_ultimate_model_2024.py
```

## 重要結果檔案

```text
results/model_results_ultimate_2024_clean.csv
results/cross_validation_ultimate_2024_clean_summary.csv
results/cross_validation_jerry_style_ultimate_2024_summary.csv
results/clean_three_models_raw_predictions.csv
results/feature_importance_clean_random_forest.csv
results/feature_importance_clean_decision_tree.csv
results/feature_importance_clean_logistic_regression.csv
```

## Data Leakage 防護

模型訓練與後端推論都會檢查高風險欄位，避免模型吃到答案或接近答案的特徵。

```python
LEAKAGE_KEYWORDS = ["return", "beat", "price", "performance", "target", "sp500"]
```

這可以避免模型因為偷看到答案而產生不合理的 100% 準確率。

## 專案重點

- 以 ESG 與財務資料預測是否打敗 S&P 500
- 使用 Clean 模型與 Jerry Style 融合模型做比較
- 前後端整合完整，可直接在網頁中操作推論
- 透過 ROC、F1、Feature Importance、Confusion Matrix 提供模型解釋
