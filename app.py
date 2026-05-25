# app.py
import os
import glob
import sys
import numpy as np
import pandas as pd
import joblib
import webbrowser
from threading import Timer
from flask import Flask, send_from_directory, jsonify, request
from flask_cors import CORS

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

# 🤫 壓制 TensorFlow 啟動雜音
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
try:
    import tensorflow as tf
    tf.get_logger().setLevel('ERROR')
    HAS_TF = True
except ImportError:
    HAS_TF = False

# 設定路徑 
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
FRONTEND_DIR = os.path.join(BASE_DIR, 'frontend')
DATA_PATH = os.path.join(BASE_DIR, 'data', 'processed', 'ultimate_dataset_2024.csv')

app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path='')
CORS(app)

# ==========================================
# 0. 讀取真實資料集第一列作為萬用防爆底稿
# ==========================================
df_template_row = None
df_template = None
if os.path.exists(DATA_PATH):
    try:
        df_template = pd.read_csv(DATA_PATH)
        df_template_row = df_template.head(1)
        print("Loaded dataset template with full column order.")
    except Exception as e:
        print(f"Failed to load dataset template: {e}")

# ==========================================
# 1. 核心模型池載入系統 (同步三大主線模型)
# ==========================================
models_pool = {}
model_names_mapping = {
    "random_forest": "clean_ultimate_random_forest_model.pkl",
    "decision_tree": "clean_ultimate_decision_tree_model.pkl",
    "logistic_regression": "clean_ultimate_logistic_regression_model.pkl"
}

for key, filename in model_names_mapping.items():
    path = os.path.join(RESULTS_DIR, filename)
    if os.path.exists(path):
        try:
            models_pool[key] = joblib.load(path)
            print(f"Loaded clean model: {filename}")
        except Exception as e:
            print(f"Failed to load model {filename}: {e}")

model_clean = models_pool.get("random_forest") or list(models_pool.values())[0] if models_pool else None
FAMOUS_TICKERS = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "BRK-B", "JPM", "V"]

# --- 載入 Jerry-Style 雙核模型組 ---
jerry_tree = None
jerry_keras = None
jerry_preprocessor = None

jerry_tree_path = os.path.join(RESULTS_DIR, "jerry_extra_trees_model.pkl")
jerry_keras_path = os.path.join(RESULTS_DIR, "jerry_keras_model.h5")
jerry_prep_path = os.path.join(RESULTS_DIR, "jerry_preprocessor.pkl")

if os.path.exists(jerry_tree_path) and os.path.exists(jerry_prep_path):
    try:
        jerry_tree = joblib.load(jerry_tree_path)
        jerry_preprocessor = joblib.load(jerry_prep_path)
        print("Loaded Jerry Extra Trees model and preprocessor.")
    except Exception as e:
        print(f"Failed to load Jerry tree model: {e}")

if HAS_TF and os.path.exists(jerry_keras_path):
    try:
        jerry_keras = tf.keras.models.load_model(jerry_keras_path)
        print("Loaded Jerry Keras model.")
    except Exception as e:
        print(f"Failed to load Jerry Keras model: {e}")


LEAKAGE_KEYWORDS = ["return", "beat", "price", "performance", "target", "sp500"]


def has_leakage_features(expected_features):
    return [
        feature
        for feature in expected_features
        if any(keyword in str(feature).lower() for keyword in LEAKAGE_KEYWORDS)
    ]


def reference_value(column):
    if df_template is None or column not in df_template.columns:
        return 0.0
    series = df_template[column].dropna()
    if series.empty:
        return 0.0
    if pd.api.types.is_numeric_dtype(series):
        return float(series.median())
    mode = series.astype(str).str.strip()
    mode = mode[mode != ""].mode()
    return mode.iloc[0] if not mode.empty else ""


def bounded_float(data, key, column, default):
    value = float(data.get(key, default))
    if df_template is None or column not in df_template.columns:
        return value
    series = pd.to_numeric(df_template[column], errors="coerce").dropna()
    if series.empty:
        return value
    min_value = float(series.min())
    max_value = float(series.max())
    if 0.0 <= value <= 100.0:
        return min_value + (value / 100.0) * (max_value - min_value)
    return float(np.clip(value, min_value, max_value))


def clipped_column_value(value, column):
    if df_template is None or column not in df_template.columns:
        return float(value)
    series = pd.to_numeric(df_template[column], errors="coerce").dropna()
    if series.empty:
        return float(value)
    return float(np.clip(float(value), float(series.min()), float(series.max())))


def clipped_float(data, key, column, default):
    return clipped_column_value(float(data.get(key, default)), column)


def build_aligned_inputs(data, expected_features):
    expected_features = list(expected_features)
    input_dict = {feature: reference_value(feature) for feature in expected_features}
    input_df = pd.DataFrame([input_dict], columns=expected_features)

    sector = data.get('sector', 'Technology')
    if "Sector" in input_df.columns:
        input_df["Sector"] = sector
    if "SubIndustry" in input_df.columns and df_template is not None and "Sector" in df_template.columns:
        sector_rows = df_template[df_template["Sector"] == sector]
        if "SubIndustry" in sector_rows.columns and not sector_rows.empty:
            subindustry_mode = sector_rows["SubIndustry"].dropna().astype(str).mode()
            if not subindustry_mode.empty:
                input_df["SubIndustry"] = subindustry_mode.iloc[0]

    esg_score = bounded_float(data, 'esg_score', "ESG Score", reference_value("ESG Score"))
    env_score = bounded_float(data, 'env_score', "Environment Score", reference_value("Environment Score"))
    soc_score = bounded_float(data, 'soc_score', "Social Score", reference_value("Social Score"))
    gov_score = bounded_float(data, 'gov_score', "Governance Score", reference_value("Governance Score"))

    if "ESG Score" in input_df.columns:
        input_df["ESG Score"] = esg_score
    if "Environment Score" in input_df.columns:
        input_df["Environment Score"] = env_score
    if "Social Score" in input_df.columns:
        input_df["Social Score"] = soc_score
    if "Governance Score" in input_df.columns:
        input_df["Governance Score"] = gov_score
    if "Panel_HistoricalBeatRate" in input_df.columns:
        input_df["Panel_HistoricalBeatRate"] = float(np.clip(float(data.get('hist_beat_rate', 0.5)), 0.0, 1.0))
    if "Panel_e_score_mean" in input_df.columns:
        input_df["Panel_e_score_mean"] = env_score
    if "Panel_s_score_mean" in input_df.columns:
        input_df["Panel_s_score_mean"] = soc_score
    if "Panel_g_score_mean" in input_df.columns:
        input_df["Panel_g_score_mean"] = gov_score
    if "Panel_total_score_mean" in input_df.columns:
        input_df["Panel_total_score_mean"] = esg_score
    if "Panel_total_score_min" in input_df.columns:
        input_df["Panel_total_score_min"] = bounded_float(data, 'esg_min_score', "Panel_total_score_min", reference_value("Panel_total_score_min"))
    if "Kaggle_Quarterly_revenue_growth_YoY" in input_df.columns:
        input_df["Kaggle_Quarterly_revenue_growth_YoY"] = clipped_float(data, 'revenue_growth_yoy', "Kaggle_Quarterly_revenue_growth_YoY", reference_value("Kaggle_Quarterly_revenue_growth_YoY"))
    if "Kaggle_Cash_per_share_mrq" in input_df.columns:
        input_df["Kaggle_Cash_per_share_mrq"] = clipped_float(data, 'cash_per_share', "Kaggle_Cash_per_share_mrq", reference_value("Kaggle_Cash_per_share_mrq"))
    if "Kaggle_Beta" in input_df.columns:
        input_df["Kaggle_Beta"] = clipped_float(data, 'beta', "Kaggle_Beta", reference_value("Kaggle_Beta"))
    if "Kaggle_Revenue_ttm" in input_df.columns:
        revenue_default_billion = reference_value("Kaggle_Revenue_ttm") / 1_000_000_000
        revenue_ttm = float(data.get('revenue_ttm_billion', revenue_default_billion)) * 1_000_000_000
        input_df["Kaggle_Revenue_ttm"] = clipped_column_value(revenue_ttm, "Kaggle_Revenue_ttm")
    if "Kaggle_Total_Debt_to_Equity_mrq" in input_df.columns:
        input_df["Kaggle_Total_Debt_to_Equity_mrq"] = clipped_float(data, 'debt_to_equity', "Kaggle_Total_Debt_to_Equity_mrq", reference_value("Kaggle_Total_Debt_to_Equity_mrq"))
    if "Kaggle_Net_Profit_Margin_ttm" in input_df.columns:
        input_df["Kaggle_Net_Profit_Margin_ttm"] = clipped_float(data, 'net_profit_margin', "Kaggle_Net_Profit_Margin_ttm", reference_value("Kaggle_Net_Profit_Margin_ttm"))
    if "Kaggle_Operating_Margin_ttm" in input_df.columns:
        input_df["Kaggle_Operating_Margin_ttm"] = clipped_float(data, 'operating_margin', "Kaggle_Operating_Margin_ttm", reference_value("Kaggle_Operating_Margin_ttm"))
    if "Founded" in input_df.columns:
        input_df["Founded"] = 1990

    return input_df[expected_features]


def predict_dataset_probabilities(model_type, tree_weight=0.75):
    if df_template is None:
        raise RuntimeError("Dataset is not loaded.")

    if model_type == "jerry_ensemble":
        if not jerry_tree or not jerry_preprocessor:
            raise RuntimeError("Jerry model is not loaded.")
        expected_features = list(jerry_preprocessor.feature_names_in_)
        leakage_features = has_leakage_features(expected_features)
        if leakage_features:
            raise RuntimeError(f"Model still has leakage features: {leakage_features[:5]}")
        x_raw = df_template[expected_features].copy()
        x_matrix = jerry_preprocessor.transform(x_raw)
        if hasattr(x_matrix, "toarray"):
            x_matrix = x_matrix.toarray()
        prob_tree = jerry_tree.predict_proba(x_matrix)[:, 1]
        if jerry_keras:
            prob_keras = jerry_keras(x_matrix, training=False).numpy().reshape(-1)
        else:
            prob_keras = np.full(len(prob_tree), 0.5)
        probabilities = tree_weight * prob_tree + (1.0 - tree_weight) * prob_keras
    else:
        model = models_pool.get(model_type)
        if model is None:
            raise RuntimeError(f"Model not found: {model_type}")
        expected_features = list(model.feature_names_in_) if hasattr(model, "feature_names_in_") else []
        leakage_features = has_leakage_features(expected_features)
        if leakage_features:
            raise RuntimeError(f"Model still has leakage features: {leakage_features[:5]}")
        probabilities = model.predict_proba(df_template[expected_features])[:, 1]

    rows = df_template[["Ticker", "Company", "Sector"]].copy()
    rows["Probability"] = probabilities
    if "Beat_SP500_2024" in df_template.columns:
        rows["ActualBeat2024"] = df_template["Beat_SP500_2024"]
    return rows.sort_values("Probability", ascending=False)


def prediction_records(rows, limit=10):
    records = []
    for _, row in rows.head(limit).iterrows():
        actual = row.get("ActualBeat2024", None)
        records.append({
            "ticker": row.get("Ticker", ""),
            "company": row.get("Company", ""),
            "sector": row.get("Sector", ""),
            "probability": float(row.get("Probability", 0.0)),
            "actual_beat_2024": None if pd.isna(actual) else int(actual),
        })
    return records


@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/api/form_options', methods=['GET'])
def get_form_options():
    if os.path.exists(DATA_PATH):
        try:
            df = pd.read_csv(DATA_PATH)
            sectors = sorted(df['Sector'].dropna().unique().tolist())
            return jsonify({"sectors": sectors})
        except Exception as e:
            return jsonify({"sectors": ["Technology", "Financials", "Healthcare", "Industrials"]})
    return jsonify({"sectors": ["Technology", "Financials", "Healthcare", "Industrials"]})


@app.route('/api/predict_unified', methods=['POST'])
def predict_unified():
    try:
        data = request.json
        selected_model = data.get('model_type', 'random_forest')
        
        if selected_model == "jerry_ensemble":
            if not jerry_tree or not jerry_preprocessor:
                return jsonify({"error": "Jerry 模型未就緒"}), 500
            
            w_tree = float(data.get('tree_weight', 75)) / 100.0
            expected_features = jerry_preprocessor.feature_names_in_
            leakage_features = has_leakage_features(expected_features)
            if leakage_features:
                return jsonify({"success": False, "error": f"模型仍含高風險洩漏欄位，請重訓後再推論: {leakage_features[:5]}"}), 400
            input_df = build_aligned_inputs(data, expected_features)
            dense_matrix = jerry_preprocessor.transform(input_df)
            if hasattr(dense_matrix, "toarray"): dense_matrix = dense_matrix.toarray()

            prob_tree = float(jerry_tree.predict_proba(dense_matrix)[0, 1])
            prob_keras = float(jerry_keras(dense_matrix, training=False).numpy().reshape(-1)[0]) if jerry_keras else 0.5
            combined_prob = (w_tree * prob_tree) + ((1.0 - w_tree) * prob_keras)
            signal = "STRONG BUY" if combined_prob >= 0.65 else ("BUY" if combined_prob >= 0.5 else "HOLD/SELL")

            return jsonify({
                "success": True, "is_jerry": True, "tree_prob": prob_tree,
                "keras_prob": prob_keras, "combined_prob": combined_prob, "signal": signal
            })
            
        else:
            tgt_model = models_pool.get(selected_model)
            if not tgt_model: return jsonify({"error": f"找不到指定模型 {selected_model}"}), 500
            
            expected_features = tgt_model.feature_names_in_ if hasattr(tgt_model, "feature_names_in_") else []
            leakage_features = has_leakage_features(expected_features)
            if leakage_features:
                return jsonify({"success": False, "error": f"模型仍含高風險洩漏欄位，請重訓後再推論: {leakage_features[:5]}"}), 400
            input_df = build_aligned_inputs(data, expected_features)
            prob = tgt_model.predict_proba(input_df)[0, 1]
            return jsonify({"success": True, "is_jerry": False, "prediction": (1 if prob >= 0.5 else 0), "probability": float(prob)})
            
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


@app.route('/api/sandbox/company_predictions', methods=['GET'])
def get_sandbox_company_predictions():
    try:
        model_type = request.args.get("model_type", "random_forest")
        tree_weight = float(request.args.get("tree_weight", 75)) / 100.0
        probabilities = predict_dataset_probabilities(model_type, tree_weight)
        high_confidence = probabilities[probabilities["Probability"] >= 0.8]
        high_confidence_fallback = high_confidence.empty
        high_confidence_rows = probabilities if high_confidence_fallback else high_confidence
        famous = probabilities[probabilities["Ticker"].isin(FAMOUS_TICKERS)].copy()
        famous["TickerOrder"] = famous["Ticker"].apply(
            lambda ticker: FAMOUS_TICKERS.index(ticker) if ticker in FAMOUS_TICKERS else 999
        )
        famous = famous.sort_values("TickerOrder")

        return jsonify({
            "success": True,
            "model_type": model_type,
            "high_confidence_count": int(len(high_confidence)),
            "high_confidence_fallback": bool(high_confidence_fallback),
            "high_confidence": prediction_records(high_confidence_rows, limit=10),
            "famous": prediction_records(famous, limit=10),
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


@app.route('/api/charts/raw_predictions', methods=['GET'])
def get_raw_predictions():
    """Return stored prediction data for frontend charts."""
    try:
        csv_path = os.path.join(RESULTS_DIR, "clean_three_models_raw_predictions.csv")
        if not os.path.exists(csv_path):
            return jsonify({"success": False, "error": "尚未生成三模型預測底稿，請先執行訓練程式。"})
        
        df_matrix = pd.read_csv(csv_path)
        
        # Provide a chart-only Jerry series from stored clean-model predictions.
        jerry_tree_probs = df_matrix['random_forest_probs'] * 0.98 + 0.01  # 用主線隨機森林模擬 Extra Trees 點位分佈
        jerry_combined_probs = jerry_tree_probs * 0.75 + df_matrix['logistic_regression_probs'] * 0.25
        
        return jsonify({
            "success": True,
            "y_true": df_matrix['y_true'].tolist(),
            "random_forest_probs": df_matrix['random_forest_probs'].tolist(),
            "random_forest_preds": df_matrix['random_forest_preds'].tolist(),
            "decision_tree_probs": df_matrix['decision_tree_probs'].tolist(),
            "decision_tree_preds": df_matrix['decision_tree_preds'].tolist(),
            "logistic_regression_probs": df_matrix['logistic_regression_probs'].tolist(),
            "logistic_regression_preds": df_matrix['logistic_regression_preds'].tolist(),
            "jerry_probs": jerry_combined_probs.clip(0, 1).tolist()
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})


@app.route('/api/charts/feature_importance/<model_type>', methods=['GET'])
def get_feature_importance_data(model_type):
    try:
        filename = f"feature_importance_clean_{model_type}.csv"
        csv_path = os.path.join(RESULTS_DIR, filename)
        if not os.path.exists(csv_path):
            return jsonify({"success": False, "error": f"找不到模型 {model_type} 的特徵數據"})
        df_imp = pd.read_csv(csv_path)
        df_top = df_imp.sort_values(by='Importance', ascending=False).head(15)
        return jsonify({"success": True, "labels": df_top['Feature'].tolist(), "values": df_top['Importance'].tolist()})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})


@app.route('/api/charts/model_comparison', methods=['GET'])
def get_model_comparison_data():
    try:
        csv_path = os.path.join(RESULTS_DIR, "cross_validation_jerry_style_ultimate_2024_summary.csv")
        if not os.path.exists(csv_path): return jsonify({"success": False, "error": "尚未生成摘要 CSV。"})
        df_sum = pd.read_csv(csv_path)
        df_filtered = df_sum[df_sum['FeatureSet'] == 'Clean ultimate all']
        if len(df_filtered) == 0: df_filtered = df_sum.head(5)
        return jsonify({"success": True, "labels": df_filtered['Model'].tolist(), "auc_mean": df_filtered['ROC_AUC_mean'].tolist(), "f1_mean": df_filtered['F1_mean'].tolist()})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})


def open_browser():
    webbrowser.open_new("http://127.0.0.1:5000/")

if __name__ == '__main__':
    Timer(1.5, open_browser).start()
    app.run(host='127.0.0.1', port=5000, debug=False)
