# 訓練排除高風險 market snapshot 欄位的 clean ultimate 模型，作為正式報告主線模型。
from __future__ import annotations
# 因為你在 scripts 資料夾跑，直接 import 同層級的檔案即可
from utils_plot import plot_roc_curve, plot_feature_importance, plot_prediction_distribution
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import joblib
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from train_ultimate_model_2024 import (
    ESG_FEATURES,
    INDUSTRY_FEATURES,
    INPUT_CSV,
    RANDOM_STATE,
    RESULTS_DIR,
    TARGET_COLUMN,
    build_preprocessor,
    evaluate_model,
    existing_columns,
    get_feature_names,
    numeric_columns,
    save_csv_with_fallback,
)

from pathlib import Path
CURRENT_SCRIPT_DIR = Path(__file__).resolve().parent # 這是 ML_FinalProject/scripts
RESULTS_DIR = CURRENT_SCRIPT_DIR.parent / "results"  # 往上一層，進入 ML_FinalProject/results

RESULTS_CSV = RESULTS_DIR / "model_results_ultimate_2024_clean.csv"
FEATURE_IMPORTANCE_CSV = RESULTS_DIR / "feature_importance_ultimate_2024_clean.csv"
CONFUSION_MATRIX_PNG = RESULTS_DIR / "confusion_matrix_ultimate_2024_clean.png"

PANEL_STATUS_FEATURES = ["PanelMergeStatus"]
KAGGLE_STATUS_FEATURES = ["Kaggle_Major_index_membership", "KaggleMergeStatus"]

# These Kaggle fields are useful for exploratory snapshot modeling, but they are too
# close to current market movement for a stricter "predict 2024" story.
KAGGLE_MARKET_SNAPSHOT_EXCLUSIONS = [
    "Kaggle_Performance_today",
    "Kaggle_Performance_Week",
    "Kaggle_Performance_Month",
    "Kaggle_Performance_Quarter",
    "Kaggle_Performance_Half_Year",
    "Kaggle_Performance_Year",
    "Kaggle_Performance_Year_To_Date",
    "Kaggle_Current_stock_price",
    "Kaggle_Previous_close",
    "Kaggle_Distance_from_20_Day_Simple_Moving_Average",
    "Kaggle_Distance_from_50_Day_Simple_Moving_Average",
    "Kaggle_Distance_from_200_Day_Simple_Moving_Average",
    "Kaggle_52_Week_trading_range_low",
    "Kaggle_52_Week_trading_range_high",
    "Kaggle_Distance_from_52_Week_High",
    "Kaggle_Distance_from_52_Week_Low",
    "Kaggle_Relative_Strength_Index",
    "Kaggle_Relative_volume",
    "Kaggle_Average_volume_3_month",
    "Kaggle_Volume",
    "Kaggle_Average_True_Range_14",
    "Kaggle_Volatility_Week_pct",
    "Kaggle_Volatility_Month_pct",
]


def clean_kaggle_numeric_features(df: pd.DataFrame) -> list[str]:
    kaggle_numeric = numeric_columns(df, "Kaggle_")
    excluded = set(KAGGLE_MARKET_SNAPSHOT_EXCLUSIONS + KAGGLE_STATUS_FEATURES)
    return [column for column in kaggle_numeric if column not in excluded]


def build_clean_feature_sets(df: pd.DataFrame) -> dict[str, tuple[list[str], list[str]]]:
    esg = existing_columns(df, ESG_FEATURES)
    industry = existing_columns(df, INDUSTRY_FEATURES)
    panel_numeric = numeric_columns(df, "Panel_")
    clean_kaggle_numeric = clean_kaggle_numeric_features(df)
    panel_status = existing_columns(df, PANEL_STATUS_FEATURES)
    kaggle_status = existing_columns(df, KAGGLE_STATUS_FEATURES)

    return {
        "Industry only": ([], industry),
        "ESG only": (esg, []),
        "ESG + industry": (esg, industry),
        "Panel history only": (panel_numeric, panel_status),
        "Clean Kaggle fundamentals only": (clean_kaggle_numeric, kaggle_status),
        "ESG + industry + panel history": (esg + panel_numeric, industry + panel_status),
        "ESG + industry + clean Kaggle fundamentals": (
            esg + clean_kaggle_numeric,
            industry + kaggle_status,
        ),
        "Clean ultimate all": (
            esg + panel_numeric + clean_kaggle_numeric,
            industry + panel_status + kaggle_status,
        ),
    }


def train_clean_ultimate_models() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    df = pd.read_csv(INPUT_CSV)
    df = df[df[TARGET_COLUMN].notna()].copy()
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

    feature_sets = build_clean_feature_sets(df)
    
    # Keep model capacity modest to reduce overfitting.
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            C=0.5, # 加入 L2 正規化，防呆
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=3, # 從 5 降到 3
            min_samples_leaf=15, # 從 10 提高到 15
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, # 從 300 降到 200
            max_depth=5, # 從 7 降到 5
            min_samples_leaf=10, # 從 6 提高到 10
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    }

    y = df[TARGET_COLUMN]
    rows: list[dict] = []
    best_rf_model: Pipeline | None = None
    best_rf_score = -1.0
    best_rf_feature_set = ""
    best_x_test: pd.DataFrame | None = None
    best_y_test: pd.Series | None = None

    print(f"Loaded {len(df)} usable rows from {INPUT_CSV}")
    print(f"Excluded market snapshot columns: {len(KAGGLE_MARKET_SNAPSHOT_EXCLUSIONS)}")

    # Remove target-like fields to reduce data leakage risk.
    LEAKAGE_KEYWORDS = ["return", "beat", "price", "performance", "target", "sp500"]

    for feature_set_name, (raw_numeric, raw_categorical) in feature_sets.items():
        # 清除任何跟答案有關的特徵
        numeric_features = [f for f in raw_numeric if f != TARGET_COLUMN and not any(kw in f.lower() for kw in LEAKAGE_KEYWORDS)]
        categorical_features = [f for f in raw_categorical if f != TARGET_COLUMN and not any(kw in f.lower() for kw in LEAKAGE_KEYWORDS)]
        features = numeric_features + categorical_features
        
        x = df[features]
        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=0.25,
            random_state=RANDOM_STATE,
            stratify=y,
        )

        print(f"\n=== {feature_set_name} ===")
        print(
            f"Numeric features: {len(numeric_features)}, "
            f"Categorical features: {len(categorical_features)}"
        )

        for model_name, classifier in models.items():
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
                    ("classifier", clone(classifier)),
                ]
            )
            pipeline.fit(x_train, y_train)

            metrics = evaluate_model(
                feature_set_name=feature_set_name,
                model_name=model_name,
                model=pipeline,
                x_test=x_test,
                y_test=y_test,
                train_rows=len(x_train),
                numeric_features=numeric_features,
                categorical_features=categorical_features,
            )
            rows.append(metrics)
            print(
                "{model}: Accuracy={Accuracy:.3f}, BalancedAccuracy={BalancedAccuracy:.3f}, "
                "F1={F1:.3f}, ROC_AUC={ROC_AUC:.3f}".format(
                    model=model_name,
                    **metrics,
                )
            )

            if model_name == "Random Forest" and metrics["ROC_AUC"] > best_rf_score:
                best_rf_score = metrics["ROC_AUC"]
                best_rf_model = pipeline
                best_rf_feature_set = feature_set_name
                best_x_test = x_test
                best_y_test = y_test

    results_df = pd.DataFrame(rows).sort_values(
        ["ROC_AUC", "F1", "BalancedAccuracy", "Accuracy"],
        ascending=False,
    )
    results_path = save_csv_with_fallback(results_df, RESULTS_CSV)
    print(f"\nSaved clean model results to: {results_path}")
    print("\nTop clean model results")
    print(results_df.head(12).to_string(index=False))

    if best_rf_model is None or best_x_test is None or best_y_test is None:
        return

    # Save frontend-facing clean models and raw prediction data.
    target_fs = "Clean ultimate all"
    if target_fs in feature_sets:
        raw_numeric, raw_categorical = feature_sets[target_fs]
        
        # 再次過濾防漏
        numeric_features = [f for f in raw_numeric if f != TARGET_COLUMN and not any(kw in f.lower() for kw in LEAKAGE_KEYWORDS)]
        categorical_features = [f for f in raw_categorical if f != TARGET_COLUMN and not any(kw in f.lower() for kw in LEAKAGE_KEYWORDS)]
        features = numeric_features + categorical_features
        
        x_fs = df[features]
        x_train_fs, x_test_fs, y_train_fs, y_test_fs = train_test_split(
            x_fs, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
        )
        
        # 建立預測大底稿 DataFrame
        raw_pred_df = pd.DataFrame({"y_true": y_test_fs.astype(int).tolist()})
        model_feature_sets = {
            "Logistic Regression": "ESG + industry",
            "Decision Tree": target_fs,
            "Random Forest": target_fs,
        }

        for model_name, classifier in models.items():
            selected_feature_set = model_feature_sets.get(model_name, target_fs)
            if selected_feature_set not in feature_sets:
                print(f"Skipping {model_name}: missing feature set {selected_feature_set}")
                continue

            raw_numeric_model, raw_categorical_model = feature_sets[selected_feature_set]
            numeric_features = [
                f for f in raw_numeric_model
                if f != TARGET_COLUMN and not any(kw in f.lower() for kw in LEAKAGE_KEYWORDS)
            ]
            categorical_features = [
                f for f in raw_categorical_model
                if f != TARGET_COLUMN and not any(kw in f.lower() for kw in LEAKAGE_KEYWORDS)
            ]
            features = numeric_features + categorical_features
            x_fs = df[features]
            x_train_fs, x_test_fs, y_train_fs, y_test_fs = train_test_split(
                x_fs, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
            )

            print(
                f"Saving {model_name} with feature set: {selected_feature_set} "
                f"({len(numeric_features)} numeric, {len(categorical_features)} categorical)"
            )

            # 建立該模型的實體 Pipeline 並訓練
            pipeline_fs = Pipeline(steps=[
                ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
                ("classifier", clone(classifier)),
            ])
            pipeline_fs.fit(x_train_fs, y_train_fs)

            # 1. 儲存獨立模型實體 pkl 檔案
            safe_model_name = model_name.lower().replace(" ", "_")
            model_pkl_path = RESULTS_DIR / f"clean_ultimate_{safe_model_name}_model.pkl"
            joblib.dump(pipeline_fs, model_pkl_path)
            print(f"[OK] Model saved to: {model_pkl_path}")

            # 2. 抽取測試集的預測勝率與預測結果
            probs = pipeline_fs.predict_proba(x_test_fs)[:, 1]
            preds = pipeline_fs.predict(x_test_fs).astype(int)
            raw_pred_df[f"{safe_model_name}_probs"] = probs.tolist()
            raw_pred_df[f"{safe_model_name}_preds"] = preds.tolist()

            # 3. 獨立導出各模型特徵影響度數據，供前端全動態圖表讀取
            try:
                feature_names_fs = get_feature_names(pipeline_fs)
                clf_step = pipeline_fs.named_steps["classifier"]
                if hasattr(clf_step, "feature_importances_"):
                    importances_fs = clf_step.feature_importances_
                elif hasattr(clf_step, "coef_"):
                    importances_fs = np.abs(clf_step.coef_[0])
                else:
                    importances_fs = np.zeros(len(feature_names_fs))

                imp_df = pd.DataFrame({"Feature": feature_names_fs, "Importance": importances_fs})
                imp_df.insert(0, "FeatureSet", selected_feature_set)
                save_csv_with_fallback(imp_df, RESULTS_DIR / f"feature_importance_clean_{safe_model_name}.csv")
            except Exception as e:
                print(f"[WARN] Could not export feature importance CSV for {model_name}: {e}")

        # 4. 將三模型在測試集的預測矩陣寫入專屬對接 CSV
        raw_matrix_path = RESULTS_DIR / "clean_three_models_raw_predictions.csv"
        raw_pred_df.to_csv(raw_matrix_path, index=False)
        print(f"[OK] Three-model raw prediction matrix saved to: {raw_matrix_path}")

    # ===================================================================
    # 後續保留：維持原本 Random Forest 隊長的圖表與 pkl 做相容與備援備降
    # ===================================================================
    MODEL_PKL_PATH = RESULTS_DIR / "ultimate_2024_clean_model.pkl"
    joblib.dump(best_rf_model, MODEL_PKL_PATH)
    print(f"[OK] Leader model saved to: {MODEL_PKL_PATH}")

    feature_names = get_feature_names(best_rf_model)
    importances = best_rf_model.named_steps["classifier"].feature_importances_
    importance_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(50)
    )
    importance_df.insert(0, "FeatureSet", best_rf_feature_set)
    importance_path = save_csv_with_fallback(importance_df, FEATURE_IMPORTANCE_CSV)

    predictions = best_rf_model.predict(best_x_test)
    matrix = confusion_matrix(best_y_test, predictions)
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Not Beat", "Beat"],
    )
    display.plot(cmap="Blues", values_format="d")
    plt.title(f"Clean Ultimate Random Forest ({best_rf_feature_set})")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PNG, dpi=150)
    plt.close()

    probabilities = best_rf_model.predict_proba(best_x_test)[:, 1]
    
    plot_roc_curve(best_y_test, probabilities, "Clean Ultimate Random Forest", RESULTS_DIR / f"{CONFUSION_MATRIX_PNG.stem}_roc.png")
    plot_prediction_distribution(best_y_test, probabilities, "Clean Ultimate Random Forest", RESULTS_DIR / f"{CONFUSION_MATRIX_PNG.stem}_prob_dist.png")
    plot_feature_importance(importance_df, "Clean Ultimate Random Forest", RESULTS_DIR / f"{CONFUSION_MATRIX_PNG.stem}_feat_imp.png")

    print(f"Saved clean feature importance to: {importance_path}")
    print(f"Saved clean confusion matrix to: {CONFUSION_MATRIX_PNG}")


if __name__ == "__main__":
    train_clean_ultimate_models()
