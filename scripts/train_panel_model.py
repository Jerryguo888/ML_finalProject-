from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

INPUT_CSV = PROCESSED_DATA_DIR / "panel_dataset_2019_2022.csv"
RESULTS_CSV = RESULTS_DIR / "model_results_panel.csv"
FEATURE_IMPORTANCE_CSV = RESULTS_DIR / "feature_importance_panel.csv"
CONFUSION_MATRIX_PNG = RESULTS_DIR / "confusion_matrix_panel_random_forest.png"

TARGET_COLUMN = "Beat_SP500_NextYear"
RANDOM_STATE = 42

SCORE_FEATURES = ["e_score", "s_score", "g_score", "total_score"]
YEAR_FEATURES = ["SourceYear"]
INDUSTRY_FEATURES = ["Sector", "SubIndustry"]


def save_csv_with_fallback(df: pd.DataFrame, output_path: Path) -> Path:
    try:
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
        return output_path
    except PermissionError:
        fallback_path = output_path.with_name(f"{output_path.stem}_new{output_path.suffix}")
        df.to_csv(fallback_path, index=False, encoding="utf-8-sig")
        print(f"Could not write {output_path}; saved to {fallback_path} instead.")
        return fallback_path


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    """建立資料前處理流程。

    機器學習模型只能吃數字，所以我們要先處理缺失值、標準化數值欄位，
    並把產業類別欄位轉成 one-hot encoding。
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )


def evaluate_model(
    model_name: str,
    feature_set_name: str,
    model: Pipeline,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    predictions = model.predict(x_test)

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(x_test)[:, 1]
        roc_auc = roc_auc_score(y_test, probabilities)
    else:
        roc_auc = np.nan

    return {
        "FeatureSet": feature_set_name,
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1": f1_score(y_test, predictions, zero_division=0),
        "ROC_AUC": roc_auc,
    }


def get_feature_names(
    model: Pipeline,
    numeric_features: list[str],
    categorical_features: list[str],
) -> list[str]:
    preprocessor = model.named_steps["preprocessor"]
    feature_names = list(numeric_features)

    if categorical_features:
        onehot = preprocessor.named_transformers_["cat"].named_steps["onehot"]
        feature_names.extend(onehot.get_feature_names_out(categorical_features).tolist())

    return feature_names


def train_panel_models() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)

    df = pd.read_csv(INPUT_CSV)

    # 目標欄位為空代表 Yahoo Finance 沒有抓到可用股價，不能拿來訓練。
    df = df[df[TARGET_COLUMN].notna()].copy()
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

    feature_sets = {
        "B1 ESG text scores": (SCORE_FEATURES, []),
        "B1 ESG text scores + year": (SCORE_FEATURES + YEAR_FEATURES, []),
        "B2 ESG text scores + industry": (SCORE_FEATURES, INDUSTRY_FEATURES),
        "B2 ESG text scores + year + industry": (
            SCORE_FEATURES + YEAR_FEATURES,
            INDUSTRY_FEATURES,
        ),
    }

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=8,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    }

    y = df[TARGET_COLUMN]
    print(f"Loaded {len(df)} usable rows from {INPUT_CSV}")
    print("\nTarget distribution:")
    print(y.value_counts().sort_index().rename_axis(TARGET_COLUMN).to_string())

    results: list[dict] = []
    best_rf_model: Pipeline | None = None
    best_rf_features: tuple[list[str], list[str]] | None = None
    best_rf_score = -1.0
    best_x_test: pd.DataFrame | None = None
    best_y_test: pd.Series | None = None

    for feature_set_name, (numeric_features, categorical_features) in feature_sets.items():
        features = numeric_features + categorical_features
        x = df[features]

        # stratify=y 讓 train/test 的 0/1 比例接近，避免測試集剛好太偏。
        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=0.25,
            random_state=RANDOM_STATE,
            stratify=y,
        )

        for model_name, classifier in models.items():
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
                    ("classifier", classifier),
                ]
            )
            pipeline.fit(x_train, y_train)

            metrics = evaluate_model(
                model_name=model_name,
                feature_set_name=feature_set_name,
                model=pipeline,
                x_test=x_test,
                y_test=y_test,
            )
            results.append(metrics)

            display_name = f"{model_name} ({feature_set_name})"
            print(f"\n{display_name}")
            print(classification_report(y_test, pipeline.predict(x_test), zero_division=0))

            # 用 ROC_AUC 挑 Random Forest，是因為它比較像「排序能力」：
            # 模型能不能把比較可能打敗 S&P 500 的公司排在前面。
            if model_name == "Random Forest" and metrics["ROC_AUC"] > best_rf_score:
                best_rf_score = metrics["ROC_AUC"]
                best_rf_model = pipeline
                best_rf_features = (numeric_features, categorical_features)
                best_x_test = x_test
                best_y_test = y_test

    results_df = pd.DataFrame(results).sort_values(
        ["ROC_AUC", "F1", "Accuracy"],
        ascending=False,
    )
    results_path = save_csv_with_fallback(results_df, RESULTS_CSV)

    print("\nModel comparison")
    print(results_df.to_string(index=False))
    print(f"\nSaved model results to: {results_path}")

    if best_rf_model is None or best_rf_features is None or best_x_test is None or best_y_test is None:
        return

    numeric_features, categorical_features = best_rf_features
    feature_names = get_feature_names(best_rf_model, numeric_features, categorical_features)
    importances = best_rf_model.named_steps["classifier"].feature_importances_
    importance_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(30)
    )
    importance_path = save_csv_with_fallback(importance_df, FEATURE_IMPORTANCE_CSV)

    predictions = best_rf_model.predict(best_x_test)
    matrix = confusion_matrix(best_y_test, predictions)
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Not Beat", "Beat"],
    )
    display.plot(cmap="Blues", values_format="d")
    plt.title("Panel Random Forest Confusion Matrix")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PNG, dpi=150)
    plt.close()

    print(f"Saved feature importance to: {importance_path}")
    print(f"Saved confusion matrix to: {CONFUSION_MATRIX_PNG}")


if __name__ == "__main__":
    train_panel_models()
