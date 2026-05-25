# 使用 2024 ESG 與產業特徵訓練分類模型，比較 Logistic Regression 與 Random Forest 的預測表現。
from __future__ import annotations

import joblib
from utils_plot import plot_roc_curve, plot_feature_importance, plot_prediction_distribution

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
import joblib

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

INPUT_CSV = PROCESSED_DATA_DIR / "ml_dataset_2024.csv"
RESULTS_CSV = RESULTS_DIR / "model_results_2024.csv"
FEATURE_IMPORTANCE_CSV = RESULTS_DIR / "random_forest_feature_importance_2024.csv"
CONFUSION_MATRIX_PNG = RESULTS_DIR / "confusion_matrix_random_forest_2024.png"

TARGET_COLUMN = "Beat_SP500_2024"
RANDOM_STATE = 42


NUMERIC_FEATURES = [
    "ESG Score",
    "Governance Score",
    "Environment Score",
    "Social Score",
]

CATEGORICAL_FEATURES = [
    "Sector",
    "SubIndustry",
]


def save_csv_with_fallback(df: pd.DataFrame, output_path: Path) -> Path:
    try:
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
        return output_path
    except PermissionError:
        fallback_path = output_path.with_name(f"{output_path.stem}_new{output_path.suffix}")
        df.to_csv(fallback_path, index=False, encoding="utf-8-sig")
        print(f"Could not write {output_path}; saved to {fallback_path} instead.")
        return fallback_path


def build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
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


def evaluate_model(name: str, model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> dict:
    predictions = model.predict(x_test)

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(x_test)[:, 1]
        roc_auc = roc_auc_score(y_test, probabilities)
    else:
        roc_auc = np.nan

    return {
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1": f1_score(y_test, predictions, zero_division=0),
        "ROC_AUC": roc_auc,
    }


def get_feature_names(model: Pipeline, numeric_features: list[str], categorical_features: list[str]) -> list[str]:
    preprocessor = model.named_steps["preprocessor"]
    feature_names = list(numeric_features)

    if categorical_features:
        onehot = preprocessor.named_transformers_["cat"].named_steps["onehot"]
        feature_names.extend(onehot.get_feature_names_out(categorical_features).tolist())

    return feature_names


def train_models() -> None:
    df = pd.read_csv(INPUT_CSV)
    df = df[df[TARGET_COLUMN].notna()].copy()
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

    feature_sets = {
        "ESG scores only": (NUMERIC_FEATURES, []),
        "ESG scores + industry": (NUMERIC_FEATURES, CATEGORICAL_FEATURES),
    }

    y = df[TARGET_COLUMN]
    print(f"Loaded {len(df)} usable rows from {INPUT_CSV}")
    print("Target distribution:")
    print(y.value_counts().sort_index().to_string())

    results: list[dict] = []
    best_rf_model: Pipeline | None = None
    best_rf_features: tuple[list[str], list[str]] | None = None
    best_rf_f1 = -1.0
    best_x_test: pd.DataFrame | None = None
    best_y_test: pd.Series | None = None

    for feature_set_name, (numeric_features, categorical_features) in feature_sets.items():
        features = numeric_features + categorical_features
        x = df[features]

        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=0.25,
            random_state=RANDOM_STATE,
            stratify=y,
        )

        preprocessor = build_preprocessor(numeric_features, categorical_features)

        models = {
            "Logistic Regression": LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=300,
                max_depth=5,
                min_samples_leaf=8,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
        }

        for model_name, classifier in models.items():
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("classifier", classifier),
                ]
            )
            pipeline.fit(x_train, y_train)
          
            display_name = f"{model_name} ({feature_set_name})"
            metrics = evaluate_model(display_name, pipeline, x_test, y_test)
            results.append(metrics)

            print(f"\n{display_name}")
            print(classification_report(y_test, pipeline.predict(x_test), zero_division=0))

            if model_name == "Random Forest" and metrics["F1"] > best_rf_f1:
                best_rf_f1 = metrics["F1"]
                best_rf_model = pipeline
                best_rf_features = (numeric_features, categorical_features)
                best_x_test = x_test
                best_y_test = y_test

    results_df = pd.DataFrame(results).sort_values("F1", ascending=False)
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
    plt.title("Random Forest Confusion Matrix")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PNG, dpi=150)
    plt.close()

    # Save diagnostic plots.
    probabilities = best_rf_model.predict_proba(best_x_test)[:, 1]
    
    plot_roc_curve(best_y_test, probabilities, "Random Forest", RESULTS_DIR / f"{CONFUSION_MATRIX_PNG.stem}_roc.png")
    plot_prediction_distribution(best_y_test, probabilities, "Random Forest", RESULTS_DIR / f"{CONFUSION_MATRIX_PNG.stem}_prob_dist.png")
    plot_feature_importance(importance_df, "Random Forest", RESULTS_DIR / f"{CONFUSION_MATRIX_PNG.stem}_feat_imp.png")


    # === 把最強的模型存成 pkl 檔給後端用 ===
    model_save_path = RESULTS_DIR / "best_rf_model.pkl"
    joblib.dump(best_rf_model, model_save_path)
    print(f"模型打包成功！已經存到：{model_save_path}")

    print(f"Saved feature importance to: {importance_path}")
    print(f"Saved confusion matrix to: {CONFUSION_MATRIX_PNG}")


if __name__ == "__main__":
    train_models()
