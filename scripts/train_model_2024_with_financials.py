# 使用 2024 ESG、產業與財務特徵訓練延伸模型，評估加入財務資訊後是否改善預測。
from __future__ import annotations
from ML_FinalProject.scripts.utils_plot import plot_roc_curve, plot_feature_importance, plot_prediction_distribution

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


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

INPUT_CSV = PROCESSED_DATA_DIR / "ml_dataset_2024_with_financials.csv"
RESULTS_CSV = RESULTS_DIR / "model_results_2024_with_financials.csv"
FEATURE_IMPORTANCE_CSV = RESULTS_DIR / "feature_importance_2024_with_financials.csv"
CONFUSION_MATRIX_PNG = RESULTS_DIR / "confusion_matrix_2024_with_financials.png"

TARGET_COLUMN = "Beat_SP500_2024"
RANDOM_STATE = 42

ESG_FEATURES = [
    "ESG Score",
    "Governance Score",
    "Environment Score",
    "Social Score",
]

FINANCIAL_FEATURES = [
    "marketCap",
    "enterpriseValue",
    "trailingPE",
    "forwardPE",
    "priceToBook",
    "profitMargins",
    "operatingMargins",
    "grossMargins",
    "returnOnEquity",
    "returnOnAssets",
    "debtToEquity",
    "currentRatio",
    "quickRatio",
    "revenueGrowth",
    "earningsGrowth",
    "totalRevenue",
    "revenuePerShare",
    "ebitda",
    "netIncomeToCommon",
    "freeCashflow",
    "operatingCashflow",
    "totalCash",
    "totalDebt",
    "bookValue",
    "beta",
    "dividendYield",
    "payoutRatio",
    "heldPercentInstitutions",
]

INDUSTRY_FEATURES = [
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
    probabilities = model.predict_proba(x_test)[:, 1]

    return {
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1": f1_score(y_test, predictions, zero_division=0),
        "ROC_AUC": roc_auc_score(y_test, probabilities),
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

    available_financial_features = [
        feature for feature in FINANCIAL_FEATURES if feature in df.columns
    ]

    feature_sets = {
        "ESG only": (ESG_FEATURES, []),
        "Financial only": (available_financial_features, []),
        "ESG + industry": (ESG_FEATURES, INDUSTRY_FEATURES),
        "ESG + financial + industry": (
            ESG_FEATURES + available_financial_features,
            INDUSTRY_FEATURES,
        ),
    }

    y = df[TARGET_COLUMN]
    print(f"Loaded {len(df)} usable rows from {INPUT_CSV}")
    print("Target distribution:")
    print(y.value_counts().sort_index().to_string())

    results: list[dict] = []
    best_model: Pipeline | None = None
    best_features: tuple[list[str], list[str]] | None = None
    best_f1 = -1.0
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

        models = {
            "Logistic Regression": LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=400,
                max_depth=5,
                min_samples_leaf=8,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
        }

        for model_name, classifier in models.items():
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
                    ("classifier", classifier),
                ]
            )
            pipeline.fit(x_train, y_train)

            display_name = f"{model_name} ({feature_set_name})"
            metrics = evaluate_model(display_name, pipeline, x_test, y_test)
            results.append(metrics)

            print(f"\n{display_name}")
            print(classification_report(y_test, pipeline.predict(x_test), zero_division=0))

            if model_name == "Random Forest" and metrics["F1"] > best_f1:
                best_f1 = metrics["F1"]
                best_model = pipeline
                best_features = (numeric_features, categorical_features)
                best_x_test = x_test
                best_y_test = y_test

    results_df = pd.DataFrame(results).sort_values("F1", ascending=False)
    results_path = save_csv_with_fallback(results_df, RESULTS_CSV)

    print("\nModel comparison")
    print(results_df.to_string(index=False))
    print(f"\nSaved model results to: {results_path}")

    if best_model is None or best_features is None or best_x_test is None or best_y_test is None:
        return

    numeric_features, categorical_features = best_features
    feature_names = get_feature_names(best_model, numeric_features, categorical_features)
    importances = best_model.named_steps["classifier"].feature_importances_
    importance_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(40)
    )
    importance_path = save_csv_with_fallback(importance_df, FEATURE_IMPORTANCE_CSV)

    predictions = best_model.predict(best_x_test)
    matrix = confusion_matrix(best_y_test, predictions)
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Not Beat", "Beat"],
    )
    display.plot(cmap="Blues", values_format="d")
    plt.title("Best Random Forest Confusion Matrix")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PNG, dpi=150)
    plt.close()

    # Save diagnostic plots.
    probabilities = best_model.predict_proba(best_x_test)[:, 1]
    
    plot_roc_curve(best_y_test, probabilities, "Best Random Forest", RESULTS_DIR / f"{CONFUSION_MATRIX_PNG.stem}_roc.png")
    plot_prediction_distribution(best_y_test, probabilities, "Best Random Forest", RESULTS_DIR / f"{CONFUSION_MATRIX_PNG.stem}_prob_dist.png")
    plot_feature_importance(importance_df, "Best Random Forest", RESULTS_DIR / f"{CONFUSION_MATRIX_PNG.stem}_feat_imp.png")



    print(f"Saved feature importance to: {importance_path}")
    print(f"Saved confusion matrix to: {CONFUSION_MATRIX_PNG}")


if __name__ == "__main__":
    train_models()
