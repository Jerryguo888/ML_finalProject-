# 使用最終整合資料集訓練含完整 Kaggle 市場欄位的 ultimate 模型，作為探索性比較版本。
from __future__ import annotations
from utils_plot import plot_roc_curve, plot_feature_importance, plot_prediction_distribution
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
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

INPUT_CSV = PROCESSED_DATA_DIR / "ultimate_dataset_2024.csv"
RESULTS_CSV = RESULTS_DIR / "model_results_ultimate_2024.csv"
FEATURE_IMPORTANCE_CSV = RESULTS_DIR / "feature_importance_ultimate_2024.csv"
CONFUSION_MATRIX_PNG = RESULTS_DIR / "confusion_matrix_ultimate_2024.png"

TARGET_COLUMN = "Beat_SP500_2024"
RANDOM_STATE = 42

ESG_FEATURES = [
    "ESG Score",
    "Governance Score",
    "Environment Score",
    "Social Score",
]
INDUSTRY_FEATURES = ["Sector", "SubIndustry"]
PANEL_STATUS_FEATURES = ["PanelMergeStatus"]
KAGGLE_STATUS_FEATURES = ["Kaggle_Major_index_membership", "KaggleMergeStatus"]

# These columns are identifiers, dates, target fields, or direct 2024 outcome columns.
# Keeping them out prevents the model from seeing information too close to the answer.
EXCLUDED_FEATURES = {
    "Ticker",
    "Company",
    "DateAdded",
    "Founded",
    "ESG Score Date",
    "ESG Status",
    "CEO Gender",
    "Year",
    "YahooTicker",
    "Status",
    "TradingDays",
    "FirstTradeDate",
    "LastTradeDate",
    "FirstClose",
    "LastClose",
    "Return_2024",
    "SP500_Return_2024",
    TARGET_COLUMN,
    "Kaggle_Earnings_date_br",
}


def save_csv_with_fallback(df: pd.DataFrame, output_path: Path) -> Path:
    try:
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
        return output_path
    except PermissionError:
        fallback_path = output_path.with_name(f"{output_path.stem}_new{output_path.suffix}")
        df.to_csv(fallback_path, index=False, encoding="utf-8-sig")
        print(f"Could not write {output_path}; saved to {fallback_path} instead.")
        return fallback_path


def existing_columns(df: pd.DataFrame, columns: list[str]) -> list[str]:
    return [column for column in columns if column in df.columns]


def numeric_columns(df: pd.DataFrame, prefix: str) -> list[str]:
    columns = []
    for column in df.columns:
        if not column.startswith(prefix) or column in EXCLUDED_FEATURES:
            continue
        if pd.api.types.is_numeric_dtype(df[column]):
            columns.append(column)
    return columns


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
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
    feature_set_name: str,
    model_name: str,
    model: Pipeline,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    train_rows: int,
    numeric_features: list[str],
    categorical_features: list[str],
) -> dict:
    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1]

    return {
        "FeatureSet": feature_set_name,
        "Model": model_name,
        "TrainRows": train_rows,
        "TestRows": len(x_test),
        "NumericFeatures": len(numeric_features),
        "CategoricalFeatures": len(categorical_features),
        "Accuracy": accuracy_score(y_test, predictions),
        "BalancedAccuracy": balanced_accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1": f1_score(y_test, predictions, zero_division=0),
        "ROC_AUC": roc_auc_score(y_test, probabilities),
    }


def get_feature_names(model: Pipeline) -> list[str]:
    preprocessor = model.named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out().tolist()
    return [
        name.removeprefix("num__").removeprefix("cat__")
        for name in feature_names
    ]


def build_feature_sets(df: pd.DataFrame) -> dict[str, tuple[list[str], list[str]]]:
    esg = existing_columns(df, ESG_FEATURES)
    industry = existing_columns(df, INDUSTRY_FEATURES)
    panel_numeric = numeric_columns(df, "Panel_")
    kaggle_numeric = numeric_columns(df, "Kaggle_")
    kaggle_numeric = [
        column for column in kaggle_numeric if column not in KAGGLE_STATUS_FEATURES
    ]
    panel_status = existing_columns(df, PANEL_STATUS_FEATURES)
    kaggle_status = existing_columns(df, KAGGLE_STATUS_FEATURES)

    return {
        "Industry only": ([], industry),
        "ESG only": (esg, []),
        "ESG + industry": (esg, industry),
        "Panel history only": (panel_numeric, panel_status),
        "Kaggle snapshot only": (kaggle_numeric, kaggle_status),
        "ESG + industry + panel history": (esg + panel_numeric, industry + panel_status),
        "ESG + industry + Kaggle snapshot": (
            esg + kaggle_numeric,
            industry + kaggle_status,
        ),
        "Ultimate all": (
            esg + panel_numeric + kaggle_numeric,
            industry + panel_status + kaggle_status,
        ),
    }


def train_ultimate_models() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)

    df = pd.read_csv(INPUT_CSV)
    df = df[df[TARGET_COLUMN].notna()].copy()
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

    feature_sets = build_feature_sets(df)
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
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
            max_depth=7,
            min_samples_leaf=6,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    }

    y = df[TARGET_COLUMN]
    results: list[dict] = []
    best_rf_model: Pipeline | None = None
    best_rf_score = -1.0
    best_rf_feature_set = ""
    best_x_test: pd.DataFrame | None = None
    best_y_test: pd.Series | None = None

    print(f"Loaded {len(df)} usable rows from {INPUT_CSV}")
    print("\nTarget distribution")
    print(y.value_counts().sort_index().rename_axis(TARGET_COLUMN).to_string())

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
            results.append(metrics)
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

    results_df = pd.DataFrame(results).sort_values(
        ["ROC_AUC", "F1", "BalancedAccuracy", "Accuracy"],
        ascending=False,
    )
    results_path = save_csv_with_fallback(results_df, RESULTS_CSV)
    print(f"\nSaved model results to: {results_path}")
    print("\nTop model results")
    print(results_df.head(12).to_string(index=False))

    if best_rf_model is None or best_x_test is None or best_y_test is None:
        return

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
    plt.title(f"Ultimate Random Forest Confusion Matrix ({best_rf_feature_set})")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PNG, dpi=150)
    plt.close()

    # Save diagnostic plots.
    probabilities = best_rf_model.predict_proba(best_x_test)[:, 1]
    
    plot_roc_curve(best_y_test, probabilities, "Ultimate Random Forest", RESULTS_DIR / f"{CONFUSION_MATRIX_PNG.stem}_roc.png")
    plot_prediction_distribution(best_y_test, probabilities, "Ultimate Random Forest", RESULTS_DIR / f"{CONFUSION_MATRIX_PNG.stem}_prob_dist.png")
    plot_feature_importance(importance_df, "Ultimate Random Forest", RESULTS_DIR / f"{CONFUSION_MATRIX_PNG.stem}_feat_imp.png")


    print(f"Saved feature importance to: {importance_path}")
    print(f"Saved confusion matrix to: {CONFUSION_MATRIX_PNG}")


if __name__ == "__main__":
    train_ultimate_models()
