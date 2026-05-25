# 對 clean ultimate 模型做 5-fold cross-validation，產生每折結果與摘要供報告比較。
from __future__ import annotations

import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from train_ultimate_model_2024 import (
    INPUT_CSV,
    RANDOM_STATE,
    RESULTS_DIR,
    TARGET_COLUMN,
    build_preprocessor,
    save_csv_with_fallback,
)
from train_ultimate_model_2024_clean import build_clean_feature_sets


FOLD_RESULTS_CSV = RESULTS_DIR / "cross_validation_ultimate_2024_clean_folds.csv"
SUMMARY_CSV = RESULTS_DIR / "cross_validation_ultimate_2024_clean_summary.csv"
LEAKAGE_KEYWORDS = ["return", "beat", "price", "performance", "target", "sp500"]


def build_models() -> dict[str, object]:
    return {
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


def calculate_fold_metrics(
    y_true: pd.Series,
    predictions,
    probabilities,
) -> dict:
    return {
        "Accuracy": accuracy_score(y_true, predictions),
        "BalancedAccuracy": balanced_accuracy_score(y_true, predictions),
        "Precision": precision_score(y_true, predictions, zero_division=0),
        "Recall": recall_score(y_true, predictions, zero_division=0),
        "F1": f1_score(y_true, predictions, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, probabilities),
    }


def run_cross_validation() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(INPUT_CSV)
    df = df[df[TARGET_COLUMN].notna()].copy()
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

    feature_sets = build_clean_feature_sets(df)
    models = build_models()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    y = df[TARGET_COLUMN]

    fold_rows: list[dict] = []

    for feature_set_name, (raw_numeric, raw_categorical) in feature_sets.items():
        numeric_features = [
            feature
            for feature in raw_numeric
            if feature != TARGET_COLUMN
            and not any(keyword in feature.lower() for keyword in LEAKAGE_KEYWORDS)
        ]
        categorical_features = [
            feature
            for feature in raw_categorical
            if feature != TARGET_COLUMN
            and not any(keyword in feature.lower() for keyword in LEAKAGE_KEYWORDS)
        ]
        features = numeric_features + categorical_features
        x = df[features]

        for model_name, classifier in models.items():
            for fold_index, (train_index, test_index) in enumerate(cv.split(x, y), start=1):
                x_train = x.iloc[train_index]
                x_test = x.iloc[test_index]
                y_train = y.iloc[train_index]
                y_test = y.iloc[test_index]

                pipeline = Pipeline(
                    steps=[
                        (
                            "preprocessor",
                            build_preprocessor(numeric_features, categorical_features),
                        ),
                        ("classifier", clone(classifier)),
                    ]
                )
                pipeline.fit(x_train, y_train)

                predictions = pipeline.predict(x_test)
                probabilities = pipeline.predict_proba(x_test)[:, 1]
                metrics = calculate_fold_metrics(y_test, predictions, probabilities)

                fold_rows.append(
                    {
                        "FeatureSet": feature_set_name,
                        "Model": model_name,
                        "Fold": fold_index,
                        "TrainRows": len(x_train),
                        "TestRows": len(x_test),
                        "NumericFeatures": len(numeric_features),
                        "CategoricalFeatures": len(categorical_features),
                        **metrics,
                    }
                )

    fold_df = pd.DataFrame(fold_rows)

    metric_columns = [
        "Accuracy",
        "BalancedAccuracy",
        "Precision",
        "Recall",
        "F1",
        "ROC_AUC",
    ]
    summary_df = (
        fold_df.groupby(
            ["FeatureSet", "Model", "NumericFeatures", "CategoricalFeatures"],
            as_index=False,
        )[metric_columns]
        .agg(["mean", "std"])
    )
    summary_df.columns = [
        "_".join(column).strip("_") for column in summary_df.columns.to_flat_index()
    ]
    summary_df = summary_df.sort_values(
        ["ROC_AUC_mean", "F1_mean", "BalancedAccuracy_mean"],
        ascending=False,
    )

    return fold_df, summary_df


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)

    fold_df, summary_df = run_cross_validation()
    fold_path = save_csv_with_fallback(fold_df, FOLD_RESULTS_CSV)
    summary_path = save_csv_with_fallback(summary_df, SUMMARY_CSV)

    print(f"Saved fold-level cross-validation results to: {fold_path}")
    print(f"Saved cross-validation summary to: {summary_path}")
    print("\nTop cross-validation summary")
    print(summary_df.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
