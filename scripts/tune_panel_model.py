# 針對 panel 模型進行門檻調整與交叉驗證，尋找更適合不平衡分類的決策設定。
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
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
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from train_panel_model import (
    CHANGE_FEATURES,
    INDUSTRY_FEATURES,
    INPUT_CSV,
    RANDOM_STATE,
    RESULTS_DIR,
    SCORE_FEATURES,
    TARGET_COLUMN,
    YEAR_FEATURES,
    add_change_features,
    build_preprocessor,
    save_csv_with_fallback,
)


THRESHOLD_TUNING_CSV = RESULTS_DIR / "threshold_tuning_panel.csv"
TUNED_RESULTS_CSV = RESULTS_DIR / "model_results_panel_tuned.csv"
CROSS_VALIDATION_CSV = RESULTS_DIR / "cross_validation_panel.csv"

THRESHOLDS = [round(value, 2) for value in np.arange(0.25, 0.76, 0.05)]
YEAR_SPLIT_TEST_SOURCE_YEAR = 2022


@dataclass(frozen=True)
class ModelCandidate:
    feature_set: str
    numeric_features: list[str]
    categorical_features: list[str]
    model_name: str
    classifier: object

    @property
    def features(self) -> list[str]:
        return self.numeric_features + self.categorical_features


def build_pipeline(candidate: ModelCandidate) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(
                    candidate.numeric_features,
                    candidate.categorical_features,
                ),
            ),
            ("classifier", clone(candidate.classifier)),
        ]
    )


def calculate_metrics(
    y_true: pd.Series,
    probabilities: np.ndarray,
    threshold: float,
) -> dict:
    predictions = (probabilities >= threshold).astype(int)

    return {
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_true, predictions),
        "BalancedAccuracy": balanced_accuracy_score(y_true, predictions),
        "Precision": precision_score(y_true, predictions, zero_division=0),
        "Recall": recall_score(y_true, predictions, zero_division=0),
        "F1": f1_score(y_true, predictions, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, probabilities),
        "PredictedPositiveRate": float(predictions.mean()),
    }


def load_training_data() -> pd.DataFrame:
    df = pd.read_csv(INPUT_CSV)
    df = df[df[TARGET_COLUMN].notna()].copy()
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)
    return add_change_features(df)


def candidate_models() -> list[ModelCandidate]:
    logistic = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    decision_tree = DecisionTreeClassifier(
        max_depth=5,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    random_forest = RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )

    return [
        ModelCandidate(
            feature_set="B2 scores + year + industry",
            numeric_features=SCORE_FEATURES + YEAR_FEATURES,
            categorical_features=INDUSTRY_FEATURES,
            model_name="Decision Tree",
            classifier=decision_tree,
        ),
        ModelCandidate(
            feature_set="B2 scores + year + industry",
            numeric_features=SCORE_FEATURES + YEAR_FEATURES,
            categorical_features=INDUSTRY_FEATURES,
            model_name="Random Forest",
            classifier=random_forest,
        ),
        ModelCandidate(
            feature_set="B2 scores + year + industry",
            numeric_features=SCORE_FEATURES + YEAR_FEATURES,
            categorical_features=INDUSTRY_FEATURES,
            model_name="Logistic Regression",
            classifier=logistic,
        ),
        ModelCandidate(
            feature_set="B1 scores + changes + year",
            numeric_features=SCORE_FEATURES + CHANGE_FEATURES + YEAR_FEATURES,
            categorical_features=[],
            model_name="Logistic Regression",
            classifier=logistic,
        ),
    ]


def get_splits(
    df: pd.DataFrame,
    features: list[str],
) -> dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]]:
    y = df[TARGET_COLUMN]
    x = df[features]
    random_split = train_test_split(
        x,
        y,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    train_df = df[df["SourceYear"] < YEAR_SPLIT_TEST_SOURCE_YEAR]
    test_df = df[df["SourceYear"] == YEAR_SPLIT_TEST_SOURCE_YEAR]
    year_split = (
        train_df[features],
        test_df[features],
        train_df[TARGET_COLUMN],
        test_df[TARGET_COLUMN],
    )

    return {
        "random_split": random_split,
        "year_split_2019_2021_train_2022_test": year_split,
    }


def run_threshold_tuning(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []

    for candidate in candidate_models():
        for split_name, (x_train, x_test, y_train, y_test) in get_splits(
            df,
            candidate.features,
        ).items():
            pipeline = build_pipeline(candidate)
            pipeline.fit(x_train, y_train)
            probabilities = pipeline.predict_proba(x_test)[:, 1]

            for threshold in THRESHOLDS:
                metrics = calculate_metrics(y_test, probabilities, threshold)
                rows.append(
                    {
                        "Evaluation": "holdout_threshold_tuning",
                        "Split": split_name,
                        "FeatureSet": candidate.feature_set,
                        "Model": candidate.model_name,
                        "TrainRows": len(x_train),
                        "TestRows": len(x_test),
                        **metrics,
                    }
                )

    return pd.DataFrame(rows)


def summarize_best_thresholds(tuning_df: pd.DataFrame) -> pd.DataFrame:
    best_f1_rows = (
        tuning_df.sort_values(
            ["Split", "F1", "ROC_AUC", "Accuracy", "Precision"],
            ascending=[True, False, False, False, False],
        )
        .groupby(["Split", "FeatureSet", "Model"], as_index=False)
        .head(1)
    )
    best_f1_rows = best_f1_rows.assign(SelectionObjective="best_f1")

    best_balanced_rows = (
        tuning_df.sort_values(
            ["Split", "BalancedAccuracy", "ROC_AUC", "F1", "Accuracy"],
            ascending=[True, False, False, False, False],
        )
        .groupby(["Split", "FeatureSet", "Model"], as_index=False)
        .head(1)
    )
    best_balanced_rows = best_balanced_rows.assign(
        SelectionObjective="best_balanced_accuracy"
    )

    return pd.concat([best_f1_rows, best_balanced_rows], ignore_index=True).sort_values(
        ["Split", "SelectionObjective", "F1", "BalancedAccuracy", "ROC_AUC"],
        ascending=[True, True, False, False, False],
    )


def run_cross_validation(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    y = df[TARGET_COLUMN]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    for candidate in candidate_models():
        x = df[candidate.features]
        pipeline = build_pipeline(candidate)
        probabilities = cross_val_predict(
            pipeline,
            x,
            y,
            cv=cv,
            method="predict_proba",
        )[:, 1]

        for threshold in [0.5, *THRESHOLDS]:
            metrics = calculate_metrics(y, probabilities, threshold)
            rows.append(
                {
                    "Evaluation": "stratified_5_fold_cv",
                    "FeatureSet": candidate.feature_set,
                    "Model": candidate.model_name,
                    "Rows": len(df),
                    **metrics,
                }
            )

    cv_df = pd.DataFrame(rows)
    best_f1_rows = (
        cv_df.sort_values(
            ["F1", "ROC_AUC", "Accuracy"],
            ascending=[False, False, False],
        )
        .groupby(["FeatureSet", "Model"], as_index=False)
        .head(1)
    )
    best_f1_rows = best_f1_rows.assign(SelectionObjective="best_f1")

    best_balanced_rows = (
        cv_df.sort_values(
            ["BalancedAccuracy", "ROC_AUC", "F1", "Accuracy"],
            ascending=[False, False, False, False],
        )
        .groupby(["FeatureSet", "Model"], as_index=False)
        .head(1)
    )
    best_balanced_rows = best_balanced_rows.assign(
        SelectionObjective="best_balanced_accuracy"
    )

    return pd.concat([best_f1_rows, best_balanced_rows], ignore_index=True).sort_values(
        ["SelectionObjective", "F1", "BalancedAccuracy", "ROC_AUC"],
        ascending=[True, False, False, False],
    )


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    df = load_training_data()

    tuning_df = run_threshold_tuning(df)
    best_threshold_df = summarize_best_thresholds(tuning_df)
    cv_df = run_cross_validation(df)

    tuning_path = save_csv_with_fallback(tuning_df, THRESHOLD_TUNING_CSV)
    tuned_path = save_csv_with_fallback(best_threshold_df, TUNED_RESULTS_CSV)
    cv_path = save_csv_with_fallback(cv_df, CROSS_VALIDATION_CSV)

    print(f"Loaded {len(df)} usable panel rows from {INPUT_CSV}")
    print(f"Saved threshold tuning detail to: {tuning_path}")
    print(f"Saved best threshold summary to: {tuned_path}")
    print(f"Saved cross-validation summary to: {cv_path}")
    print("\nBest holdout thresholds")
    print(best_threshold_df.to_string(index=False))
    print("\nBest 5-fold cross-validation thresholds")
    print(cv_df.to_string(index=False))


if __name__ == "__main__":
    main()
