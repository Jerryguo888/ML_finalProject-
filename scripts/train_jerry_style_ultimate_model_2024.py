# 訓練 Jerry-style Extra Trees、Keras 與 ensemble 延伸模型，用來和最終 clean baseline 比較。
from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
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
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

from train_ultimate_model_2024 import (
    INPUT_CSV,
    RANDOM_STATE,
    RESULTS_DIR,
    TARGET_COLUMN,
    build_preprocessor,
    save_csv_with_fallback,
)
from train_ultimate_model_2024_clean import build_clean_feature_sets


FOLD_RESULTS_CSV = RESULTS_DIR / "cross_validation_jerry_style_ultimate_2024_folds.csv"
SUMMARY_CSV = RESULTS_DIR / "cross_validation_jerry_style_ultimate_2024_summary.csv"

# Keep the experiment focused on the report-relevant clean feature groups.
FEATURE_SET_NAMES = [
    "ESG + industry",
    "ESG + industry + clean Kaggle fundamentals",
    "Clean ultimate all",
]

ENSEMBLE_TREE_WEIGHT = 0.75
ENSEMBLE_KERAS_WEIGHT = 0.25


@dataclass(frozen=True)
class PreparedFold:
    x_train: np.ndarray
    x_test: np.ndarray
    y_train: pd.Series
    y_test: pd.Series


def set_seeds(seed: int = RANDOM_STATE) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def to_dense(array) -> np.ndarray:
    if hasattr(array, "toarray"):
        return array.toarray()
    return np.asarray(array)


def build_keras_classifier(input_dim: int) -> Model:
    inputs = Input(shape=(input_dim,))
    x = Dense(64, activation="swish")(inputs)
    x = Dropout(0.15)(x)
    x = Dense(32, activation="swish")(x)
    x = Dropout(0.10)(x)
    outputs = Dense(1, activation="sigmoid")(x)

    model = Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def calculate_metrics(y_true: pd.Series, probabilities: np.ndarray) -> dict[str, float]:
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "Accuracy": accuracy_score(y_true, predictions),
        "BalancedAccuracy": balanced_accuracy_score(y_true, predictions),
        "Precision": precision_score(y_true, predictions, zero_division=0),
        "Recall": recall_score(y_true, predictions, zero_division=0),
        "F1": f1_score(y_true, predictions, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, probabilities),
    }


def prepare_fold(
    x: pd.DataFrame,
    y: pd.Series,
    train_index: np.ndarray,
    test_index: np.ndarray,
    numeric_features: list[str],
    categorical_features: list[str],
) -> PreparedFold:
    x_train_raw = x.iloc[train_index]
    x_test_raw = x.iloc[test_index]
    y_train = y.iloc[train_index]
    y_test = y.iloc[test_index]

    preprocessor = build_preprocessor(numeric_features, categorical_features)
    x_train = to_dense(preprocessor.fit_transform(x_train_raw))
    x_test = to_dense(preprocessor.transform(x_test_raw))

    return PreparedFold(
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
    )


def train_keras_probabilities(fold: PreparedFold) -> np.ndarray:
    set_seeds(RANDOM_STATE)
    model = build_keras_classifier(fold.x_train.shape[1])
    classes = np.array([0, 1])
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=fold.y_train.to_numpy(),
    )
    class_weight = {int(label): float(weight) for label, weight in zip(classes, weights)}

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True,
    )
    model.fit(
        fold.x_train,
        fold.y_train.to_numpy(),
        validation_split=0.2,
        epochs=80,
        batch_size=32,
        verbose=0,
        callbacks=[early_stop],
        class_weight=class_weight,
    )
    return model.predict(fold.x_test, verbose=0).reshape(-1)


def run_jerry_style_cross_validation() -> tuple[pd.DataFrame, pd.DataFrame]:
    set_seeds(RANDOM_STATE)

    df = pd.read_csv(INPUT_CSV)
    df = df[df[TARGET_COLUMN].notna()].copy()
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

    clean_feature_sets = build_clean_feature_sets(df)
    feature_sets = {
        name: clean_feature_sets[name]
        for name in FEATURE_SET_NAMES
        if name in clean_feature_sets
    }

    y = df[TARGET_COLUMN]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    fold_rows: list[dict] = []

    baseline_models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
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
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=500,
            max_depth=7,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    print(f"Loaded {len(df)} usable rows from {INPUT_CSV}")
    print(f"Target distribution:\n{y.value_counts().sort_index().to_string()}")

    for feature_set_name, (numeric_features, categorical_features) in feature_sets.items():
        features = numeric_features + categorical_features
        x = df[features]
        print(f"\n=== {feature_set_name} ===")
        print(
            f"Numeric features: {len(numeric_features)}, "
            f"Categorical features: {len(categorical_features)}"
        )

        for fold_index, (train_index, test_index) in enumerate(cv.split(x, y), start=1):
            fold = prepare_fold(
                x=x,
                y=y,
                train_index=train_index,
                test_index=test_index,
                numeric_features=numeric_features,
                categorical_features=categorical_features,
            )

            tree_probabilities: np.ndarray | None = None
            keras_probabilities: np.ndarray | None = None

            for model_name, estimator in baseline_models.items():
                model = clone(estimator)
                model.fit(fold.x_train, fold.y_train)
                probabilities = model.predict_proba(fold.x_test)[:, 1]
                metrics = calculate_metrics(fold.y_test, probabilities)
                fold_rows.append(
                    {
                        "FeatureSet": feature_set_name,
                        "Model": model_name,
                        "Fold": fold_index,
                        "TrainRows": len(fold.y_train),
                        "TestRows": len(fold.y_test),
                        "NumericFeatures": len(numeric_features),
                        "CategoricalFeatures": len(categorical_features),
                        **metrics,
                    }
                )
                if model_name == "Extra Trees":
                    tree_probabilities = probabilities

            keras_probabilities = train_keras_probabilities(fold)
            keras_metrics = calculate_metrics(fold.y_test, keras_probabilities)
            fold_rows.append(
                {
                    "FeatureSet": feature_set_name,
                    "Model": "Keras Neural Network",
                    "Fold": fold_index,
                    "TrainRows": len(fold.y_train),
                    "TestRows": len(fold.y_test),
                    "NumericFeatures": len(numeric_features),
                    "CategoricalFeatures": len(categorical_features),
                    **keras_metrics,
                }
            )

            if tree_probabilities is None:
                raise RuntimeError("Extra Trees probabilities were not calculated.")

            ensemble_probabilities = (
                ENSEMBLE_TREE_WEIGHT * tree_probabilities
                + ENSEMBLE_KERAS_WEIGHT * keras_probabilities
            )
            ensemble_metrics = calculate_metrics(fold.y_test, ensemble_probabilities)
            fold_rows.append(
                {
                    "FeatureSet": feature_set_name,
                    "Model": "Jerry-style Ensemble",
                    "Fold": fold_index,
                    "TrainRows": len(fold.y_train),
                    "TestRows": len(fold.y_test),
                    "NumericFeatures": len(numeric_features),
                    "CategoricalFeatures": len(categorical_features),
                    **ensemble_metrics,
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
    fold_df, summary_df = run_jerry_style_cross_validation()

    fold_path = save_csv_with_fallback(fold_df, FOLD_RESULTS_CSV)
    summary_path = save_csv_with_fallback(summary_df, SUMMARY_CSV)

    print(f"\nSaved fold-level Jerry-style results to: {fold_path}")
    print(f"Saved Jerry-style summary to: {summary_path}")
    print("\nTop Jerry-style cross-validation summary")
    print(summary_df.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
