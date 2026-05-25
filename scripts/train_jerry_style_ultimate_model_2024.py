# 訓練 Jerry-style Extra Trees、Keras 與 ensemble 延伸模型，用來和最終 clean baseline 比較。
from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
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
    TARGET_COLUMN,
    build_preprocessor,
    save_csv_with_fallback,
)
from train_ultimate_model_2024_clean import build_clean_feature_sets

CURRENT_SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = CURRENT_SCRIPT_DIR.parent / "results"

FOLD_RESULTS_CSV = RESULTS_DIR / "cross_validation_jerry_style_ultimate_2024_folds.csv"
SUMMARY_CSV = RESULTS_DIR / "cross_validation_jerry_style_ultimate_2024_summary.csv"

JERRY_TREE_PKL_PATH = RESULTS_DIR / "jerry_extra_trees_model.pkl"
JERRY_KERAS_H5_PATH = RESULTS_DIR / "jerry_keras_model.h5"
# ===================================================================

FEATURE_SET_NAMES = [
    "ESG + industry",
    "ESG + industry + clean Kaggle fundamentals",
    "Clean ultimate all",
]

ENSEMBLE_TREE_WEIGHT = 0.75
ENSEMBLE_KERAS_WEIGHT = 0.25

LEAKAGE_KEYWORDS = ["return", "beat", "price", "performance", "target", "sp500"]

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


# ===================================================================
# 架構大改造，強迫遺忘降維，徹底消除 99.99% 過擬合死背
# ===================================================================
def build_keras_classifier(input_dim: int) -> Model:
    inputs = Input(shape=(input_dim,))
    # 降維至 32，加入 L2 正規化懲罰極端權重
    x = Dense(32, activation="swish", kernel_regularizer=tf.keras.regularizers.l2(0.01))(inputs)
    # 暴力戳瞎 50% 神經元防止死背
    x = Dropout(0.5)(x)
    
    # 降維至 16，加入 L2 正規化
    x = Dense(16, activation="swish", kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
    x = Dropout(0.5)(x)
    
    outputs = Dense(1, activation="sigmoid")(x)

    model = Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=Adam(learning_rate=0.0008), # 略降學習率讓它穩一點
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
        patience=6,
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


def train_and_save_final_jerry_models(
    x: pd.DataFrame,
    y: pd.Series,
    numeric_features: list[str],
    categorical_features: list[str],
) -> None:
    
    #壓制樹模型深度，防止過度擬合 (從 7 降為 5)
    final_preprocessor = build_preprocessor(numeric_features, categorical_features)
    x_final = to_dense(final_preprocessor.fit_transform(x))

    final_et = ExtraTreesClassifier(
        n_estimators=300,
        max_depth=5,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    
    final_et.fit(x_final, y)
    joblib.dump(final_et, JERRY_TREE_PKL_PATH)

    set_seeds(RANDOM_STATE)
    final_keras = build_keras_classifier(x_final.shape[1])
    classes = np.array([0, 1])
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y.to_numpy(),
    )
    class_weight = {int(label): float(weight) for label, weight in zip(classes, weights)}

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=6,
        restore_best_weights=True,
    )
    final_keras.fit(
        x_final,
        y.to_numpy(),
        validation_split=0.2,
        epochs=80,
        batch_size=32,
        verbose=0,
        callbacks=[early_stop],
        class_weight=class_weight,
    )
    
    final_keras.save(JERRY_KERAS_H5_PATH)
    joblib.dump(final_preprocessor, RESULTS_DIR / "jerry_preprocessor.pkl")
    print(f"Saved Keras model to: {JERRY_KERAS_H5_PATH}")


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

    # 同步壓制交叉驗證期間樹模型的深度
    baseline_models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            C=0.5
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=5,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=300,
            max_depth=5,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    print(f"Loaded {len(df)} usable rows from {INPUT_CSV}")
    print(f"Target distribution:\n{y.value_counts().sort_index().to_string()}")

    last_fold = None
    last_final_x: pd.DataFrame | None = None
    last_final_numeric_features: list[str] | None = None
    last_final_categorical_features: list[str] | None = None

    for feature_set_name, (raw_num, raw_cat) in feature_sets.items():
        
        # 在特徵建立與切片前，強行把洩漏的特徵過濾掉
        
        numeric_features = [
            f for f in raw_num 
            if f != TARGET_COLUMN 
            and not any(kw in f.lower() for kw in LEAKAGE_KEYWORDS)]
        
        categorical_features = [f for f in raw_cat if f != TARGET_COLUMN and not any(kw in f.lower() for kw in LEAKAGE_KEYWORDS)]
        features = numeric_features + categorical_features
        
        print(f"\nLeakage filter removed {len(raw_num + raw_cat) - len(features)} high-risk feature(s).")
        
        x = df[features]
        last_final_x = x
        last_final_numeric_features = numeric_features
        last_final_categorical_features = categorical_features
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
            
            last_fold = fold


    # === 繪圖部分 ===
    from utils_plot import plot_roc_curve, plot_prediction_distribution
    plot_roc_curve(last_fold.y_test, ensemble_probabilities, "Jerry-style Ensemble", RESULTS_DIR / "jerry_style_roc.png")
    plot_prediction_distribution(last_fold.y_test, ensemble_probabilities, "Jerry-style Ensemble", RESULTS_DIR / "jerry_style_prob_dist.png")
    # =========================================================

    if (
        last_final_x is not None
        and last_final_numeric_features is not None
        and last_final_categorical_features is not None
    ):
        train_and_save_final_jerry_models(
            last_final_x,
            y,
            last_final_numeric_features,
            last_final_categorical_features,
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
