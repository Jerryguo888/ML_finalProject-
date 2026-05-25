# 使用 panel dataset 訓練跨年度分類模型，測試 ESG 文本分數與變化量對下一年度報酬的預測力。
from __future__ import annotations
from ML_FinalProject.scripts.utils_plot import plot_roc_curve, plot_feature_importance, plot_prediction_distribution

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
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
YEAR_SPLIT_TEST_SOURCE_YEAR = 2022
PRINT_CLASSIFICATION_REPORTS = False

SCORE_FEATURES = ["e_score", "s_score", "g_score", "total_score"]
CHANGE_FEATURES = [
    "e_score_change",
    "s_score_change",
    "g_score_change",
    "total_score_change",
]
YEAR_FEATURES = ["SourceYear"]
COVERAGE_FEATURES = ["PanelRows", "SourceFiles"]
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


def add_change_features(df: pd.DataFrame) -> pd.DataFrame:
    """新增 ESG 分數變化量。

    原本的 e_score / s_score / g_score / total_score 代表某一年 ESG/text 分數的高低。
    change features 則代表「比前一年變好或變差多少」。
    第一個年份沒有前一年可比，所以變化量會是 NaN，後面用 median imputation 補值。
    """
    df = df.sort_values(["Ticker", "SourceYear"]).copy()

    for score_column in SCORE_FEATURES:
        change_column = f"{score_column}_change"
        df[change_column] = df.groupby("Ticker")[score_column].diff()

    return df


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    """建立資料前處理流程。

    數值欄位：用中位數補缺失值，再標準化。
    類別欄位：用最常見類別補缺失值，再轉成 one-hot encoding。
    """
    numeric_pipeline = Pipeline(
        steps=[
            # keep_empty_features=True 避免某些年度切分下，變化量欄位全是空值時被自動丟掉。
            # 如果欄位被丟掉，後面 feature importance 的欄位名稱會對不起來。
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
    split_name: str,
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
        "Split": split_name,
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
    feature_names = preprocessor.get_feature_names_out().tolist()
    return [
        name.removeprefix("num__").removeprefix("cat__")
        for name in feature_names
    ]


def split_random(
    x: pd.DataFrame,
    y: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    # 課堂常見做法：隨機切 train/test，並用 stratify 保持 0/1 比例接近。
    return train_test_split(
        x,
        y,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def split_by_year(
    df: pd.DataFrame,
    features: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """較嚴格的時間切分。

    用 2019-2021 的資料訓練，測試 2022 -> 2023。
    這比較像真實世界：不能拿未來年度資料幫忙預測過去。
    """
    train_df = df[df["SourceYear"] < YEAR_SPLIT_TEST_SOURCE_YEAR]
    test_df = df[df["SourceYear"] == YEAR_SPLIT_TEST_SOURCE_YEAR]

    return (
        train_df[features],
        test_df[features],
        train_df[TARGET_COLUMN],
        test_df[TARGET_COLUMN],
    )


def train_panel_models() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)

    df = pd.read_csv(INPUT_CSV)

    # 目標欄位為空代表 Yahoo Finance 沒有抓到可用股價，不能拿來訓練。
    df = df[df[TARGET_COLUMN].notna()].copy()
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)
    df = add_change_features(df)

    feature_sets = {
        "B1 scores": (SCORE_FEATURES, []),
        "B1 scores + year": (SCORE_FEATURES + YEAR_FEATURES, []),
        "B1 scores + changes": (SCORE_FEATURES + CHANGE_FEATURES, []),
        "B1 scores + changes + year": (SCORE_FEATURES + CHANGE_FEATURES + YEAR_FEATURES, []),
        "B2 scores + industry": (SCORE_FEATURES, INDUSTRY_FEATURES),
        "B2 scores + year + industry": (SCORE_FEATURES + YEAR_FEATURES, INDUSTRY_FEATURES),
        "B2 scores + changes + industry": (
            SCORE_FEATURES + CHANGE_FEATURES,
            INDUSTRY_FEATURES,
        ),
        "B2 scores + changes + year + industry": (
            SCORE_FEATURES + CHANGE_FEATURES + YEAR_FEATURES,
            INDUSTRY_FEATURES,
        ),
        "B2 scores + changes + year + industry + coverage": (
            SCORE_FEATURES + CHANGE_FEATURES + YEAR_FEATURES + COVERAGE_FEATURES,
            INDUSTRY_FEATURES,
        ),
    }

    models = {
        "Dummy Most Frequent": DummyClassifier(strategy="most_frequent"),
        "Dummy Stratified": DummyClassifier(strategy="stratified", random_state=RANDOM_STATE),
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
    best_split_name: str | None = None

    for feature_set_name, (numeric_features, categorical_features) in feature_sets.items():
        features = numeric_features + categorical_features
        splitters = {
            "random_split": split_random(df[features], y),
            "year_split_2019_2021_train_2022_test": split_by_year(df, features),
        }

        for split_name, (x_train, x_test, y_train, y_test) in splitters.items():
            print(f"\n=== {feature_set_name} | {split_name} ===")
            print(f"Train rows: {len(x_train)}, Test rows: {len(x_test)}")

            for model_name, classifier in models.items():
                pipeline = Pipeline(
                    steps=[
                        ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
                        # 每次都 clone 一個全新的模型，避免後面的實驗覆蓋前面已選出的最佳模型。
                        ("classifier", clone(classifier)),
                    ]
                )
                pipeline.fit(x_train, y_train)

                metrics = evaluate_model(
                    split_name=split_name,
                    model_name=model_name,
                    feature_set_name=feature_set_name,
                    model=pipeline,
                    x_test=x_test,
                    y_test=y_test,
                )
                results.append(metrics)

                display_name = f"{model_name} ({feature_set_name}, {split_name})"
                print(f"\n{display_name}")
                if PRINT_CLASSIFICATION_REPORTS:
                    print(classification_report(y_test, pipeline.predict(x_test), zero_division=0))
                else:
                    print(
                        "Accuracy={Accuracy:.3f}, Precision={Precision:.3f}, "
                        "Recall={Recall:.3f}, F1={F1:.3f}, ROC_AUC={ROC_AUC:.3f}".format(
                            **metrics
                        )
                    )

                # 用 ROC_AUC 挑 Random Forest，是因為它代表排序能力：
                # 模型能不能把比較可能打敗 S&P 500 的公司排在前面。
                if model_name == "Random Forest" and metrics["ROC_AUC"] > best_rf_score:
                    best_rf_score = metrics["ROC_AUC"]
                    best_rf_model = pipeline
                    best_rf_features = (numeric_features, categorical_features)
                    best_x_test = x_test
                    best_y_test = y_test
                    best_split_name = split_name

    results_df = pd.DataFrame(results).sort_values(
        ["Split", "ROC_AUC", "F1", "Accuracy"],
        ascending=[True, False, False, False],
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
    if len(feature_names) != len(importances):
        print(
            "Feature name count did not match importance count; "
            "using fallback names for unmatched transformed features."
        )
        if len(feature_names) > len(importances):
            feature_names = feature_names[: len(importances)]
        else:
            feature_names = feature_names + [
                f"transformed_feature_{index}"
                for index in range(len(feature_names), len(importances))
            ]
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
    plt.title(f"Panel Random Forest Confusion Matrix ({best_split_name})")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PNG, dpi=150)
    plt.close()

    # Save diagnostic plots.
    probabilities = best_rf_model.predict_proba(best_x_test)[:, 1]
    
    plot_roc_curve(best_y_test, probabilities, "Panel Random Forest", RESULTS_DIR / f"{CONFUSION_MATRIX_PNG.stem}_roc.png")
    plot_prediction_distribution(best_y_test, probabilities, "Panel Random Forest", RESULTS_DIR / f"{CONFUSION_MATRIX_PNG.stem}_prob_dist.png")
    plot_feature_importance(importance_df, "Panel Random Forest", RESULTS_DIR / f"{CONFUSION_MATRIX_PNG.stem}_feat_imp.png")


    print(f"Saved feature importance to: {importance_path}")
    print(f"Saved confusion matrix to: {CONFUSION_MATRIX_PNG}")


if __name__ == "__main__":
    train_panel_models()
