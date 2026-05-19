# 訓練排除高風險 market snapshot 欄位的 clean ultimate 模型，作為正式報告主線模型。
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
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
    rows: list[dict] = []
    best_rf_model: Pipeline | None = None
    best_rf_score = -1.0
    best_rf_feature_set = ""
    best_x_test: pd.DataFrame | None = None
    best_y_test: pd.Series | None = None

    print(f"Loaded {len(df)} usable rows from {INPUT_CSV}")
    print(f"Excluded market snapshot columns: {len(KAGGLE_MARKET_SNAPSHOT_EXCLUSIONS)}")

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

    print(f"Saved clean feature importance to: {importance_path}")
    print(f"Saved clean confusion matrix to: {CONFUSION_MATRIX_PNG}")


if __name__ == "__main__":
    train_clean_ultimate_models()
