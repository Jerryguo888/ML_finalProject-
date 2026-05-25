# utils_plot.py
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.metrics import roc_curve, auc

sns.set_theme(style="whitegrid")

def plot_roc_curve(y_true, y_prob, model_name, output_path: Path):
    """繪製 ROC 曲線"""
    # 強制轉成 numpy array，避免 pandas index 錯亂
    y_true_np = np.array(y_true)
    y_prob_np = np.array(y_prob)
    
    fpr, tpr, _ = roc_curve(y_true_np, y_prob_np)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve: {model_name}')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

def plot_feature_importance(importance_df: pd.DataFrame, model_name, output_path: Path, top_n=20):
    """繪製特徵重要性長條圖"""
    if importance_df is None or importance_df.empty:
        return
    
    top_df = importance_df.head(top_n)
    plt.figure(figsize=(10, 8))
    sns.barplot(x="Importance", y="Feature", data=top_df, palette="viridis")
    plt.title(f'Top {top_n} Feature Importances: {model_name}')
    plt.xlabel('Importance')
    plt.ylabel('Feature')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

def plot_prediction_distribution(y_true, y_prob, model_name, output_path: Path):
    """繪製預測機率分布圖 (區分 Beat 和 Not Beat)"""
    plt.figure(figsize=(8, 6))
    
    # 強制轉成 numpy array，避免 pandas index 錯亂
    y_true_np = np.array(y_true)
    y_prob_np = np.array(y_prob)
    
    # 分離兩類的預測機率
    prob_0 = y_prob_np[y_true_np == 0]
    prob_1 = y_prob_np[y_true_np == 1]
    
    sns.histplot(prob_0, bins=30, color='red', alpha=0.5, label='Not Beat (0)', kde=True, stat="density")
    sns.histplot(prob_1, bins=30, color='blue', alpha=0.5, label='Beat (1)', kde=True, stat="density")
    
    plt.axvline(x=0.5, color='black', linestyle='--', label='Threshold (0.5)')
    plt.title(f'Prediction Probability Distribution: {model_name}')
    plt.xlabel('Predicted Probability of Beating SP500')
    plt.ylabel('Density')
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()