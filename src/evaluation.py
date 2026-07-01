import os
import logging
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    roc_auc_score, 
    precision_recall_curve, 
    auc, 
    roc_curve
)
from typing import Dict, Any, Tuple

logger = logging.getLogger(__name__)

def evaluate_predictions(y_true: Any, y_pred: Any, y_prob: Any) -> Dict[str, float]:
    """Calculates model metrics, focusing on recall and PR-AUC."""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    # Calculate Precision-Recall AUC (critical for imbalanced classes)
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(recall, precision)
    
    # Calculate ROC AUC
    roc_auc = roc_auc_score(y_true, y_prob)
    
    # Calculate basic metrics safely
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0
    
    metrics = {
        "precision": float(prec),
        "recall": float(rec),
        "f1_score": float(f1),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp)
    }
    
    logger.info(f"Model Metrics: F1={f1:.4f}, Recall={rec:.4f}, PR-AUC={pr_auc:.4f}, ROC-AUC={roc_auc:.4f}")
    return metrics

def generate_evaluation_plots(
    y_true: Any, 
    y_prob: Any, 
    report_dir: str = "reports"
) -> Tuple[str, str]:
    """Generates ROC and Precision-Recall plots and saves them to disk."""
    os.makedirs(report_dir, exist_ok=True)
    
    # 1. ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f'Model (AUC = {roc_auc_score(y_true, y_prob):.3f})')
    plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc='lower right')
    roc_path = os.path.join(report_dir, 'roc_curve.png')
    plt.tight_layout()
    plt.savefig(roc_path)
    plt.close()
    
    # 2. Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc_val = auc(recall, precision)
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, label=f'Model (PR-AUC = {pr_auc_val:.3f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc='lower left')
    pr_path = os.path.join(report_dir, 'precision_recall_curve.png')
    plt.tight_layout()
    plt.savefig(pr_path)
    plt.close()
    
    logger.info(f"Saved evaluation plots to {report_dir}")
    return roc_path, pr_path

def generate_shap_plots(
    model: Any, 
    X_train: pd.DataFrame, 
    X_test: pd.DataFrame, 
    report_dir: str = "reports"
) -> str:
    """Generates SHAP summary plots if SHAP is installed."""
    os.makedirs(report_dir, exist_ok=True)
    shap_path = os.path.join(report_dir, 'shap_summary.png')
    
    try:
        import shap
        logger.info("Initializing SHAP explainer...")
        
        # Determine appropriate explainer based on model class
        model_name = type(model).__name__
        
        # Take a subset of test data for explanation speed
        expl_data = X_test.head(100)
        
        if "RandomForest" in model_name:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(expl_data)
            # Handle scikit-learn tree shap values dimension
            if isinstance(shap_values, list):
                # binary class: take index 1 (bankrupt)
                shap_val_plot = shap_values[1]
            elif isinstance(shap_values, np.ndarray) and len(shap_values.shape) == 3:
                shap_val_plot = shap_values[:, :, 1]
            else:
                shap_val_plot = shap_values
        else:
            # Fallback to KernelExplainer for linear model
            explainer = shap.KernelExplainer(model.predict_proba, shap.kmeans(X_train, 10))
            shap_values = explainer.shap_values(expl_data)
            shap_val_plot = shap_values[1] if isinstance(shap_values, list) else shap_values
            
        plt.figure(figsize=(8, 6))
        shap.summary_plot(shap_val_plot, expl_data, show=False)
        plt.title("SHAP Feature Importance (Class 1 - Bankrupt)", fontsize=14)
        plt.tight_layout()
        plt.savefig(shap_path)
        plt.close()
        
        logger.info(f"Saved SHAP summary plot to {shap_path}")
        return shap_path
        
    except ImportError:
        logger.warning("SHAP library not installed. Skipping SHAP analysis.")
        return ""
    except Exception as e:
        logger.error(f"Error generating SHAP plot: {e}")
        return ""
