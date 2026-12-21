"""The eight evaluation metrics of Section 5.6 (sarcastic = positive class)."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, cohen_kappa_score,
                             matthews_corrcoef, precision_recall_fscore_support, roc_auc_score)


def compute_all_metrics(y_true, y_pred, y_prob):
    y_true, y_pred, y_prob = map(np.asarray, (y_true, y_pred, y_prob))
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    try:
        roc_auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        roc_auc = float("nan")
    try:
        pr_auc = average_precision_score(y_true, y_prob)
    except ValueError:
        pr_auc = float("nan")
    return {
        "accuracy": accuracy_score(y_true, y_pred), "precision": prec, "recall": rec, "f1": f1,
        "roc_auc": roc_auc, "pr_auc": pr_auc,
        "mcc": matthews_corrcoef(y_true, y_pred), "cohen_kappa": cohen_kappa_score(y_true, y_pred),
    }
