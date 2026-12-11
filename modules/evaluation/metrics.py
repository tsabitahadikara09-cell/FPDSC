"""Metrik evaluasi model CNN dari test set yang dipisahkan sebelum training."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve

def evaluate_model(result):
    codes = result.get("class_codes", ["MEL", "NV", "BCC"])
    y_true = np.asarray(result["y_test"])
    y_pred = np.asarray(result["pred"])
    labels = list(range(len(codes)))
    report = classification_report(y_true, y_pred, labels=labels, target_names=codes, zero_division=0, output_dict=True)
    report_df = pd.DataFrame(report).T
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "confusion_matrix": cm, "class_names": codes, "report": report_df,
    }
    scores = result.get("y_score")
    if scores is not None:
        try:
            metrics["roc_auc_macro"] = float(roc_auc_score(y_true, scores, multi_class="ovr", average="macro", labels=labels))
        except Exception:
            metrics["roc_auc_macro"] = None
        curves = {}
        for idx, code in enumerate(codes):
            binary_true = (y_true == idx).astype(int)
            if len(np.unique(binary_true)) == 2:
                fpr, tpr, _ = roc_curve(binary_true, scores[:, idx])
                curves[code] = {"fpr": fpr, "tpr": tpr}
        metrics["roc_curves"] = curves
    return metrics
