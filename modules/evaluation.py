import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_model(result):
    """Evaluasi dari dict hasil train_model (data test)."""
    codes = result.get("class_codes", ["MEL", "NV", "BKL"])
    labels = list(range(len(codes)))
    y_true, y_pred = result["y_test"], result["pred"]

    report_dict = classification_report(
        y_true, y_pred, labels=labels, target_names=codes,
        zero_division=0, output_dict=True,
    )
    report_df = pd.DataFrame(report_dict).T
    report_df = report_df.drop(index="accuracy", errors="ignore")
    report_df["support"] = report_df["support"].astype(int)

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "recall": recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels),
        "class_names": codes,
        "report": report_df,
    }
