"""
Evaluation utilities for Oral Cancer Detection.
"""

import numpy as np
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, f1_score, accuracy_score
)


def evaluate_model(model, generator, model_name="Model", threshold=0.5):
    generator.reset()
    y_proba = model.predict(generator, verbose=1).flatten()
    y_true  = generator.classes
    y_pred  = (y_proba >= threshold).astype(int)

    acc    = accuracy_score(y_true, y_pred)
    f1     = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    auc    = roc_auc_score(y_true, y_proba)
    report = classification_report(
        y_true, y_pred,
        target_names=list(generator.class_indices.keys()),
        zero_division=0
    )

    print(f"\n=== {model_name} ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"ROC-AUC  : {auc:.4f}")
    print(report)

    return y_true, y_pred, y_proba, {"accuracy": acc, "f1": f1, "auc": auc}


def find_optimal_threshold(y_true, y_proba):
    thresholds = np.arange(0.1, 0.9, 0.01)
    scores     = [
        f1_score(y_true, (y_proba >= t).astype(int), average="weighted", zero_division=0)
        for t in thresholds
    ]
    best_t = thresholds[np.argmax(scores)]
    print(f"Optimal threshold: {best_t:.2f} — F1 = {max(scores):.4f}")
    return float(best_t)


def get_confusion_matrix(y_true, y_pred):
    return confusion_matrix(y_true, y_pred)


def get_roc_data(y_true, y_proba):
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)
    return fpr, tpr, thresholds, auc
