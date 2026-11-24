"""Evaluation helpers: cross-validation, test metrics, model selection and plots."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score

from src.preprocessing import RANDOM_STATE


def cross_validate_model(model, X_train, y_train, n_splits: int = 5,
                         n_repeats: int = 10, random_state: int = RANDOM_STATE):
    """Repeated stratified k-fold CV accuracy on the training set.

    Iris is small (120 training rows), so a single 5-fold split is noisy:
    one misclassified flower moves fold accuracy by ~4%. Repeating 5-fold CV
    10 times with different shuffles gives a more stable estimate.
    Returns (mean, std) over all 50 folds.
    """
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                 random_state=random_state)
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
    return scores.mean(), scores.std()


def evaluate_model(model, X_test, y_test) -> dict:
    """Compute test-set metrics.

    Precision, recall and F1 use macro averaging: the metric is computed per
    class and then averaged, so each species counts equally.
    """
    y_pred = model.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "y_pred": y_pred,
    }


def build_comparison_table(results: dict) -> pd.DataFrame:
    """Turn per-model results into the comparison table, ranked by CV score."""
    rows = []
    for name, r in results.items():
        rows.append({
            "Model": name,
            "Accuracy": r["accuracy"],
            "Precision": r["precision"],
            "Recall": r["recall"],
            "F1": r["f1"],
            "CV Score": r["cv_mean"],
            "CV Std": r["cv_std"],
        })
    df = pd.DataFrame(rows)
    return df.sort_values(["CV Score", "CV Std"], ascending=[False, True]).reset_index(drop=True)


def select_best_model(table: pd.DataFrame) -> str:
    """Pick the model with the highest mean CV accuracy (validation performance).

    Ties are broken by the lowest CV standard deviation (more consistent).
    Test-set scores are deliberately NOT used, so the test set remains an
    unbiased final check of the chosen model.
    """
    ranked = table.sort_values(["CV Score", "CV Std"], ascending=[False, True])
    return ranked.iloc[0]["Model"]


def text_report(y_test, y_pred, class_names) -> str:
    """Per-class precision / recall / F1 report."""
    return classification_report(y_test, y_pred, target_names=class_names, digits=4)


def plot_confusion_matrix(cm: np.ndarray, class_names, title: str, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_model_comparison(table: pd.DataFrame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t = table.sort_values("CV Score")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(t["Model"], t["CV Score"], xerr=t["CV Std"], color="#4C72B0", capsize=4)
    ax.set_xlabel("Mean CV accuracy (5-fold x 10 repeats, error bar = 1 std)")
    ax.set_xlim(0.8, 1.02)
    ax.set_title("Model comparison on training set (cross-validation)")
    for i, v in enumerate(t["CV Score"]):
        ax.text(0.805, i, f"{v:.3f}", va="center", color="white", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_feature_importance(names, values, title: str, path, xlabel: str):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    order = np.argsort(values)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.barh(np.array(names)[order], np.array(values)[order], color="#55A868")
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
