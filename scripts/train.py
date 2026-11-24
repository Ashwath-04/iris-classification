"""Train, compare and evaluate classifiers on the Iris dataset.

Usage:
    python scripts/train.py

Outputs:
    data/iris.csv                         - copy of the dataset
    models/best_model.joblib              - the selected model (fitted pipeline)
    reports/model_comparison.csv / .md    - comparison table
    reports/metrics.json                  - all metrics + selection details
    reports/classification_report.txt     - per-class report for the best model
    reports/figures/*.png                 - comparison, confusion matrices, importance
"""

import json
import time
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # repository root (this file lives in scripts/)
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")  # save figures to files without opening windows

import joblib  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402

from src.data import CLASS_NAMES, FEATURE_NAMES, get_features_target, load_iris_data, save_raw_data  # noqa: E402
from src.evaluation import (  # noqa: E402
    build_comparison_table,
    cross_validate_model,
    evaluate_model,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_model_comparison,
    select_best_model,
    text_report,
)
from src.models import get_models, train_model  # noqa: E402
from src.preprocessing import RANDOM_STATE, split_data  # noqa: E402

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"


def to_markdown(table: pd.DataFrame) -> str:
    """Render the comparison table as Markdown (avoids an extra dependency)."""
    lines = ["| " + " | ".join(table.columns) + " |",
             "|" + "|".join(["---"] * len(table.columns)) + "|"]
    for _, row in table.iterrows():
        cells = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    start = time.time()

    # 1. Data
    df = load_iris_data()
    save_raw_data(df, ROOT / "data" / "iris.csv")
    X, y = get_features_target(df)
    print(f"Dataset: {df.shape[0]} rows, {len(FEATURE_NAMES)} features, {y.nunique()} classes")

    # 2. Stratified train/test split (80/20)
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")
    print("Test class counts:", y_test.value_counts().sort_index().tolist())

    # 3. Cross-validate and train every model
    results, fitted = {}, {}
    for name, model in get_models().items():
        cv_mean, cv_std = cross_validate_model(model, X_train, y_train)
        model = train_model(model, X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test)
        metrics.update(cv_mean=cv_mean, cv_std=cv_std)
        results[name], fitted[name] = metrics, model
        print(f"  {name:<24} CV={cv_mean:.4f} (+/-{cv_std:.4f})  Test acc={metrics['accuracy']:.4f}")

    # 4. Comparison table
    table = build_comparison_table(results)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    (REPORTS_DIR / "model_comparison.md").write_text(to_markdown(table), encoding="utf-8")
    plot_model_comparison(table, FIG_DIR / "model_comparison.png")

    # 5. Select best model by cross-validation score (not test score)
    best_name = select_best_model(table)
    best_model, best = fitted[best_name], results[best_name]
    tied = table[table["CV Score"].round(4) == round(best["cv_mean"], 4)]["Model"].tolist()
    print(f"\nBest model (by CV accuracy): {best_name}")

    # 6. Evaluate best model
    report = text_report(y_test, best["y_pred"], CLASS_NAMES)
    print(report)
    (REPORTS_DIR / "classification_report.txt").write_text(report, encoding="utf-8")
    plot_confusion_matrix(best["confusion_matrix"], CLASS_NAMES,
                          f"Confusion matrix - {best_name}",
                          FIG_DIR / "confusion_matrix_best.png")
    for name, r in results.items():
        slug = name.lower().replace(" ", "_").replace("-", "_")
        plot_confusion_matrix(r["confusion_matrix"], CLASS_NAMES, name,
                              FIG_DIR / f"cm_{slug}.png")

    # 7. Interpretation
    rf = fitted["Random Forest"].named_steps["clf"]
    plot_feature_importance(FEATURE_NAMES, rf.feature_importances_,
                            "Random Forest feature importance (impurity)",
                            FIG_DIR / "rf_feature_importance.png", "Mean decrease in impurity")
    perm = permutation_importance(best_model, X_test, y_test, n_repeats=30,
                                  random_state=RANDOM_STATE, scoring="accuracy")
    plot_feature_importance(FEATURE_NAMES, perm.importances_mean,
                            f"Permutation importance - {best_name} (test set)",
                            FIG_DIR / "permutation_importance_best.png", "Drop in accuracy")

    # 8. Save model and metrics
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODELS_DIR / "best_model.joblib")

    summary = {
        "random_state": RANDOM_STATE,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "cv": "RepeatedStratifiedKFold(n_splits=5, n_repeats=10) on training set",
        "averaging": "macro",
        "selection_rule": "highest mean CV accuracy, ties broken by lowest CV std",
        "best_model": best_name,
        "models_tied_on_cv_score": tied,
        "models": {
            name: {
                "accuracy": r["accuracy"], "precision": r["precision"],
                "recall": r["recall"], "f1": r["f1"],
                "cv_mean": r["cv_mean"], "cv_std": r["cv_std"],
                "confusion_matrix": r["confusion_matrix"].tolist(),
            }
            for name, r in results.items()
        },
        "rf_feature_importance": dict(zip(FEATURE_NAMES, rf.feature_importances_.tolist())),
        "best_model_permutation_importance": dict(
            zip(FEATURE_NAMES, perm.importances_mean.tolist())),
    }
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 9. Example prediction
    sample = pd.DataFrame([[5.1, 3.5, 1.4, 0.2], [6.0, 2.7, 5.1, 1.6]], columns=FEATURE_NAMES)
    preds = best_model.predict(sample)
    print("Example predictions:")
    for row, p in zip(sample.values.tolist(), preds):
        print(f"  {row} -> {CLASS_NAMES[p]}")

    print("\nComparison table:")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nDone in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
