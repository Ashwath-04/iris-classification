# Iris Flower Classification using Machine Learning

*Internship project — ML & DL Trainee, Global Techno Solutions*

A small, reproducible multi-class classification project. It predicts the species of an Iris flower
from four measurements and compares five classical machine learning models using scikit-learn.
The full pipeline runs on a laptop CPU in under 10 seconds.

## Results at a glance

<table>
<tr><td width="50%"><img src="reports/figures/model_comparison.png" alt="Five models: test accuracy and CV score"><br><sub>Five models: test accuracy and CV score</sub></td><td width="50%"><img src="reports/figures/confusion_matrix_best.png" alt="Selected SVM: confusion matrix (test set)"><br><sub>Selected SVM: confusion matrix (test set)</sub></td></tr>
<tr><td width="50%"><img src="reports/figures/pairplot.png" alt="Pairwise feature relationships by species"><br><sub>Pairwise feature relationships by species</sub></td><td width="50%"><img src="reports/figures/permutation_importance_best.png" alt="Permutation importance (SVM, test set)"><br><sub>Permutation importance (SVM, test set)</sub></td></tr>
</table>

All figures are in [`reports/figures/`](reports/figures/). Training log: [`reports/logs/train.log`](reports/logs/train.log). Metrics: [`reports/metrics.json`](reports/metrics.json).

## Dataset

The standard [Iris dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html#iris-dataset),
loaded with `sklearn.datasets.load_iris` (no external download needed).

| Property | Value |
|---|---|
| Samples | 150 (50 per class, perfectly balanced) |
| Features | sepal length, sepal width, petal length, petal width (cm) |
| Classes | Iris-setosa, Iris-versicolor, Iris-virginica |
| Missing values | None |

## Methodology

```mermaid
flowchart LR
    A[Load Iris dataset] --> B[Data inspection]
    B --> C[EDA]
    C --> D[Stratified 80/20<br/>train/test split]
    D --> E[Pipelines:<br/>scaling where required]
    E --> F[5 classifiers]
    F --> G[Repeated stratified<br/>5-fold CV on train set]
    G --> H[Select best model<br/>by CV accuracy]
    H --> I[Final evaluation<br/>on held-out test set]
```

1. **EDA** ([notebooks/01_iris_analysis.ipynb](notebooks/01_iris_analysis.ipynb)): shape, statistics, class
   balance, histograms, pairplot, correlation matrix, boxplots, class-wise means.
2. **Split:** stratified 80/20 split (`random_state=42`), giving 120 training and 30 test samples (10 per class).
3. **Preprocessing:** `StandardScaler` for Logistic Regression, KNN and SVM, placed *inside* an sklearn
   `Pipeline` so it is fit only on training folds (no data leakage). Tree models are scale-invariant and
   are used without scaling.
4. **Cross-validation:** 5-fold stratified CV repeated 10 times (50 fits per model) on the training set.
   Repeating the CV reduces the noise caused by the small dataset size.
5. **Model selection:** the model with the highest mean CV accuracy is selected, with ties broken by lower
   CV standard deviation. The test set is **not** used for selection.
6. **Evaluation:** accuracy, macro-averaged precision / recall / F1, and a confusion matrix on the test set.
   Macro averaging weights every species equally.
7. **Interpretation:** Random Forest impurity importance, permutation importance of the selected
   model, and Logistic Regression coefficients.

## Models

| Model | Scaling | Key settings |
|---|---|---|
| Logistic Regression | Yes | `max_iter=1000` |
| K-Nearest Neighbors | Yes | `n_neighbors=5` |
| Decision Tree | No | `max_depth=4` |
| Random Forest | No | `n_estimators=100` |
| Support Vector Machine | Yes | RBF kernel, `C=1.0`, `gamma="scale"` |

Hyperparameters are sensible defaults and were not tuned. That is intentional for a dataset this size.

## Results

All numbers below come from `python scripts/train.py`, which writes them to `reports/metrics.json`. Test metrics
are on 30 held-out samples. CV score is the mean accuracy over 5-fold × 10 repeats on the training set.

| Model | Accuracy | Precision | Recall | F1 | CV Score (± std) |
|---|---|---|---|---|---|
| **Support Vector Machine** | **0.9667** | **0.9697** | **0.9667** | **0.9666** | **0.9633 ± 0.0350** |
| Logistic Regression | 0.9333 | 0.9333 | 0.9333 | 0.9333 | 0.9600 ± 0.0322 |
| K-Nearest Neighbors | 0.9333 | 0.9444 | 0.9333 | 0.9327 | 0.9542 ± 0.0384 |
| Random Forest | 0.9000 | 0.9024 | 0.9000 | 0.8997 | 0.9508 ± 0.0370 |
| Decision Tree | 0.9333 | 0.9333 | 0.9333 | 0.9333 | 0.9417 ± 0.0417 |

![Model comparison](reports/figures/model_comparison.png)

### Selected model: Support Vector Machine (RBF kernel)

- **Why:** it had the highest mean cross-validation accuracy (0.9633) on the training data.
- **Caveat:** its lead over Logistic Regression (0.9600) is only 0.0033, far smaller than one CV standard
  deviation (~0.03). On this dataset, SVM, Logistic Regression and KNN are statistically very close. A
  simpler model such as Logistic Regression would be a perfectly reasonable choice if interpretability
  mattered more.
- **Test performance:** 29 of 30 test flowers correctly classified (accuracy 0.9667, macro F1 0.9666).
  The single error is a versicolor predicted as virginica.

| | Pred. setosa | Pred. versicolor | Pred. virginica |
|---|---|---|---|
| **True setosa** | 10 | 0 | 0 |
| **True versicolor** | 0 | 9 | 1 |
| **True virginica** | 0 | 0 | 10 |

### Interpretation

| Feature | RF impurity importance | Permutation importance (SVM, test set) |
|---|---|---|
| petal_width | 0.437 | 0.281 |
| petal_length | 0.431 | 0.227 |
| sepal_length | 0.116 | 0.003 |
| sepal_width | 0.015 | 0.052 |

Petal measurements dominate. This matches the EDA, where setosa is fully separated by petal size and the
only overlap is between versicolor and virginica.

## Project structure

```
iris-classification/
├── .github/workflows/ci.yml   # runs the test suite on every push
├── data/                      # iris.csv (written by scripts/train.py, not committed)
├── notebooks/
│   └── 01_iris_analysis.ipynb # EDA + model walkthrough (executed)
├── src/
│   ├── data.py                # loading, feature/target split
│   ├── preprocessing.py       # stratified split, scaler
│   ├── models.py              # 5 model pipelines
│   └── evaluation.py          # CV, metrics, selection, plots
├── scripts/
│   └── train.py               # end-to-end CLI pipeline
├── models/                    # best_model.joblib (written by training, not committed)
├── reports/
│   ├── figures/               # all plots
│   ├── logs/train.log         # training log
│   ├── metrics.json
│   ├── model_comparison.csv / .md
│   └── classification_report.txt
├── tests/test_pipeline.py
├── requirements.txt
├── LICENSE
└── README.md
```

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

python scripts/train.py                 # train, compare, evaluate, save model + reports
pytest -q                       # run tests
jupyter notebook notebooks/01_iris_analysis.ipynb
```

## Example prediction

```python
import joblib
import pandas as pd

model = joblib.load("models/best_model.joblib")
classes = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]

flowers = pd.DataFrame(
    [[5.1, 3.5, 1.4, 0.2], [6.0, 2.7, 5.1, 1.6]],
    columns=["sepal_length", "sepal_width", "petal_length", "petal_width"],
)
for row, pred in zip(flowers.values, model.predict(flowers)):
    print(row, "->", classes[pred])
```

Output:

```
[5.1 3.5 1.4 0.2] -> Iris-setosa
[6.  2.7 5.1 1.6] -> Iris-virginica
```

(The second flower sits on the versicolor/virginica boundary, the region where models disagree.)

## Limitations

- **Tiny dataset:** with 30 test samples, one misclassification changes accuracy by 3.3 points. The test
  scores are therefore noisy, and the ranking between the top models is not statistically meaningful.
- **No hyperparameter tuning:** defaults were used. Tuning (e.g. `GridSearchCV`) might change the ranking
  slightly but is unlikely to matter much on Iris.
- **Easy, clean benchmark:** Iris is well separated and has no missing values or noise. Results do not
  transfer to messier real-world data.
- **Single split for the test set:** the final test numbers depend on `random_state=42`.
