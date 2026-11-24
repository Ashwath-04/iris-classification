"""Data loading utilities for the Iris dataset."""

from pathlib import Path

import pandas as pd
from sklearn.datasets import load_iris

FEATURE_NAMES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
TARGET_NAME = "species"
CLASS_NAMES = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]


def load_iris_data() -> pd.DataFrame:
    """Load the Iris dataset as a DataFrame with readable column names.

    Returns a DataFrame with the four numeric features (in cm), an integer
    ``target`` column (0, 1, 2) and a ``species`` column with the class name.
    """
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=FEATURE_NAMES)
    df["target"] = iris.target
    df[TARGET_NAME] = [CLASS_NAMES[i] for i in iris.target]
    return df


def get_features_target(df: pd.DataFrame):
    """Split a DataFrame into the feature matrix X and the target vector y."""
    X = df[FEATURE_NAMES]
    y = df["target"]
    return X, y


def save_raw_data(df: pd.DataFrame, path="data/iris.csv") -> Path:
    """Save a CSV copy of the dataset for easy inspection."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path
