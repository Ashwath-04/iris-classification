"""Basic tests for the Iris classification pipeline. Run with: pytest -q"""

import numpy as np
import pytest

from src.data import CLASS_NAMES, FEATURE_NAMES, get_features_target, load_iris_data
from src.evaluation import cross_validate_model, evaluate_model
from src.models import get_models, train_model
from src.preprocessing import split_data


@pytest.fixture(scope="module")
def splits():
    X, y = get_features_target(load_iris_data())
    return split_data(X, y)


def test_dataset_loads():
    df = load_iris_data()
    assert df.shape == (150, 6)
    assert not df.isnull().any().any()
    assert set(df["species"]) == set(CLASS_NAMES)


def test_expected_feature_count():
    X, y = get_features_target(load_iris_data())
    assert X.shape[1] == 4
    assert list(X.columns) == FEATURE_NAMES
    assert len(X) == len(y)


def test_split_is_stratified(splits):
    X_train, X_test, y_train, y_test = splits
    assert len(X_train) == 120 and len(X_test) == 30
    # 10 flowers of each species in the test set
    assert np.bincount(y_test).tolist() == [10, 10, 10]


@pytest.mark.parametrize("name", list(get_models().keys()))
def test_model_trains_and_predicts(name, splits):
    X_train, X_test, y_train, y_test = splits
    model = train_model(get_models()[name], X_train, y_train)
    preds = model.predict(X_test)

    # prediction shape
    assert preds.shape == (len(X_test),)
    # valid class labels only
    assert set(np.unique(preds)).issubset({0, 1, 2})
    # sanity check: every model should do far better than chance (33%)
    assert evaluate_model(model, X_test, y_test)["accuracy"] > 0.8


def test_cross_validation_returns_valid_score(splits):
    X_train, _, y_train, _ = splits
    mean, std = cross_validate_model(get_models()["Logistic Regression"],
                                     X_train, y_train, n_repeats=1)
    assert 0.0 <= mean <= 1.0
    assert std >= 0.0
