"""Preprocessing: train/test split and feature scaling."""

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
TEST_SIZE = 0.2


def split_data(X, y, test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE):
    """Stratified train/test split so each class keeps the same proportion."""
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def build_scaler() -> StandardScaler:
    """Standardise features to zero mean and unit variance.

    The scaler is placed inside each model pipeline, so during cross-validation
    it is fit only on the training folds. This avoids leaking statistics from
    the validation/test data into training.
    """
    return StandardScaler()
