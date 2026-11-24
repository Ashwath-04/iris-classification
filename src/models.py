"""Model definitions.

Distance- and margin-based models (Logistic Regression, KNN, SVM) are wrapped
in a pipeline with a StandardScaler. Tree-based models split on one feature at
a time and are not affected by feature scale, so they are used without scaling.
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import RANDOM_STATE, build_scaler


def get_models(random_state: int = RANDOM_STATE) -> dict:
    """Return a dict of model name -> unfitted estimator (sklearn Pipeline)."""
    return {
        "Logistic Regression": Pipeline([
            ("scaler", build_scaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
        ]),
        "K-Nearest Neighbors": Pipeline([
            ("scaler", build_scaler()),
            ("clf", KNeighborsClassifier(n_neighbors=5)),
        ]),
        "Decision Tree": Pipeline([
            ("clf", DecisionTreeClassifier(max_depth=4, random_state=random_state)),
        ]),
        "Random Forest": Pipeline([
            ("clf", RandomForestClassifier(n_estimators=100, random_state=random_state)),
        ]),
        "Support Vector Machine": Pipeline([
            ("scaler", build_scaler()),
            ("clf", SVC(kernel="rbf", C=1.0, gamma="scale", random_state=random_state)),
        ]),
    }


def train_model(model, X_train, y_train):
    """Fit a model on the training data and return it."""
    model.fit(X_train, y_train)
    return model
