import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def create_logistic_model_input(features, treatment):
    """Combine customer features with one-hot treatment features."""

    treatment_one_hot = pd.get_dummies(
        treatment,
        prefix="treatment",
        dtype=float
    )

    return pd.concat(
        [
            features.reset_index(drop=True),
            treatment_one_hot.reset_index(drop=True)
        ],
        axis=1
    )


def train_logistic_regression(X_train, y_train):
    """Train the Logistic Regression baseline."""

    baseline_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            random_state=42
        )
    )

    baseline_model.fit(
        X_train,
        y_train
    )

    return baseline_model