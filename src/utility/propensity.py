from sklearn.linear_model import LogisticRegression


def train_propensity_model(
    features_train,
    treatment_train
):
    """Train a model that predicts treatment assignment."""

    propensity_model = LogisticRegression(
        max_iter=1000,
        random_state=42
    )

    propensity_model.fit(
        features_train,
        treatment_train
    )

    return propensity_model


def predict_propensities(
    propensity_model,
    features
):
    """Predict the probability of receiving each treatment."""

    return propensity_model.predict_proba(
        features
    )