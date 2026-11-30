from sklearn.dummy import DummyClassifier


def train_random_baseline(X_train, y_train):
    """Train a baseline that predicts the training purchase rate."""

    random_model = DummyClassifier(
        strategy="prior"
    )

    random_model.fit(
        X_train,
        y_train
    )

    return random_model