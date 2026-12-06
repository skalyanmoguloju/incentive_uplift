from lightgbm import LGBMClassifier


def train_lightgbm(
    X_train,
    y_train,
    model_parameters
):
    """Train LightGBM using the notebook's model parameters."""

    lightgbm_model = LGBMClassifier(
        **model_parameters
    )

    lightgbm_model.fit(
        X_train,
        y_train
    )

    return lightgbm_model