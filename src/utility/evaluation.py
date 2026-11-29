from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    log_loss
)


def evaluate_binary_model(
    model,
    X_validation,
    y_validation,
    X_test,
    y_test
):
    """Evaluate a fitted binary-classification model."""

    validation_probability = model.predict_proba(
        X_validation
    )[:, 1]

    validation_prediction = (
        validation_probability >= 0.5
    ).astype(int)

    validation_metrics = {
        "accuracy": accuracy_score(
            y_validation,
            validation_prediction
        ),
        "roc_auc": roc_auc_score(
            y_validation,
            validation_probability
        ),
        "log_loss": log_loss(
            y_validation,
            validation_probability
        ),
    }

    test_probability = model.predict_proba(
        X_test
    )[:, 1]

    test_prediction = (
        test_probability >= 0.5
    ).astype(int)

    test_metrics = {
        "accuracy": accuracy_score(
            y_test,
            test_prediction
        ),
        "roc_auc": roc_auc_score(
            y_test,
            test_probability
        ),
        "log_loss": log_loss(
            y_test,
            test_probability
        ),
    }

    return {
        "validation_probability": validation_probability,
        "validation_prediction": validation_prediction,
        "validation_metrics": validation_metrics,
        "test_probability": test_probability,
        "test_prediction": test_prediction,
        "test_metrics": test_metrics,
    }