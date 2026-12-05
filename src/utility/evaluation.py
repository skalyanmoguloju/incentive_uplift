from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    log_loss
)

import numpy as np
import pandas as pd

from src.utility.uplift import (
    calculate_uplift,
    evaluate_factual_potential_outcomes,
)

from src.utility.uplift_metrics import (
    calculate_curve_metrics,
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

def evaluate_potential_outcomes(
    potential_outcomes,
    reference
):
    """Evaluate potential-outcome predictions on any data split."""

    potential_outcomes = (
        potential_outcomes
        .reset_index(drop=True)
    )

    reference = (
        reference
        .reset_index(drop=True)
    )

    factual_metrics = (
        evaluate_factual_potential_outcomes(
            potential_outcomes=potential_outcomes,
            test_outcomes=reference["outcome"],
            test_treatments=reference["treatment"]
        )
    )

    uplift_predictions = calculate_uplift(
        potential_outcomes
    )

    prediction_table = pd.concat(
        [
            reference["row_id"],
            uplift_predictions
        ],
        axis=1
    )

    auuc_values = []
    qini_values = []

    for treatment_arm in [1, 2, 3]:
        summary, _ = calculate_curve_metrics(
            potential_outcomes=prediction_table,
            test_reference=reference,
            treatment_arm=treatment_arm
        )

        auuc_values.append(summary["auuc"])
        qini_values.append(summary["qini"])

    return {
        "accuracy": factual_metrics["accuracy"],
        "roc_auc": factual_metrics["roc_auc"],
        "log_loss": factual_metrics["log_loss"],
        "mean_auuc": float(np.mean(auuc_values)),
        "mean_qini": float(np.mean(qini_values)),
    }