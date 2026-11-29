import numpy as np
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    log_loss
)


def add_treatment_recommendations(potential_outcomes):
    """Add best uplift and recommended treatment."""

    uplift_columns = [
        "uplift_treatment_1",
        "uplift_treatment_2",
        "uplift_treatment_3"
    ]

    best_uplift = potential_outcomes[
        uplift_columns
    ].max(axis=1)

    best_offer_column = potential_outcomes[
        uplift_columns
    ].idxmax(axis=1)

    recommended_treatment = (
        best_offer_column
        .str.extract(r"(\d+)")[0]
        .astype(int)
    )

    # Recommend no offer if every offer has negative uplift
    recommended_treatment = recommended_treatment.where(
        best_uplift > 0,
        0
    )

    potential_outcomes["best_uplift"] = best_uplift
    potential_outcomes[
        "recommended_treatment"
    ] = recommended_treatment

    return potential_outcomes


def evaluate_factual_potential_outcomes(
    potential_outcomes,
    test_outcomes,
    test_treatments
):
    """Evaluate the probability for each customer's observed treatment."""

    probability_columns = [
        "probability_treatment_0",
        "probability_treatment_1",
        "probability_treatment_2",
        "probability_treatment_3"
    ]

    probability_matrix = (
        potential_outcomes[
            probability_columns
        ]
        .reset_index(drop=True)
        .to_numpy()
    )

    test_outcomes = test_outcomes.reset_index(
        drop=True
    )

    test_treatments = test_treatments.reset_index(
        drop=True
    )

    observed_probability = probability_matrix[
        np.arange(len(test_treatments)),
        test_treatments.to_numpy()
    ]

    observed_prediction = (
        observed_probability >= 0.5
    ).astype(int)

    return {
        "accuracy": accuracy_score(
            test_outcomes,
            observed_prediction
        ),
        "roc_auc": roc_auc_score(
            test_outcomes,
            observed_probability
        ),
        "log_loss": log_loss(
            test_outcomes,
            observed_probability
        ),
        "observed_probability": observed_probability,
        "observed_prediction": observed_prediction,
    }

def calculate_uplift(potential_outcomes):
    """Calculate uplift relative to treatment 0."""

    control_probability = potential_outcomes[
        "probability_treatment_0"
    ]

    for arm in [1, 2, 3]:
        potential_outcomes[
            f"uplift_treatment_{arm}"
        ] = (
            potential_outcomes[
                f"probability_treatment_{arm}"
            ]
            - control_probability
        )

    return potential_outcomes