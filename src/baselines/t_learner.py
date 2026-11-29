import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


def train_t_learner(
    features,
    treatment,
    outcome,
    train_rows
):
    """Train one model for each treatment arm."""

    t_learner_models = {}

    for arm in sorted(treatment.unique()):
        arm_train_rows = (
            train_rows
            & treatment.eq(arm)
        )

        arm_model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        )

        arm_model.fit(
            features.loc[arm_train_rows],
            outcome.loc[arm_train_rows]
        )

        t_learner_models[arm] = arm_model

        print(
            "Treatment",
            arm,
            "training rows:",
            int(arm_train_rows.sum())
        )

    return t_learner_models


def predict_potential_outcomes(
    t_learner_models,
    test_features
):
    """Generate potential-outcome probabilities for each treatment."""

    potential_outcomes = pd.DataFrame(
        index=test_features.index
    )

    for arm, arm_model in t_learner_models.items():
        potential_outcomes[
            f"probability_treatment_{arm}"
        ] = arm_model.predict_proba(
            test_features
        )[:, 1]

    return potential_outcomes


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