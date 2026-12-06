import math

import numpy as np
import pandas as pd


def _prepare_evaluation_table(
    potential_outcomes,
    test_reference,
    treatment_arm
):
    """Merge predictions with observed treatment and outcome."""

    uplift_column = (
        f"uplift_treatment_{treatment_arm}"
    )

    evaluation_table = test_reference[
        [
            "row_id",
            "treatment",
            "outcome"
        ]
    ].merge(
        potential_outcomes[
            [
                "row_id",
                uplift_column
            ]
        ],
        on="row_id",
        how="inner",
        validate="one_to_one"
    )

    evaluation_table = evaluation_table.sort_values(
        uplift_column,
        ascending=False
    ).reset_index(drop=True)

    treatment_probability = (
        evaluation_table["treatment"]
        .eq(treatment_arm)
        .mean()
    )

    control_probability = (
        evaluation_table["treatment"]
        .eq(0)
        .mean()
    )

    if treatment_probability == 0:
        raise ValueError(
            f"No rows found for treatment {treatment_arm}."
        )

    if control_probability == 0:
        raise ValueError(
            "No control rows found."
        )

    return (
        evaluation_table,
        treatment_probability,
        control_probability
    )


def _calculate_cumulative_gain(
    evaluation_table,
    treatment_arm,
    treatment_probability,
    control_probability
):
    """Calculate cumulative incremental gain for every ranking position."""

    treatments = (
        evaluation_table["treatment"]
        .to_numpy()
    )

    outcomes = (
        evaluation_table["outcome"]
        .to_numpy()
    )

    treatment_contribution = (
        (treatments == treatment_arm)
        * outcomes
        / treatment_probability
    )

    control_contribution = (
        (treatments == 0)
        * outcomes
        / control_probability
    )

    incremental_contribution = (
        treatment_contribution
        - control_contribution
    )

    cumulative_gain = np.concatenate(
        [
            np.array([0.0]),
            np.cumsum(incremental_contribution)
        ]
    )

    return cumulative_gain


def calculate_uplift_at_k(
    potential_outcomes,
    test_reference,
    treatment_arm,
    fraction=0.10
):
    """Calculate uplift for the top fraction of ranked customers."""

    (
        evaluation_table,
        treatment_probability,
        control_probability
    ) = _prepare_evaluation_table(
        potential_outcomes,
        test_reference,
        treatment_arm
    )

    total_rows = len(evaluation_table)

    k = max(
        1,
        math.ceil(total_rows * fraction)
    )

    top_k = evaluation_table.head(k)

    treatment_purchase_rate = (
        top_k.loc[
            top_k["treatment"] == treatment_arm,
            "outcome"
        ].mean()
    )

    control_purchase_rate = (
        top_k.loc[
            top_k["treatment"] == 0,
            "outcome"
        ].mean()
    )

    uplift_at_k = (
        treatment_purchase_rate
        - control_purchase_rate
    )

    cumulative_gain = _calculate_cumulative_gain(
        evaluation_table,
        treatment_arm,
        treatment_probability,
        control_probability
    )

    return {
        "treatment": treatment_arm,
        "fraction": fraction,
        "k": k,
        "treatment_purchase_rate": (
            treatment_purchase_rate
        ),
        "control_purchase_rate": (
            control_purchase_rate
        ),
        "uplift_at_k": uplift_at_k,
        "cumulative_gain": cumulative_gain[k],
    }


def calculate_curve_metrics(
    potential_outcomes,
    test_reference,
    treatment_arm
):
    """Calculate the full uplift curve, AUUC, and Qini."""

    (
        evaluation_table,
        treatment_probability,
        control_probability
    ) = _prepare_evaluation_table(
        potential_outcomes,
        test_reference,
        treatment_arm
    )

    cumulative_gain = _calculate_cumulative_gain(
        evaluation_table,
        treatment_arm,
        treatment_probability,
        control_probability
    )

    total_rows = len(evaluation_table)

    target_fraction = (
        np.arange(total_rows + 1)
        / total_rows
    )

    auuc = np.trapz(
        cumulative_gain,
        target_fraction
    )

    random_gain = (
        target_fraction
        * cumulative_gain[-1]
    )

    qini = np.trapz(
        cumulative_gain - random_gain,
        target_fraction
    )

    curve = pd.DataFrame({
        "target_fraction": target_fraction,
        "cumulative_gain": cumulative_gain,
    })

    summary = {
        "treatment": treatment_arm,
        "auuc": auuc,
        "qini": qini,
        "final_cumulative_gain": cumulative_gain[-1],
    }

    return summary, curve