import math

import pandas as pd


def calculate_uplift_at_k(
    potential_outcomes,
    test_reference,
    treatment_arm,
    fraction=0.10
):
    """
    Calculate uplift-at-k for one treatment arm.

    Customers are ranked by predicted uplift.
    The top fraction is evaluated against the no-offer group.
    """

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
    )

    total_rows = len(evaluation_table)

    k = max(
        1,
        math.ceil(total_rows * fraction)
    )

    top_k = evaluation_table.head(k)

    treatment_rows = (
        top_k["treatment"] == treatment_arm
    )

    control_rows = (
        top_k["treatment"] == 0
    )

    treatment_purchase_rate = (
        top_k.loc[treatment_rows, "outcome"].mean()
    )

    control_purchase_rate = (
        top_k.loc[control_rows, "outcome"].mean()
    )

    uplift_at_k = (
        treatment_purchase_rate
        - control_purchase_rate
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
    }