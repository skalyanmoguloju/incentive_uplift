import numpy as np
import pandas as pd


def create_treatment_costs(portfolio):
    """
    Create treatment cost proxies from portfolio rewards.

    Treatment mapping:
    0 = no offer
    1 = BOGO
    2 = discount
    3 = informational
    """

    average_reward_by_type = (
        portfolio
        .groupby("offer_type")["reward"]
        .mean()
    )

    treatment_costs = {
        0: 0.0,
        1: float(
            average_reward_by_type["bogo"]
        ),
        2: float(
            average_reward_by_type["discount"]
        ),
        3: 0.0,
    }

    return treatment_costs


def calculate_policy_utility(
    predictions,
    treatment_costs,
    value_per_conversion,
    profit_margin=0.30
):
    """
    Calculate expected utility for one model's recommendations.
    """

    result = predictions.copy()

    result[
        "expected_incremental_conversions"
    ] = (
        result["best_uplift"]
        .clip(lower=0)
    )

    result["incentive_cost"] = (
        result["recommended_treatment"]
        .map(treatment_costs)
        .fillna(0.0)
    )

    result[
        "expected_incremental_revenue"
    ] = (
        result[
            "expected_incremental_conversions"
        ]
        * value_per_conversion
    )

    result[
        "expected_incremental_profit"
    ] = (
        result[
            "expected_incremental_revenue"
        ]
        * profit_margin
    )

    result["expected_net_profit"] = (
        result[
            "expected_incremental_profit"
        ]
        - result["incentive_cost"]
    )

    total_cost = (
        result["incentive_cost"].sum()
    )

    total_net_profit = (
        result["expected_net_profit"].sum()
    )

    if total_cost > 0:
        roi = total_net_profit / total_cost
    else:
        roi = np.nan

    summary = {
        "customers": len(result),
        "expected_incremental_conversions": (
            result[
                "expected_incremental_conversions"
            ].sum()
        ),
        "incentive_cost": total_cost,
        "expected_incremental_revenue": (
            result[
                "expected_incremental_revenue"
            ].sum()
        ),
        "expected_net_profit": total_net_profit,
        "roi": roi,
    }

    return result, summary


def summarize_utility_by_treatment(
    utility_table,
    model_name
):
    """
    Summarize utility separately for each recommended treatment.
    """

    summary = (
        utility_table
        .groupby("recommended_treatment")
        .agg(
            customers=(
                "recommended_treatment",
                "size"
            ),
            expected_incremental_conversions=(
                "expected_incremental_conversions",
                "sum"
            ),
            incentive_cost=(
                "incentive_cost",
                "sum"
            ),
            expected_incremental_revenue=(
                "expected_incremental_revenue",
                "sum"
            ),
            expected_net_profit=(
                "expected_net_profit",
                "sum"
            )
        )
        .reset_index()
    )

    summary["roi"] = (
        summary["expected_net_profit"]
        / summary["incentive_cost"]
    ).where(
        summary["incentive_cost"] > 0
    )

    summary.insert(
        0,
        "model",
        model_name
    )

    return summary