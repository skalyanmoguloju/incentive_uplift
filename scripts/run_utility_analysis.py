import json
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


from src.utility.business_metrics import (
    create_treatment_costs,
    calculate_policy_utility,
    summarize_utility_by_treatment,
)


EVALUATION_DIR = (
    PROJECT_ROOT
    / "results"
    / "evaluation"
)

PORTFOLIO_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "portfolio.json"
)

VALUE_PER_CONVERSION = 20.0
PROFIT_MARGIN = 0.30

MODEL_NAMES = [
    "t_learner",
    "neural",
    "neural_weighted",
]


def load_portfolio():
    """Load the JSON-lines portfolio file."""

    records = []

    with PORTFOLIO_PATH.open(
        encoding="utf-8"
    ) as file:
        for line in file:
            if line.strip():
                records.append(
                    json.loads(line)
                )

    return pd.DataFrame(records)


def main():
    print("Starting utility analysis...")

    EVALUATION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    portfolio = load_portfolio()

    treatment_costs = (
        create_treatment_costs(
            portfolio
        )
    )

    print("\nAverage reward by offer type:")
    print(
        portfolio
        .groupby("offer_type")["reward"]
        .mean()
    )

    print("\nTreatment cost proxies:")
    print(treatment_costs)

    all_summaries = []
    all_treatment_summaries = []

    for model_name in MODEL_NAMES:
        prediction_path = (
            EVALUATION_DIR
            / f"{model_name}_"
            "uplift_recommendations.csv"
        )

        print(
            f"\nLoading {model_name} predictions..."
        )

        predictions = pd.read_csv(
            prediction_path
        )

        utility_table, summary = (
            calculate_policy_utility(
                predictions=predictions,
                treatment_costs=treatment_costs,
                value_per_conversion=(
                    VALUE_PER_CONVERSION
                ),
                profit_margin=PROFIT_MARGIN
            )
        )

        summary["model"] = model_name

        all_summaries.append(
            summary
        )

        treatment_summary = (
            summarize_utility_by_treatment(
                utility_table=utility_table,
                model_name=model_name
            )
        )

        all_treatment_summaries.append(
            treatment_summary
        )

        utility_table.to_csv(
            EVALUATION_DIR
            / f"{model_name}_utility.csv",
            index=False
        )

        print(
            f"Saved {model_name} utility details."
        )

    utility_summary = pd.DataFrame(
        all_summaries
    )

    utility_summary = utility_summary[
        [
            "model",
            "customers",
            "expected_incremental_conversions",
            "incentive_cost",
            "expected_incremental_revenue",
            "expected_net_profit",
            "roi",
        ]
    ]

    utility_summary.to_csv(
        EVALUATION_DIR
        / "utility_summary.csv",
        index=False
    )

    utility_by_treatment = pd.concat(
        all_treatment_summaries,
        ignore_index=True
    )

    utility_by_treatment.to_csv(
        EVALUATION_DIR
        / "utility_by_treatment.csv",
        index=False
    )

    print("\nUtility summary:")
    print(utility_summary.to_string(index=False))

    print("\nUtility by treatment:")
    print(
        utility_by_treatment.to_string(
            index=False
        )
    )

    print(
        "\nSaved utility results to:",
        EVALUATION_DIR
    )


if __name__ == "__main__":
    main()