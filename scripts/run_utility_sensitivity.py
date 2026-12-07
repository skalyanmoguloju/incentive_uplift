import json
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utility.business_metrics import (
    calculate_policy_utility,
    create_treatment_costs,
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

MODEL_NAMES = [
    "t_learner",
    "neural",
    "neural_weighted",
]

CONVERSION_VALUES = [
    10.0,
    20.0,
    30.0,
    50.0,
]

PROFIT_MARGINS = [
    0.20,
    0.30,
    0.40,
    0.50,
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
    print(
        "Starting utility sensitivity analysis..."
    )

    portfolio = load_portfolio()

    treatment_costs = (
        create_treatment_costs(
            portfolio
        )
    )

    sensitivity_results = []

    for model_name in MODEL_NAMES:
        prediction_path = (
            EVALUATION_DIR
            / f"{model_name}_"
            "uplift_recommendations.csv"
        )

        print(
            f"Loading {model_name} predictions..."
        )

        predictions = pd.read_csv(
            prediction_path
        )

        for value_per_conversion in (
            CONVERSION_VALUES
        ):
            for profit_margin in (
                PROFIT_MARGINS
            ):
                _, summary = (
                    calculate_policy_utility(
                        predictions=predictions,
                        treatment_costs=treatment_costs,
                        value_per_conversion=(
                            value_per_conversion
                        ),
                        profit_margin=profit_margin,
                    )
                )

                sensitivity_results.append({
                    "model": model_name,
                    "value_per_conversion": (
                        value_per_conversion
                    ),
                    "profit_margin": profit_margin,
                    **summary,
                })

    sensitivity_table = pd.DataFrame(
        sensitivity_results
    )

    sensitivity_table = (
        sensitivity_table
        .sort_values(
            by=[
                "value_per_conversion",
                "profit_margin",
                "expected_net_profit",
            ],
            ascending=[
                True,
                True,
                False,
            ],
        )
        .reset_index(drop=True)
    )

    EVALUATION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        EVALUATION_DIR
        / "utility_sensitivity.csv"
    )

    sensitivity_table.to_csv(
        output_path,
        index=False
    )

    print(
        "\nUtility sensitivity results:"
    )

    print(
        sensitivity_table.to_string(
            index=False
        )
    )

    print(
        "\nSaved sensitivity results to:",
        output_path
    )


if __name__ == "__main__":
    main()