import json
from pathlib import Path

import pandas as pd


def load_offer_features(portfolio_path):
    records = []

    with Path(portfolio_path).open(
        encoding="utf-8"
    ) as stream:
        for line in stream:
            if line.strip():
                records.append(json.loads(line))

    portfolio = pd.DataFrame(records)

    portfolio["channel_count"] = (
        portfolio["channels"].apply(len)
    )

    portfolio["offer_type_code"] = (
        portfolio["offer_type"]
        .map({
            "bogo": 1,
            "discount": 2,
            "informational": 3,
        })
    )

    offer_features = (
        portfolio
        .groupby("offer_type_code")
        .agg(
            reward=("reward", "mean"),
            difficulty=("difficulty", "mean"),
            duration=("duration", "mean"),
            channel_count=("channel_count", "mean"),
        )
        .reset_index()
    )

    control_row = pd.DataFrame({
        "offer_type_code": [0],
        "reward": [0.0],
        "difficulty": [0.0],
        "duration": [0.0],
        "channel_count": [0.0],
    })

    offer_feature_table = pd.concat(
        [
            control_row,
            offer_features
        ],
        ignore_index=True
    )

    numeric_columns = [
        "reward",
        "difficulty",
        "duration",
        "channel_count"
    ]

    column_means = (
        offer_feature_table[numeric_columns]
        .mean()
    )

    column_stds = (
        offer_feature_table[numeric_columns]
        .std(ddof=0)
        .replace(0, 1)
    )

    offer_feature_table[numeric_columns] = (
        offer_feature_table[numeric_columns]
        - column_means
    ) / column_stds

    return offer_feature_table