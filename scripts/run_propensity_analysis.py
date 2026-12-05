import sys
from pathlib import Path

import pandas as pd
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utility.data import load_model_ready_data
from src.utility.propensity import (
    train_propensity_model,
    predict_propensities,
)


MODEL_READY_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "model_ready"
)

PROPENSITY_DIR = (
    PROJECT_ROOT
    / "results"
    / "propensity"
)


def main():
    print("Starting propensity analysis...")

    data = load_model_ready_data(
        MODEL_READY_DIR
    )

    features = data["features"]
    treatment = data["treatment"]
    split = data["split"]
    training_table = data["training_table"]

    train_rows = split.eq("train")

    propensity_model = train_propensity_model(
        features_train=features.loc[train_rows],
        treatment_train=treatment.loc[train_rows]
    )

    propensity_probabilities = predict_propensities(
        propensity_model=propensity_model,
        features=features
    )

    propensity_columns = [
        f"propensity_treatment_{treatment_class}"
        for treatment_class in propensity_model.classes_
    ]

    propensity_table = pd.DataFrame(
        propensity_probabilities,
        columns=propensity_columns
    )

    propensity_table.insert(
        0,
        "row_id",
        training_table["row_id"].to_numpy()
    )

    propensity_table["actual_treatment"] = (
        treatment.to_numpy()
    )

    propensity_table["split"] = (
        split.to_numpy()
    )


    print("\nTreatment counts:")
    print(
        propensity_table["actual_treatment"].value_counts()
        .sort_index()
    )

    print("\nPropensity ranges:")

    for column in propensity_columns:
        print(
            column,
            "minimum:",
            propensity_table[column].min(),
            "maximum:",
            propensity_table[column].max(),
            "1% percentile:",
            propensity_table[column].quantile(0.01)
        )

    probability_matrix = (
        propensity_table[propensity_columns].to_numpy()
    )

    actual_treatments = (
        propensity_table["actual_treatment"].to_numpy()
    )

    assigned_propensity = probability_matrix[
        np.arange(len(propensity_table)),
        actual_treatments
    ]

    propensity_table["assigned_propensity"] = (
        assigned_propensity
    )

    propensity_table["sample_weight"] = (
        1.0 / assigned_propensity
    )

    print("\nAssigned-treatment propensity:")
    print("Minimum:", assigned_propensity.min())
    print("1% percentile:", np.quantile(assigned_propensity, 0.01))
    print("Median:", np.median(assigned_propensity))
    print(
        "Rows below 0.01:",
        int((assigned_propensity < 0.01).sum())
    )
    print(
        "Rows below 0.05:",
        int((assigned_propensity < 0.05).sum())
    )


    PROPENSITY_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        PROPENSITY_DIR
        / "treatment_propensities.csv"
    )

    propensity_table.to_csv(
        output_path,
        index=False
    )

    print(
        "Propensity table shape:",
        propensity_table.shape
    )

    print(
        "Propensity columns:",
        propensity_columns
    )

    print(
        "Saved to:",
        output_path
    )

if __name__ == "__main__":
    main()