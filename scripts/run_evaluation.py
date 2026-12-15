import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    log_loss
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utility.uplift import (
    calculate_uplift,
    add_treatment_recommendations,
)

from src.utility.uplift_metrics import (
    calculate_uplift_at_k,
    calculate_curve_metrics
)

from src.utility.evaluation import (
    evaluate_potential_outcomes,
)

PREDICTIONS_DIR = (
    PROJECT_ROOT
    / "results"
    / "predictions"
)

EVALUATION_DIR = (
    PROJECT_ROOT
    / "results"
    / "evaluation"
)

EVALUATION_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def load_prediction_files():
    """Load the saved test reference and model predictions."""

    test_reference = pd.read_csv(
        PREDICTIONS_DIR / "test_reference.csv"
    )

    random_predictions = pd.read_csv(
        PREDICTIONS_DIR / "random_predictions.csv"
    )

    logistic_predictions = pd.read_csv(
        PREDICTIONS_DIR / "logistic_predictions.csv"
    )

    lightgbm_predictions = pd.read_csv(
        PREDICTIONS_DIR / "lightgbm_predictions.csv"
    )

    t_learner_predictions = pd.read_csv(
        PREDICTIONS_DIR / "t_learner_potential_outcomes.csv"
    )

    neural_predictions = pd.read_csv(
        PREDICTIONS_DIR / "neural_potential_outcomes.csv"
    )

    weighted_neural_predictions = pd.read_csv(
        PREDICTIONS_DIR
        / "neural_weighted_potential_outcomes.csv"
    )

    deep_nn_predictions = pd.read_csv(
        PREDICTIONS_DIR / "deep_nn_potential_outcomes.csv"
    )

    return {
        "test_reference": test_reference,
        "random": random_predictions,
        "logistic": logistic_predictions,
        "lightgbm": lightgbm_predictions,
        "t_learner": t_learner_predictions,
        "neural": neural_predictions,
        "neural_weighted": weighted_neural_predictions,
        "deep_nn": deep_nn_predictions,
    }


def validate_row_ids(prediction_files):
    """Confirm that every prediction file uses the same test rows."""

    reference_ids = set(
        prediction_files["test_reference"]["row_id"]
    )

    for name, table in prediction_files.items():
        current_ids = set(table["row_id"])

        if current_ids != reference_ids:
            raise ValueError(
                f"Row IDs do not match for {name}."
            )

    print("All prediction files use matching row IDs.")


def evaluate_saved_models(prediction_files):
    """Calculate factual test metrics from saved predictions."""

    reference = prediction_files["test_reference"]

    y_test = reference["outcome"]
    test_treatments = reference["treatment"]

    metrics = []

    # Logistic Regression and LightGBM
    for model_name in ["random", "logistic", "lightgbm"]:
        predictions = prediction_files[model_name]

        probability = predictions["probability"]
        prediction = predictions["prediction"]

        metrics.append({
            "model": model_name,
            "accuracy": accuracy_score(
                y_test,
                prediction
            ),
            "roc_auc": roc_auc_score(
                y_test,
                probability
            ),
            "log_loss": log_loss(
                y_test,
                probability
            ),
        })

    # T-Learner and neural model
    for model_name in [
        "t_learner",
        "neural",
        "neural_weighted",
        "deep_nn",
    ]:
        potential_outcomes = (
            prediction_files[model_name]
            .drop(columns=["row_id"])
        )

        model_metrics = (
            evaluate_potential_outcomes(
                potential_outcomes=potential_outcomes,
                reference=reference
            )
        )

        metrics.append({
            "model": model_name,
            "accuracy": model_metrics["accuracy"],
            "roc_auc": model_metrics["roc_auc"],
            "log_loss": model_metrics["log_loss"],
        })

    return pd.DataFrame(metrics)

def evaluate_uplift_models(prediction_files):
    """Calculate uplift and treatment recommendations."""

    summaries = []

    for model_name in [
        "t_learner",
        "neural",
        "neural_weighted",
        "deep_nn",
    ]:
        predictions = prediction_files[model_name]

        row_ids = predictions["row_id"]

        potential_outcomes = predictions.drop(
            columns=["row_id"]
        )

        potential_outcomes = calculate_uplift(
            potential_outcomes
        )

        potential_outcomes = (
            add_treatment_recommendations(
                potential_outcomes
            )
        )

        output = pd.concat(
            [
                row_ids.reset_index(drop=True),
                potential_outcomes.reset_index(drop=True)
            ],
            axis=1
        )

        output.to_csv(
            EVALUATION_DIR
            / f"{model_name}_uplift_recommendations.csv",
            index=False
        )

        summary = (
            potential_outcomes
            .groupby("recommended_treatment")
            .agg(
                customers=(
                    "recommended_treatment",
                    "size"
                ),
                average_best_uplift=(
                    "best_uplift",
                    "mean"
                )
            )
            .reset_index()
        )

        summary.insert(
            0,
            "model",
            model_name
        )

        summaries.append(summary)

    return pd.concat(
        summaries,
        ignore_index=True
    )

def evaluate_uplift_at_10_percent(prediction_files):
    """Evaluate the top 10% of customers by predicted uplift."""

    test_reference = prediction_files[
        "test_reference"
    ]

    uplift_results = []

    for model_name in [
        "t_learner",
        "neural",
        "neural_weighted",
        "deep_nn",
    ]:
        predictions = prediction_files[
            model_name
        ]

        potential_outcomes = predictions.drop(
            columns=["row_id"]
        )

        potential_outcomes = calculate_uplift(
            potential_outcomes
        )

        prediction_table = pd.concat(
            [
                predictions["row_id"]
                .reset_index(drop=True),
                potential_outcomes
                .reset_index(drop=True)
            ],
            axis=1
        )

        for treatment_arm in [1, 2, 3]:
            result = calculate_uplift_at_k(
                potential_outcomes=prediction_table,
                test_reference=test_reference,
                treatment_arm=treatment_arm,
                fraction=0.10
            )

            result["model"] = model_name
            uplift_results.append(result)

    uplift_at_10_table = pd.DataFrame(
        uplift_results
    )

    uplift_at_10_table.to_csv(
        EVALUATION_DIR
        / "uplift_at_10_percent.csv",
        index=False
    )

    print("\nUplift-at-10%:")
    print(uplift_at_10_table)

    return uplift_at_10_table

def evaluate_auuc_and_qini(prediction_files):
    """Calculate AUUC and Qini for each model and treatment."""

    test_reference = prediction_files[
        "test_reference"
    ]

    summaries = []
    curves = []

    for model_name in [
        "t_learner",
        "neural",
        "neural_weighted",
        "deep_nn",
    ]:
        predictions = prediction_files[
            model_name
        ]

        potential_outcomes = calculate_uplift(
            predictions.drop(columns=["row_id"])
        )

        prediction_table = pd.concat(
            [
                predictions["row_id"]
                .reset_index(drop=True),
                potential_outcomes
                .reset_index(drop=True)
            ],
            axis=1
        )

        for treatment_arm in [1, 2, 3]:
            summary, curve = calculate_curve_metrics(
                potential_outcomes=prediction_table,
                test_reference=test_reference,
                treatment_arm=treatment_arm
            )

            summary["model"] = model_name
            summaries.append(summary)

            curve["model"] = model_name
            curve["treatment"] = treatment_arm
            curves.append(curve)

    summary_table = pd.DataFrame(summaries)
    curve_table = pd.concat(
        curves,
        ignore_index=True
    )

    summary_table.to_csv(
        EVALUATION_DIR / "auuc_qini_summary.csv",
        index=False
    )

    curve_table.to_csv(
        EVALUATION_DIR / "uplift_curves.csv",
        index=False
    )

    print("\nAUUC and Qini summary:")
    print(summary_table)

    return summary_table, curve_table

def main():
    prediction_files = load_prediction_files()

    validate_row_ids(prediction_files)

    for name, table in prediction_files.items():
        print(
            f"{name} shape:",
            table.shape
        )
    
    model_metrics = evaluate_saved_models(
        prediction_files
    )

    print("\nModel metrics:")
    print(model_metrics)

    model_metrics.to_csv(
        EVALUATION_DIR / "model_metrics.csv",
        index=False
    )

    uplift_summary = evaluate_uplift_models(
        prediction_files
    )

    print("\nUplift summary:")
    print(uplift_summary)

    uplift_summary.to_csv(
        EVALUATION_DIR / "uplift_summary.csv",
        index=False
    )

    evaluate_uplift_at_10_percent(
        prediction_files
    )

    evaluate_auuc_and_qini(
        prediction_files
    )


if __name__ == "__main__":
    main()