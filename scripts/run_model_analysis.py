import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


# Make the project root importable
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


from src.utility.data import (
    load_model_ready_data,
    create_torch_data,
)
from src.utility.evaluation import evaluate_binary_model
from src.utility.uplift import (
    add_treatment_recommendations,
    evaluate_factual_potential_outcomes,
    calculate_uplift,
)
from src.baselines.logistic_regression import (
    create_logistic_model_input,
    train_logistic_regression,
)
from src.baselines.lightgbm_model import train_lightgbm
from src.baselines.t_learner import (
    train_t_learner,
    predict_potential_outcomes,
)
from src.models.multi_treatment_uplift import (
    MultiTreatmentUpliftModel,
)
from src.training.trainer import run


SEED = 42
N_TREATMENTS = 4
EPOCHS = 10
BATCH_SIZE = 256

MODEL_READY_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "model_ready"
)

RESULTS_DIR = PROJECT_ROOT / "results"
MODEL_RESULTS_DIR = RESULTS_DIR / "models"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"

MODEL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.backends.mps.is_available():
        torch.mps.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def evaluate_and_print(name, results):
    validation_metrics = results["validation_metrics"]
    test_metrics = results["test_metrics"]

    print(f"\n{name}")
    print("Validation accuracy:", validation_metrics["accuracy"])
    print("Validation ROC-AUC:", validation_metrics["roc_auc"])
    print("Validation log loss:", validation_metrics["log_loss"])
    print("Test accuracy:", test_metrics["accuracy"])
    print("Test ROC-AUC:", test_metrics["roc_auc"])
    print("Test log loss:", test_metrics["log_loss"])


def main():
    set_seed()

    # Load shared data
    data = load_model_ready_data(MODEL_READY_DIR)

    features = data["features"]
    treatment = data["treatment"]
    outcome = data["outcome"]
    split = data["split"]

    train_rows = split.eq("train")
    validation_rows = split.eq("validation")
    test_rows = split.eq("test")

    y_train = outcome.loc[train_rows]
    y_validation = outcome.loc[validation_rows]
    y_test = outcome.loc[test_rows]

    test_row_ids = (
        data["training_table"]
        .loc[test_rows, "row_id"]
        .reset_index(drop=True)
    )

    test_reference = pd.DataFrame({
        "row_id": test_row_ids,
        "treatment": treatment.loc[test_rows].reset_index(drop=True),
        "outcome": outcome.loc[test_rows].reset_index(drop=True),
    })

    test_reference.to_csv(
        PREDICTIONS_DIR / "test_reference.csv",
        index=False
    )

    # ---------------------------------------------------------
    # Logistic Regression
    # ---------------------------------------------------------

    print("------ Logistic Regression Start--------")
    logistic_input = create_logistic_model_input(
        features,
        treatment
    )

    logistic_X_train = logistic_input.loc[train_rows]
    logistic_X_validation = logistic_input.loc[validation_rows]
    logistic_X_test = logistic_input.loc[test_rows]

    logistic_model = train_logistic_regression(
        logistic_X_train,
        y_train
    )

    logistic_results = evaluate_binary_model(
        model=logistic_model,
        X_validation=logistic_X_validation,
        y_validation=y_validation,
        X_test=logistic_X_test,
        y_test=y_test
    )

    evaluate_and_print(
        "Logistic Regression",
        logistic_results
    )

    logistic_predictions = pd.DataFrame({
        "row_id": test_row_ids,
        "probability": logistic_results["test_probability"],
        "prediction": logistic_results["test_prediction"],
    })

    logistic_predictions.to_csv(
        PREDICTIONS_DIR / "logistic_predictions.csv",
        index=False
    )


    print("------ Logistic Regression End--------")

    # ---------------------------------------------------------
    # LightGBM
    # ---------------------------------------------------------

    print("------ LightGBM Start--------")
    lightgbm_parameters = {
         "n_estimators": 200,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "random_state": SEED,
        "verbosity": -1,
    }

    lightgbm_model = train_lightgbm(
        X_train=logistic_X_train,
        y_train=y_train,
        model_parameters=lightgbm_parameters
    )

    lightgbm_results = evaluate_binary_model(
        model=lightgbm_model,
        X_validation=logistic_X_validation,
        y_validation=y_validation,
        X_test=logistic_X_test,
        y_test=y_test
    )

    evaluate_and_print(
        "LightGBM",
        lightgbm_results
    )

    lightgbm_predictions = pd.DataFrame({
        "row_id": test_row_ids,
        "probability": lightgbm_results["test_probability"],
        "prediction": lightgbm_results["test_prediction"],
    })

    lightgbm_predictions.to_csv(
        PREDICTIONS_DIR / "lightgbm_predictions.csv",
        index=False
    )
    print("------ LightGBM End--------")

    # ---------------------------------------------------------
    # T-Learner
    # ---------------------------------------------------------

    print("------ T-Learner Start--------")
    t_learner_models = train_t_learner(
        features=features,
        treatment=treatment,
        outcome=outcome,
        train_rows=train_rows
    )

    test_features = features.loc[test_rows]

    t_learner_potential_outcomes = (
        predict_potential_outcomes(
            t_learner_models,
            test_features
        )
    )

    t_learner_potential_outcomes = calculate_uplift(
        t_learner_potential_outcomes
    )

    t_learner_potential_outcomes = (
        add_treatment_recommendations(
            t_learner_potential_outcomes
        )
    )

    t_learner_metrics = (
        evaluate_factual_potential_outcomes(
            potential_outcomes=t_learner_potential_outcomes,
            test_outcomes=y_test,
            test_treatments=treatment.loc[test_rows]
        )
    )

    print("\nT-Learner")
    print("Test accuracy:", t_learner_metrics["accuracy"])
    print("Test ROC-AUC:", t_learner_metrics["roc_auc"])
    print("Test log loss:", t_learner_metrics["log_loss"])

    t_learner_output = pd.concat(
        [
            test_row_ids.to_frame(),
            t_learner_potential_outcomes.reset_index(drop=True)
        ],
        axis=1
    )

    t_learner_output.to_csv(
        PREDICTIONS_DIR / "t_learner_potential_outcomes.csv",
        index=False
    )

    print("------ T-Learner End--------")
    # ---------------------------------------------------------
    # Neural multi-treatment model
    # ---------------------------------------------------------


    print("------ Neural multi-treatment model Start--------")
    torch_data = create_torch_data(
        data,
        batch_size=BATCH_SIZE,
        seed=SEED
    )

    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    neural_model = MultiTreatmentUpliftModel(
        input_features=features.shape[1],
        n_treatments=N_TREATMENTS
    ).to(device)

    optimizer = torch.optim.Adam(
        neural_model.parameters(),
        lr=0.001
    )

    loss_function = torch.nn.BCEWithLogitsLoss()

    checkpoint_path = (
        MODEL_RESULTS_DIR
        / "base_multi_treatment_best.pt"
    )

    neural_model, history = run(
        model=neural_model,
        train_loader=torch_data["train_loader"],
        validation_loader=torch_data["validation_loader"],
        optimizer=optimizer,
        loss_function=loss_function,
        epochs=EPOCHS,
        device=device,
        checkpoint_path=checkpoint_path
    )

    # Generate neural potential outcomes
    neural_model.eval()

    with torch.no_grad():
        neural_logits = neural_model(
            torch_data["X_test"].to(device)
        )

        neural_probabilities = torch.sigmoid(
            neural_logits
        ).cpu().numpy()

    neural_potential_outcomes = pd.DataFrame(
        neural_probabilities,
        columns=[
            "probability_treatment_0",
            "probability_treatment_1",
            "probability_treatment_2",
            "probability_treatment_3",
        ]
    )

    neural_potential_outcomes = calculate_uplift(
        neural_potential_outcomes
    )

    neural_potential_outcomes = (
        add_treatment_recommendations(
            neural_potential_outcomes
        )
    )

    neural_metrics = (
        evaluate_factual_potential_outcomes(
            potential_outcomes=neural_potential_outcomes,
            test_outcomes=outcome.loc[test_rows],
            test_treatments=treatment.loc[test_rows]
        )
    )

    neural_potential_outcomes.to_csv(
        PREDICTIONS_DIR
        / "neural_potential_outcomes.csv",
        index=False
    )

    print("\nNeural multi-treatment model")
    print("Test accuracy:", neural_metrics["accuracy"])
    print("Test ROC-AUC:", neural_metrics["roc_auc"])
    print("Test log loss:", neural_metrics["log_loss"])

    neural_output = pd.concat(
        [
            test_row_ids.to_frame(),
            neural_potential_outcomes.reset_index(drop=True)
        ],
        axis=1
    )

    neural_output.to_csv(
        PREDICTIONS_DIR / "neural_potential_outcomes.csv",
        index=False
    )
    
    print("------ Neural multi-treatment model End--------")

    print("\nAll model analysis completed.")


if __name__ == "__main__":
    main()