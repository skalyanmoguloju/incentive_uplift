import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


from src.utility.data import (
    load_model_ready_data,
    create_torch_data,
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

from src.baselines.random_baseline import (
    train_random_baseline,
)

from src.training.trainer import (
    run,
    weighted_factual_loss,
)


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

MODEL_RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

PREDICTIONS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.backends.mps.is_available():
        torch.mps.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def main():
    set_seed()

    data = load_model_ready_data(
        MODEL_READY_DIR
    )

    features = data["features"]
    treatment = data["treatment"]
    outcome = data["outcome"]
    split = data["split"]

    train_rows = split.eq("train")
    test_rows = split.eq("test")

    y_train = outcome.loc[train_rows]

    test_row_ids = (
        data["training_table"]
        .loc[test_rows, "row_id"]
        .reset_index(drop=True)
    )

    test_reference = pd.DataFrame({
        "row_id": test_row_ids,
        "treatment": (
            treatment
            .loc[test_rows]
            .reset_index(drop=True)
        ),
        "outcome": (
            outcome
            .loc[test_rows]
            .reset_index(drop=True)
        ),
    })

    test_reference.to_csv(
        PREDICTIONS_DIR / "test_reference.csv",
        index=False
    )
    
    logistic_input = create_logistic_model_input(
        features,
        treatment
    )

    logistic_X_train = logistic_input.loc[train_rows]
    logistic_X_test = logistic_input.loc[test_rows]

    # Random baseline
    print("------ Random baseline Start--------")

    random_model = train_random_baseline(
        X_train=logistic_X_train,
        y_train=y_train
    )

    random_probability = (
        random_model.predict_proba(
            logistic_X_test
        )[:, 1]
    )

    random_prediction = (
        random_probability >= 0.5
    ).astype(int)

    random_predictions = pd.DataFrame({
        "row_id": test_row_ids,
        "probability": random_probability,
        "prediction": random_prediction,
    })

    random_predictions.to_csv(
        PREDICTIONS_DIR / "random_predictions.csv",
        index=False
    )

    print("------ Random baseline End--------")

    # Logistic Regression
    print("------ Logistic Regression Start--------")


    logistic_model = train_logistic_regression(
        logistic_X_train,
        y_train
    )

    logistic_probability = (
        logistic_model
        .predict_proba(logistic_X_test)[:, 1]
    )

    logistic_prediction = (
        logistic_probability >= 0.5
    ).astype(int)

    logistic_predictions = pd.DataFrame({
        "row_id": test_row_ids,
        "probability": logistic_probability,
        "prediction": logistic_prediction,
    })

    logistic_predictions.to_csv(
        PREDICTIONS_DIR / "logistic_predictions.csv",
        index=False
    )

    print("------ Logistic Regression End--------")

    # LightGBM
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

    lightgbm_probability = (
        lightgbm_model
        .predict_proba(logistic_X_test)[:, 1]
    )

    lightgbm_prediction = (
        lightgbm_probability >= 0.5
    ).astype(int)

    lightgbm_predictions = pd.DataFrame({
        "row_id": test_row_ids,
        "probability": lightgbm_probability,
        "prediction": lightgbm_prediction,
    })

    lightgbm_predictions.to_csv(
        PREDICTIONS_DIR / "lightgbm_predictions.csv",
        index=False
    )

    print("------ LightGBM End--------")

    # T-Learner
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

    t_learner_output = pd.concat(
        [
            test_row_ids.to_frame(),
            t_learner_potential_outcomes
            .reset_index(drop=True)
        ],
        axis=1
    )

    t_learner_output.to_csv(
        PREDICTIONS_DIR
        / "t_learner_potential_outcomes.csv",
        index=False
    )

    print("------ T-Learner End--------")

    # Neural multi-treatment model
    print(
        "------ Neural multi-treatment model Start--------"
    )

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
        hidden_features=64,
        representation_features=32,
        n_treatments=N_TREATMENTS,
        dropout_rate=0.0,
        treatment_embedding_features=0,
        tower_hidden_features=32
    ).to(device)

    optimizer = torch.optim.Adam(
        neural_model.parameters(),
        lr=0.001
    )

    loss_function = weighted_factual_loss

    checkpoint_path = (
        MODEL_RESULTS_DIR
        / "base_multi_treatment_best.pt"
    )

    neural_model, _ = run(
        model=neural_model,
        train_loader=torch_data["train_loader"],
        validation_loader=torch_data["validation_loader"],
        optimizer=optimizer,
        loss_function=loss_function,
        epochs=EPOCHS,
        device=device,
        checkpoint_path=checkpoint_path
    )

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

    neural_output = pd.concat(
        [
            test_row_ids.to_frame(),
            neural_potential_outcomes
        ],
        axis=1
    )

    neural_output.to_csv(
        PREDICTIONS_DIR
        / "neural_potential_outcomes.csv",
        index=False
    )

    print(
        "------ Neural multi-treatment model End--------"
    )

    print("\nModel training and prediction saving completed.")


if __name__ == "__main__":
    main()