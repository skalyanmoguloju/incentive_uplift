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

from src.utility.uplift import (
    calculate_uplift,
    add_treatment_recommendations,
)

from src.models.multi_treatment_uplift import (
    MultiTreatmentUpliftModel,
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

PROPENSITY_PATH = (
    PROJECT_ROOT
    / "results"
    / "propensity"
    / "treatment_propensities.csv"
)

MODEL_RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "models"
)

PREDICTIONS_DIR = (
    PROJECT_ROOT
    / "results"
    / "predictions"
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
    print("------ Weighted neural model Start--------")

    set_seed()

    data = load_model_ready_data(
        MODEL_READY_DIR
    )

    propensity_table = pd.read_csv(
        PROPENSITY_PATH
    )

    expected_row_ids = (
        data["training_table"]["row_id"].to_numpy()
    )

    actual_row_ids = (
        propensity_table["row_id"].to_numpy()
    )

    if not np.array_equal(
        expected_row_ids,
        actual_row_ids
    ):
        raise ValueError(
            "Propensity row IDs do not match model-ready row IDs."
        )

    sample_weights = (
        propensity_table["sample_weight"].to_numpy()
    )

    torch_data = create_torch_data(
        data=data,
        batch_size=BATCH_SIZE,
        seed=SEED,
        sample_weights=sample_weights
    )

    print("Sample weights:", sample_weights.shape)
    print(
        "Training batch:",
        next(iter(torch_data["train_loader"]))[0].shape
    )

    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    weighted_model = MultiTreatmentUpliftModel(
        input_features=data["features"].shape[1],
        hidden_features=64,
        representation_features=32,
        n_treatments=N_TREATMENTS,
        dropout_rate=0.0,
        treatment_embedding_features=0,
        tower_hidden_features=32,
    ).to(device)

    optimizer = torch.optim.AdamW(
        weighted_model.parameters(),
        lr=0.001,
        weight_decay=0.0005
    )

    checkpoint_path = (
        MODEL_RESULTS_DIR
        / "propensity_weighted_multi_treatment_best.pt"
    )

    MODEL_RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    weighted_model, history = run(
        model=weighted_model,
        train_loader=torch_data["train_loader"],
        validation_loader=torch_data["validation_loader"],
        optimizer=optimizer,
        loss_function=weighted_factual_loss,
        epochs=EPOCHS,
        device=device,
        checkpoint_path=checkpoint_path
    )

    test_rows = data["split"].eq("test")

    test_row_ids = (
        data["training_table"]
        .loc[test_rows, "row_id"]
        .reset_index(drop=True)
    )

    weighted_model.eval()

    with torch.no_grad():
        test_logits = weighted_model(
            torch_data["X_test"].to(device)
        )

        test_probabilities = torch.sigmoid(
            test_logits
        ).cpu().numpy()

    weighted_potential_outcomes = pd.DataFrame(
        test_probabilities,
        columns=[
            "probability_treatment_0",
            "probability_treatment_1",
            "probability_treatment_2",
            "probability_treatment_3",
        ]
    )

    weighted_potential_outcomes = calculate_uplift(
        weighted_potential_outcomes
    )

    weighted_potential_outcomes = (
        add_treatment_recommendations(
            weighted_potential_outcomes
        )
    )

    weighted_output = pd.concat(
        [
            test_row_ids.to_frame(),
            weighted_potential_outcomes
        ],
        axis=1
    )

    PREDICTIONS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    prediction_path = (
        PREDICTIONS_DIR
        / "neural_weighted_potential_outcomes.csv"
    )

    weighted_output.to_csv(
        prediction_path,
        index=False
    )

    print(
        "Weighted model checkpoint saved to:",
        checkpoint_path
    )

    print(
        "Weighted predictions saved to:",
        prediction_path
    )

    print(
        "Weighted potential-outcome table:",
        weighted_output.shape
    )

    print("------ Weighted neural model End--------")


if __name__ == "__main__":
    main()