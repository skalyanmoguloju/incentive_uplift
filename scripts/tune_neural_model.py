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

from src.utility.offer_features import (
    load_offer_features,
)

from src.utility.evaluation import (
    evaluate_potential_outcomes,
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
BATCH_SIZE = 256

MODEL_READY_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "model_ready"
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


TUNING_CONFIGURATIONS = []

trial_number = 1

for scheduler_name in ["none", "plateau"]:
    for seed in [42, 123, 2024]:
        TUNING_CONFIGURATIONS.append(
            {
                "trial": trial_number,
                "seed": seed,
                "optimizer": "adamw",
                "learning_rate": 0.001,
                "weight_decay": 0.0005,
                "scheduler": scheduler_name,
            }
        )

        trial_number += 1

def set_seed(seed = SEED):
    """Set random seeds for reproducible trials."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_validation_reference(data):
    """Create the actual treatment/outcome table for validation rows."""

    validation_rows = data["split"].eq("validation")

    return pd.DataFrame({
        "row_id": (
            data["training_table"]
            .loc[validation_rows, "row_id"]
            .reset_index(drop=True)
        ),
        "treatment": (
            data["treatment"]
            .loc[validation_rows]
            .reset_index(drop=True)
        ),
        "outcome": (
            data["outcome"]
            .loc[validation_rows]
            .reset_index(drop=True)
        ),
    })


def create_validation_predictions(
    model,
    torch_data,
    device
):
    """Generate potential-outcome probabilities for validation rows."""

    model.eval()

    with torch.no_grad():
        validation_logits = model(
            torch_data["X_validation"].to(device),
            torch_data[
                "treatment_offer_features_validation"
            ].to(device)
        )

        validation_probabilities = torch.sigmoid(
            validation_logits
        ).cpu().numpy()

    return pd.DataFrame(
        validation_probabilities,
        columns=[
            "probability_treatment_0",
            "probability_treatment_1",
            "probability_treatment_2",
            "probability_treatment_3",
        ]
    )


def main():
    print("Starting neural-model tuning...")

    data = load_model_ready_data(
        MODEL_READY_DIR
    )

    offer_table = load_offer_features(
        PORTFOLIO_PATH
    )

    offer_feature_columns = [
        "reward",
        "difficulty",
        "duration",
        "channel_count"
    ]

    treatment_offer_features = torch.tensor(
        offer_table[
            offer_feature_columns
        ].to_numpy(),
        dtype=torch.float32
    )

    print(
        "Treatment offer features:",
        treatment_offer_features.shape
    )

    validation_reference = (
        create_validation_reference(data)
    )

    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    tuning_results = []

    for configuration in TUNING_CONFIGURATIONS:
        set_seed(configuration["seed"])

        print(
            f"\nStarting trial "
            f"{configuration['trial']}..."
        )

        torch_data = create_torch_data(
            data=data,
            batch_size=BATCH_SIZE,
            seed=configuration["seed"],
            treatment_offer_features=(
                treatment_offer_features
            )
        )

        model = MultiTreatmentUpliftModel(
            input_features=data["features"].shape[1],
            hidden_features=64,
            representation_features=32,
            n_treatments=N_TREATMENTS, 
            dropout_rate=0.0,
            treatment_embedding_features=0,
            tower_hidden_features=32,
            offer_features=4
        ).to(device)

        if configuration["optimizer"] == "adam":
            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=configuration["learning_rate"],
                weight_decay=configuration["weight_decay"]
            )
        else:
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=configuration["learning_rate"],
                weight_decay=configuration["weight_decay"]
            )

        scheduler_name = configuration["scheduler"]

        scheduler = None

        if scheduler_name == "plateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=0.5,
                patience=2,
                min_lr=0.00001
            )
        model, history = run(
            model=model,
            train_loader=torch_data["train_loader"],
            validation_loader=torch_data["validation_loader"],
            optimizer=optimizer,
            loss_function=weighted_factual_loss,
            epochs=10,
            device=device,
            checkpoint_path=None,
            scheduler=scheduler
        )

        validation_potential_outcomes = (
            create_validation_predictions(
                model=model,
                torch_data=torch_data,
                device=device
            )
        )

        validation_metrics = (
            evaluate_potential_outcomes(
                potential_outcomes=(
                    validation_potential_outcomes
                ),
                reference=validation_reference
            )
        )

        result = {
            **configuration,
            "best_validation_loss": min(
                history["validation_loss"]
            ),
            **validation_metrics,
        }

        tuning_results.append(result)

        print(
            "Validation ROC-AUC:",
            result["roc_auc"]
        )

        print(
            "Validation log loss:",
            result["log_loss"]
        )

        print(
            "Mean validation AUUC:",
            result["mean_auuc"]
        )

        print(
            "Mean validation Qini:",
            result["mean_qini"]
        )

    tuning_table = pd.DataFrame(
        tuning_results
    )

    tuning_table = tuning_table.sort_values(
        by=[
            "mean_auuc",
            "mean_qini"
        ],
        ascending=[
            False,
            False
        ]
    ).reset_index(drop=True)

    EVALUATION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        EVALUATION_DIR
        / "neural_tuning_results.csv"
    )

    tuning_table.to_csv(
        output_path,
        index=False
    )

    print("\nTuning results:")
    print(tuning_table)

    print("\nBest configuration:")
    print(tuning_table.iloc[0])

    print(
        "\nSaved tuning results to:",
        output_path
    )


if __name__ == "__main__":
    main()