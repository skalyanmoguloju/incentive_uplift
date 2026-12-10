import random
import sys
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.deep_s_learner import (
    create_training_components,
    evaluate_validation_fit,
    predict_potential_outcomes,
    prepare_s_learner_data,
    run_training,
)
from src.utility.data import load_model_ready_data
from src.utility.uplift import (
    add_treatment_recommendations,
    calculate_uplift,
)


SEED = 42
MODEL_READY_DIR = PROJECT_ROOT / "data" / "processed" / "model_ready"


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    data = load_model_ready_data(MODEL_READY_DIR)
    prepared_data = prepare_s_learner_data(
        data["features"],
        data["treatment"],
        data["outcome"],
        data["split"],
        batch_size=256,
        seed=SEED,
    )

    model, optimizer, loss_function = create_training_components()
    model, _ = run_training(
        model,
        prepared_data["train_loader"],
        prepared_data["validation_loader"],
        optimizer,
        loss_function,
        max_epochs=40,
        early_stopping_patience=5,
        checkpoint_path=(
            PROJECT_ROOT
            / "results"
            / "models"
            / "deep_s_learner_best.pt"
        ),
    )

    metrics = evaluate_validation_fit(
        model,
        prepared_data["validation_loader"],
    )
    print(
        "Validation | "
        f"Accuracy: {metrics['accuracy']:.4f} | "
        f"ROC-AUC: {metrics['roc_auc']:.4f} | "
        f"Log loss: {metrics['log_loss']:.4f}"
    )

    test_mask = data["split"].eq("test")
    potential_outcomes = predict_potential_outcomes(
        model,
        prepared_data["X_test"],
        data["training_table"].loc[test_mask, "row_id"],
    )
    potential_outcomes = calculate_uplift(potential_outcomes)
    potential_outcomes = add_treatment_recommendations(
        potential_outcomes
    )
    predictions_path = (
        PROJECT_ROOT
        / "results"
        / "predictions"
        / "deep_nn_potential_outcomes.csv"
    )
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    potential_outcomes.to_csv(predictions_path, index=False)


if __name__ == "__main__":
    main()
