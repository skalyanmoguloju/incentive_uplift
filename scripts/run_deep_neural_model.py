import random
import sys
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.deep_s_learner import (
    create_training_components,
    prepare_s_learner_data,
    run_training,
)
from src.utility.data import load_model_ready_data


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
    run_training(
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


if __name__ == "__main__":
    main()
