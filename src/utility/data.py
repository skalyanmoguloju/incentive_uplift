import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset


def load_model_ready_data(model_ready_dir):
    """Load the prepared modeling data and metadata."""

    model_ready_dir = Path(model_ready_dir)

    training_table = pd.read_parquet(
        model_ready_dir / "training_table.parquet"
    )

    feature_table = pd.read_parquet(
        model_ready_dir / "X.parquet"
    )

    with open(model_ready_dir / "metadata.json") as file:
        metadata = json.load(file)

    feature_columns = metadata["feature_columns"]

    features = feature_table[feature_columns].copy()
    treatment = training_table["treatment"].copy()
    outcome = training_table["purchased"].copy()
    split = training_table["split"].copy()

    return {
        "training_table": training_table,
        "features": features,
        "treatment": treatment,
        "outcome": outcome,
        "split": split,
        "metadata": metadata,
    }


def create_torch_data(
    data,
    batch_size=256,
    seed=42,
    sample_weights=None,
    treatment_offer_features=None
):
    """Create normalized tensors and PyTorch DataLoaders."""

    features = torch.tensor(
        data["features"].to_numpy(),
        dtype=torch.float32
    )

    treatment = torch.tensor(
        data["treatment"].to_numpy(),
        dtype=torch.long
    )

    outcome = torch.tensor(
        data["outcome"].to_numpy(),
        dtype=torch.float32
    ).reshape(-1, 1)

    if sample_weights is not None:
        sample_weights = torch.tensor(
            sample_weights,
            dtype=torch.float32
        )

    if treatment_offer_features is not None:
        if hasattr(
            treatment_offer_features,
            "to_numpy"
        ):
            treatment_offer_features = (
                treatment_offer_features.to_numpy()
            )

        treatment_offer_features = torch.tensor(
            treatment_offer_features,
            dtype=torch.float32
        )

        if treatment_offer_features.shape != (4, 4):
            raise ValueError(
                "Expected treatment offer features "
                "with shape (4, 4)."
            )

    split = data["split"]

    train_mask = split.eq("train").to_numpy()
    validation_mask = split.eq("validation").to_numpy()
    test_mask = split.eq("test").to_numpy()

    if treatment_offer_features is not None:
        all_treatment_offer_features = (
            treatment_offer_features
            .unsqueeze(0)
            .repeat(len(features), 1, 1)
        )

    # Calculate normalization values using training data only
    training_mean = features[train_mask].mean(dim=0, keepdim=True)
    training_std = features[train_mask].std(
        dim=0, 
        keepdim=True,
        unbiased=False
    )

    # Prevent division by zero for constant columns
    training_std = torch.where(
        training_std == 0,
        torch.ones_like(training_std),
        training_std
    )

    features = (features - training_mean) / training_std

    X_train = features[train_mask]
    X_validation = features[validation_mask]
    X_test = features[test_mask]

    treatment_train = treatment[train_mask]
    treatment_validation = treatment[validation_mask]
    treatment_test = treatment[test_mask]

    outcome_train = outcome[train_mask]
    outcome_validation = outcome[validation_mask]
    outcome_test = outcome[test_mask]

    if treatment_offer_features is not None:
        treatment_offer_features_train = (
            all_treatment_offer_features[
                train_mask
            ]
        )

        treatment_offer_features_validation = (
            all_treatment_offer_features[
                validation_mask
            ]
        )

        treatment_offer_features_test = (
            all_treatment_offer_features[
                test_mask
            ]
        )

    if sample_weights is not None:
        sample_weights_train = sample_weights[train_mask]
        sample_weights_validation = sample_weights[validation_mask]
        sample_weights_test = sample_weights[test_mask]

    if (
        treatment_offer_features is not None
        and sample_weights is None
    ):
        train_dataset = TensorDataset(
            X_train,
            treatment_offer_features_train,
            treatment_train,
            outcome_train
        )

        validation_dataset = TensorDataset(
            X_validation,
            treatment_offer_features_validation,
            treatment_validation,
            outcome_validation
        )

        test_dataset = TensorDataset(
            X_test,
            treatment_offer_features_test,
            treatment_test,
            outcome_test
        )

    elif (
        treatment_offer_features is not None
        and sample_weights is not None
    ):
        train_dataset = TensorDataset(
            X_train,
            treatment_offer_features_train,
            treatment_train,
            outcome_train,
            sample_weights_train
        )

        validation_dataset = TensorDataset(
            X_validation,
            treatment_offer_features_validation,
            treatment_validation,
            outcome_validation,
            sample_weights_validation
        )

        test_dataset = TensorDataset(
            X_test,
            treatment_offer_features_test,
            treatment_test,
            outcome_test,
            sample_weights_test
        )

    elif sample_weights is None:
        train_dataset = TensorDataset(
            X_train,
            treatment_train,
            outcome_train
        )

        validation_dataset = TensorDataset(
            X_validation,
            treatment_validation,
            outcome_validation
        )

        test_dataset = TensorDataset(
            X_test,
            treatment_test,
            outcome_test
        )

    else:
        train_dataset = TensorDataset(
            X_train,
            treatment_train,
            outcome_train,
            sample_weights_train
        )

        validation_dataset = TensorDataset(
            X_validation,
            treatment_validation,
            outcome_validation,
            sample_weights_validation
        )

        test_dataset = TensorDataset(
            X_test,
            treatment_test,
            outcome_test,
            sample_weights_test
        )

    train_generator = torch.Generator()
    train_generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=train_generator
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return {
        "features": features,
        "treatment": treatment,
        "outcome": outcome,
        "X_train": X_train,
        "X_validation": X_validation,
        "X_test": X_test,
        "treatment_train": treatment_train,
        "treatment_validation": treatment_validation,
        "treatment_test": treatment_test,
        "outcome_train": outcome_train,
        "outcome_validation": outcome_validation,
        "outcome_test": outcome_test,
        "train_loader": train_loader,
        "validation_loader": validation_loader,
        "test_loader": test_loader,
        "training_mean": training_mean,
        "training_std": training_std,
        "treatment_offer_features_train": (
            treatment_offer_features_train
            if treatment_offer_features is not None
            else None
        ),

        "treatment_offer_features_validation": (
            treatment_offer_features_validation
            if treatment_offer_features is not None
            else None
        ),

        "treatment_offer_features_test": (
            treatment_offer_features_test
            if treatment_offer_features is not None
            else None
        ),
    }