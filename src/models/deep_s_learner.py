import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def create_training_components():
    """Create the default S-learner and its training components."""

    model = DeepSLearner()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=0.0001,
    )
    loss_function = nn.BCEWithLogitsLoss()

    return model, optimizer, loss_function


def train(model, train_loader, optimizer, loss_function):
    """Train the S-learner for one epoch."""

    model.train()
    total_loss = 0.0
    total_rows = 0

    for batch_features, _, batch_labels in train_loader:
        optimizer.zero_grad()
        logits = model(batch_features)
        loss = loss_function(logits, batch_labels)
        loss.backward()
        optimizer.step()

        batch_rows = len(batch_features)
        total_loss += loss.item() * batch_rows
        total_rows += batch_rows

    return total_loss / total_rows


def validate(model, validation_loader, loss_function):
    """Measure loss without updating model weights."""

    model.eval()
    total_loss = 0.0
    total_rows = 0

    with torch.no_grad():
        for batch_features, _, batch_labels in validation_loader:
            logits = model(batch_features)
            loss = loss_function(logits, batch_labels)

            batch_rows = len(batch_features)
            total_loss += loss.item() * batch_rows
            total_rows += batch_rows

    return total_loss / total_rows


def evaluate_validation_fit(model, validation_loader):
    """Evaluate factual purchase predictions on validation data."""

    model.eval()
    probabilities = []
    labels = []

    with torch.no_grad():
        for batch_features, _, batch_labels in validation_loader:
            logits = model(batch_features)
            probabilities.append(torch.sigmoid(logits).cpu())
            labels.append(batch_labels.cpu())

    probabilities = torch.cat(probabilities).numpy().reshape(-1)
    labels = torch.cat(labels).numpy().reshape(-1)
    predictions = (probabilities >= 0.5).astype(int)

    accuracy = float(np.mean(predictions == labels))

    clipped_probabilities = np.clip(probabilities, 1e-7, 1 - 1e-7)
    validation_log_loss = float(
        -np.mean(
            labels * np.log(clipped_probabilities)
            + (1 - labels) * np.log(1 - clipped_probabilities)
        )
    )

    positive_count = labels.sum()
    negative_count = len(labels) - positive_count
    probability_ranks = pd.Series(probabilities).rank(method="average")
    positive_rank_sum = probability_ranks[labels == 1].sum()
    roc_auc = float(
        (
            positive_rank_sum
            - positive_count * (positive_count + 1) / 2
        )
        / (positive_count * negative_count)
    )

    return {
        "accuracy": accuracy,
        "roc_auc": roc_auc,
        "log_loss": validation_log_loss,
    }


def predict_potential_outcomes(model, test_features, row_ids):
    """Predict each test customer's purchase probability under every arm."""

    model.eval()
    customer_features = test_features[:, :28]
    treatment_probabilities = []

    with torch.no_grad():
        for treatment_id in range(4):
            treatment_columns = torch.zeros(
                (len(customer_features), 4),
                dtype=customer_features.dtype,
                device=customer_features.device,
            )
            treatment_columns[:, treatment_id] = 1
            counterfactual_features = torch.cat(
                [customer_features, treatment_columns],
                dim=1,
            )
            probabilities = torch.sigmoid(
                model(counterfactual_features)
            )
            treatment_probabilities.append(
                probabilities.cpu().numpy().reshape(-1)
            )

    return pd.DataFrame(
        {
            "row_id": np.asarray(row_ids),
            "probability_treatment_0": treatment_probabilities[0],
            "probability_treatment_1": treatment_probabilities[1],
            "probability_treatment_2": treatment_probabilities[2],
            "probability_treatment_3": treatment_probabilities[3],
        }
    )


def run_training(
    model,
    train_loader,
    validation_loader,
    optimizer,
    loss_function,
    max_epochs=40,
    early_stopping_patience=5,
    checkpoint_path="results/models/deep_s_learner_best.pt",
):
    """Train with scheduling, early stopping, and best-model restoration."""

    max_epochs = min(max_epochs, 40)
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
        min_lr=0.00001,
    )

    history = {
        "training_loss": [],
        "validation_loss": [],
    }
    best_validation_loss = float("inf")
    epochs_without_improvement = 0

    for epoch in range(max_epochs):
        training_loss = train(
            model,
            train_loader,
            optimizer,
            loss_function,
        )
        validation_loss = validate(
            model,
            validation_loader,
            loss_function,
        )

        history["training_loss"].append(training_loss)
        history["validation_loss"].append(validation_loss)
        scheduler.step(validation_loss)

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, checkpoint_path)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        print(
            f"Epoch {epoch + 1}/{max_epochs} | "
            f"Training loss: {training_loss:.4f} | "
            f"Validation loss: {validation_loss:.4f}"
        )

        if epochs_without_improvement >= early_stopping_patience:
            break

    saved_state = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(saved_state)

    return model, history


def prepare_s_learner_data(
    features,
    treatment,
    purchased,
    split,
    batch_size=256,
    seed=42,
):
    """Create standardized 32-column inputs for each data split."""

    train_mask = split.eq("train")
    validation_mask = split.eq("validation")
    test_mask = split.eq("test")

    # Fit normalization statistics on customer training features only.
    training_mean = features.loc[train_mask].mean()
    training_std = features.loc[train_mask].std(ddof=0).replace(0, 1)
    standardized_features = (features - training_mean) / training_std

    treatment_columns = [
        "treatment_0",
        "treatment_1",
        "treatment_2",
        "treatment_3",
    ]
    treatment_one_hot = pd.get_dummies(
        treatment,
        prefix="treatment",
        dtype="float32",
    ).reindex(columns=treatment_columns, fill_value=0)

    model_inputs = pd.concat(
        [standardized_features, treatment_one_hot],
        axis=1,
    )

    feature_tensor = torch.tensor(
        model_inputs.to_numpy(),
        dtype=torch.float32,
    )
    treatment_tensor = torch.tensor(
        treatment.to_numpy(),
        dtype=torch.long,
    )
    label_tensor = torch.tensor(
        purchased.to_numpy(),
        dtype=torch.float32,
    ).reshape(-1, 1)

    train_mask = torch.tensor(train_mask.to_numpy())
    validation_mask = torch.tensor(validation_mask.to_numpy())
    test_mask = torch.tensor(test_mask.to_numpy())

    X_train = feature_tensor[train_mask]
    X_validation = feature_tensor[validation_mask]
    X_test = feature_tensor[test_mask]

    treatment_train = treatment_tensor[train_mask]
    treatment_validation = treatment_tensor[validation_mask]
    treatment_test = treatment_tensor[test_mask]

    label_train = label_tensor[train_mask]
    label_validation = label_tensor[validation_mask]
    label_test = label_tensor[test_mask]

    train_dataset = TensorDataset(X_train, treatment_train, label_train)
    validation_dataset = TensorDataset(
        X_validation,
        treatment_validation,
        label_validation,
    )
    test_dataset = TensorDataset(X_test, treatment_test, label_test)

    generator = torch.Generator()
    generator.manual_seed(seed)

    return {
        "X_train": X_train,
        "X_validation": X_validation,
        "X_test": X_test,
        "treatment_train": treatment_train,
        "treatment_validation": treatment_validation,
        "treatment_test": treatment_test,
        "label_train": label_train,
        "label_validation": label_validation,
        "label_test": label_test,
        "train_dataset": train_dataset,
        "validation_dataset": validation_dataset,
        "test_dataset": test_dataset,
        "train_loader": DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=generator,
        ),
        "validation_loader": DataLoader(
            validation_dataset,
            batch_size=batch_size,
            shuffle=False,
        ),
        "test_loader": DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
        ),
        "training_mean": training_mean,
        "training_std": training_std,
    }


class DeepSLearner(nn.Module):
    """Feedforward S-learner for treatment-aware purchase prediction."""

    def __init__(
        self,
        hidden_size_1=128,
        hidden_size_2=64,
        hidden_size_3=32,
        dropout_rate=0.1,
    ):
        super().__init__()

        # Store the architecture settings for later layer construction.
        self.hidden_size_1 = hidden_size_1
        self.hidden_size_2 = hidden_size_2
        self.hidden_size_3 = hidden_size_3
        self.dropout_rate = dropout_rate

        # Output remains a raw logit for BCEWithLogitsLoss.
        self.network = nn.Sequential(
            nn.Linear(32, hidden_size_1),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size_1, hidden_size_2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size_2, hidden_size_3),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size_3, 1),
        )

    def forward(self, features):
        return self.network(features)
