import copy
import torch
import torch.nn.functional as F

def _get_device(model, device=None):
    """Use the provided device or the device where the model already exists."""
    if device is not None:
        return torch.device(device)

    return next(model.parameters()).device

def _calculate_batch_loss(
    loss_function,
    observed_logits,
    batch_outcome,
    batch_weight=None
):
    loss_values = loss_function(
        observed_logits,
        batch_outcome,
        batch_weight
    ).reshape(-1)

    if batch_weight is not None:
        loss_values = (
            loss_values
            * batch_weight
        )

    return loss_values.mean()

def _prepare_batch(batch, device):
    """Unpack old, weighted, and offer-feature batches."""

    batch_treatment_offer_features = None
    batch_weight = None

    if len(batch) == 3:
        # Old batch:
        # features, treatment, outcome
        (
            batch_features,
            batch_treatment,
            batch_outcome
        ) = batch

    elif len(batch) == 4:
        if batch[1].ndim == 3:
            # New offer-feature batch:
            # features, treatment_offer_features,
            # treatment, outcome
            (
                batch_features,
                batch_treatment_offer_features,
                batch_treatment,
                batch_outcome
            ) = batch
        else:
            # Old weighted batch:
            # features, treatment, outcome, weight
            (
                batch_features,
                batch_treatment,
                batch_outcome,
                batch_weight
            ) = batch

    elif len(batch) == 5:
        # New weighted offer-feature batch:
        # features, treatment_offer_features,
        # treatment, outcome, weight
        (
            batch_features,
            batch_treatment_offer_features,
            batch_treatment,
            batch_outcome,
            batch_weight
        ) = batch

    else:
        raise ValueError(
            f"Unexpected batch length: {len(batch)}"
        )

    batch_features = batch_features.to(device)
    batch_treatment = batch_treatment.to(device)
    batch_outcome = batch_outcome.to(device)

    if batch_treatment_offer_features is not None:
        batch_treatment_offer_features = (
            batch_treatment_offer_features.to(device)
        )

    if batch_weight is not None:
        batch_weight = batch_weight.to(device)

    return (
        batch_features,
        batch_treatment_offer_features,
        batch_treatment,
        batch_outcome,
        batch_weight
    )

def train(
    model,
    data_loader,
    optimizer,
    loss_function,
    device=None
):
    """Train the model for one complete epoch."""

    device = _get_device(model, device)
    model.train()

    total_loss = 0.0
    total_rows = 0

    for batch in data_loader:
        (
            batch_features,
            batch_treatment_offer_features,
            batch_treatment,
            batch_outcome,
            batch_weight
        ) = _prepare_batch(
            batch,
            device
        )

        batch_weight = None

        if len(batch) == 4:
            batch_weight = batch[3].to(device)
        # Moving the batch input to device
        batch_features = batch_features.to(device)
        batch_treatment = batch_treatment.to(device)
        batch_outcome = batch_outcome.to(device)

        # Setting the optimizer gradient to zer
        optimizer.zero_grad()

        # Executing the model to return the logits for each treatment
        all_logits = model(batch_features)

        # Logits matching the actual outcome
        observed_logits = all_logits.gather(
            1,
            batch_treatment.unsqueeze(1)
        )

        # Loss measurement
        loss = _calculate_batch_loss(
            loss_function=loss_function,
            observed_logits=observed_logits,
            batch_outcome=batch_outcome,
            batch_weight=batch_weight
        )

        # Back propagation to understand the weights to be updated
        loss.backward()

        # Updateing the model with the new weights
        optimizer.step()

        batch_size = len(batch_features)

        total_loss += loss.item() * batch_size
        total_rows += batch_size

    return total_loss / total_rows


def validate(
    model,
    data_loader,
    loss_function,
    device=None
):
    """Calculate validation loss without updating model weights."""

    device = _get_device(model, device)
    model.eval()

    total_loss = 0.0
    total_rows = 0

    with torch.no_grad():
        for batch in data_loader:
            (
                batch_features,
                batch_treatment_offer_features,
                batch_treatment,
                batch_outcome,
                batch_weight
            ) = _prepare_batch(
                batch,
                device
            )

            batch_features = batch_features.to(device)
            batch_treatment = batch_treatment.to(device)
            batch_outcome = batch_outcome.to(device)

            batch_weight = None

            if len(batch) == 4:
                batch_weight = batch[3].to(device)

            # Moving the batch input to device
            batch_features = batch_features.to(device)
            batch_treatment = batch_treatment.to(device)
            batch_outcome = batch_outcome.to(device)

            # Executing the model to return the logits for each treatment
            if batch_treatment_offer_features is None:
                all_logits = model(
                    batch_features
                )
            else:
                all_logits = model(
                    batch_features,
                    batch_treatment_offer_features
                )

            # Logits matching the actual outcome
            observed_logits = all_logits.gather(
                1,
                batch_treatment.unsqueeze(1)
            )

            # Loss measurement
            loss = _calculate_batch_loss(
                loss_function=loss_function,
                observed_logits=observed_logits,
                batch_outcome=batch_outcome,
                batch_weight=batch_weight
            )

            batch_size = len(batch_features)

            total_loss += loss.item() * batch_size
            total_rows += batch_size

    return total_loss / total_rows


def run(
    model,
    train_loader,
    validation_loader,
    optimizer,
    loss_function,
    epochs,
    device=None,
    checkpoint_path=None,
    scheduler=None
):
    """Train the model and retain the version with the best validation loss."""

    device = _get_device(model, device)
    model.to(device)

    history = {
        "training_loss": [],
        "validation_loss": []
    }

    best_validation_loss = float("inf")
    best_state_dict = None

    for epoch in range(epochs):
        training_loss = train(
            model=model,
            data_loader=train_loader,
            optimizer=optimizer,
            loss_function=loss_function,
            device=device
        )

        validation_loss = validate(
            model=model,
            data_loader=validation_loader,
            loss_function=loss_function,
            device=device
        )

        if scheduler is not None:
            scheduler.step(validation_loss)

        history["training_loss"].append(training_loss)
        history["validation_loss"].append(validation_loss)

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_state_dict = copy.deepcopy(model.state_dict())

            if checkpoint_path is not None:
                torch.save(
                    best_state_dict,
                    checkpoint_path
                )

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Training loss: {training_loss:.4f} | "
            f"Validation loss: {validation_loss:.4f}"
        )

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    return model, history

def weighted_factual_loss(
    observed_logits,
    batch_outcome,
    batch_weight=None
):
    row_losses = F.binary_cross_entropy_with_logits(
        observed_logits,
        batch_outcome,
        reduction="none"
    ).reshape(-1)

    if batch_weight is not None:
        row_losses = (
            row_losses
            * batch_weight
        )

    return row_losses.mean()