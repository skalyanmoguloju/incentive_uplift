from IPython import terminal
import copy
import torch


def _get_device(model, device=None):
    """Use the provided device or the device where the model already exists."""
    if device is not None:
        return torch.device(device)

    return next(model.parameters()).device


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

    for batch_features, batch_treatment, batch_outcome in data_loader:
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
        loss = loss_function(
            observed_logits,
            batch_outcome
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
        for batch_features, batch_treatment, batch_outcome in data_loader:
            # Moving the batch input to device
            batch_features = batch_features.to(device)
            batch_treatment = batch_treatment.to(device)
            batch_outcome = batch_outcome.to(device)

            # Executing the model to return the logits for each treatment
            all_logits = model(batch_features)

            # Logits matching the actual outcome
            observed_logits = all_logits.gather(
                1,
                batch_treatment.unsqueeze(1)
            )

            # Loss measurement
            loss = loss_function(
                observed_logits,
                batch_outcome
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
    checkpoint_path=None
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