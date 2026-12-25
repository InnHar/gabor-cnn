import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.models import ResNetGabor18, TextureCNN, build_optimizer, count_params
from src.seed import set_seed


@torch.no_grad()
def evaluate_accuracy(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()

    correct = 0
    total = 0

    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        preds = model(imgs).argmax(dim=1)

        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return correct / max(1, total)


@torch.no_grad()
def collect_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[list[int], list[int]]:
    """
    Collect true labels and predicted labels for the entire dataset.

    Returns:
        targets: True class indices.
        predictions: Predicted class indices.
    """
    model.eval()

    all_targets = []
    all_predictions = []

    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)

        logits = model(imgs)
        predictions = logits.argmax(dim=1)

        all_targets.extend(labels.cpu().tolist())
        all_predictions.extend(predictions.cpu().tolist())

    return all_targets, all_predictions


def train_model(
    model_type: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    backbone: str = "resnet18",
    pretrained: bool = False,
    gabor_channels: int = 32,
    epochs: int = 25,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    out_channels: int = 32,
    kernel_size: int = 11,
    seed: int = 42,
) -> tuple[nn.Module, dict]:

    set_seed(seed)

    if backbone == "resnet18":
        model: nn.Module = ResNetGabor18(
            variant=model_type,
            num_classes=47,
            pretrained=pretrained,
            gabor_channels=gabor_channels,
            kernel_size=kernel_size,
            gabor_learnable=True,
        ).to(device)

    elif backbone == "texture_cnn":
        model = TextureCNN(
            first_layer_type=model_type,
            num_classes=47,
            out_channels=out_channels,
            kernel_size=kernel_size,
        ).to(device)

    else:
        raise ValueError(f"Unsupported backbone: {backbone!r}")

    param_stats = count_params(model)

    print(
        f"\n[{backbone}/{model_type}] "
        f"conv1 trainable: {param_stats['conv1_trainable']} | "
        f"total trainable: {param_stats['trainable']}"
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = build_optimizer(
        model,
        lr=lr,
        weight_decay=weight_decay,
        pretrained=pretrained,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
    )

    history = {
        "train_loss": [],
        "val_acc": [],
    }

    best_val_acc = -1.0
    best_state = None

    # Training loop
    for epoch in range(1, epochs + 1):

        model.train()
        running_loss = 0.0

        for imgs, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()

            logits = model(imgs)
            loss = criterion(logits, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)

        scheduler.step()

        train_loss = running_loss / len(train_loader.dataset)
        val_acc = evaluate_accuracy(model, val_loader, device)

        history["train_loss"].append(train_loss)
        history["val_acc"].append(val_acc)

        # Keep the model with the best validation accuracy
        if val_acc > best_val_acc:
            best_val_acc = val_acc

            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:02d}/{epochs} | "
                f"train_loss={train_loss:.4f} | "
                f"val_acc={val_acc * 100:.2f}%"
            )

    # Restore the best model
    if best_state is not None:
        model.load_state_dict({
            k: v.to(device)
            for k, v in best_state.items()
        })

    # Collect test predictions using the best model
    test_targets, test_predictions = collect_predictions(
        model,
        test_loader,
        device,
    )

    test_acc = sum(
        p == t
        for p, t in zip(test_predictions, test_targets)
    ) / max(1, len(test_targets))

    print(
        f"--> [{model_type}] "
        f"best_val_acc={best_val_acc * 100:.2f}% | "
        f"test_acc={test_acc * 100:.2f}%"
    )

    summary = {
        "backbone": backbone,
        "pretrained": pretrained,
        "model_type": model_type,
        "params": param_stats,
        "best_val_acc": best_val_acc,
        "test_acc": test_acc,
        "history": history,
        "test_targets": test_targets,
        "test_predictions": test_predictions,
    }

    return model, summary