from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from sklearn.metrics import confusion_matrix

from src.models import ResNetGabor18


def plot_curves(
    summaries: dict[str, dict],
    save_path: str | Path,
) -> None:
    """Plot validation accuracy and training loss."""

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for model_name, info in summaries.items():
        test_acc = info["test_acc"] * 100.0

        axes[0].plot(
            info["history"]["val_acc"],
            label=f"{model_name} (test {test_acc:.1f}%)",
        )

        axes[1].plot(
            info["history"]["train_loss"],
            label=model_name,
        )

    axes[0].set_title("Validation Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Training Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def plot_conv1_filters(
    model: nn.Module,
    title: str,
    save_path: str | Path,
    num_filters: int = 16,
) -> None:
    """Visualize the first convolutional layer filters."""

    if isinstance(model, ResNetGabor18):
        layer = model.net.conv1 if model.net is not None else model.stem_ref
    else:
        layer = model.conv1

    if hasattr(layer, "get_kernels"):
        weights = layer.get_kernels().detach().cpu().mean(dim=1)
    else:
        weights = layer.weight.detach().cpu().mean(dim=1)

    n_filters = min(num_filters, weights.size(0))
    cols = 4
    rows = int(np.ceil(n_filters / cols))

    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(10, 2.5 * rows),
        squeeze=False,
    )

    fig.suptitle(title)

    for i, ax in enumerate(axes.flat):
        if i < n_filters:
            ax.imshow(weights[i], cmap="gray")
            ax.set_title(f"Filter {i + 1}", fontsize=9)

        ax.axis("off")

    fig.tight_layout()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_test_accuracy(
    summaries: dict[str, dict],
    save_path: str | Path,
) -> None:
    """Compare test accuracy across model variants."""

    names = list(summaries.keys())

    values = [
        summaries[name]["test_acc"] * 100
        for name in names
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(names, values)

    ax.set_title("Test Accuracy Comparison")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_ylim(0, 100)

    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.3)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{value:.2f}%",
            ha="center",
            fontsize=9,
        )

    fig.tight_layout()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(
    summaries: dict[str, dict],
    class_names: list[str],
    output_dir: str | Path,
) -> None:
    """Generate one confusion matrix for each model."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    num_classes = len(class_names)

    for model_name, info in summaries.items():

        targets = np.array(info["test_targets"])
        predictions = np.array(info["test_predictions"])

        cm = confusion_matrix(
            targets,
            predictions,
            labels=np.arange(num_classes),
        )

        fig, ax = plt.subplots(figsize=(14, 12))

        im = ax.imshow(cm, cmap="Blues")
        fig.colorbar(im, ax=ax, label="Number of samples")

        ax.set_title(f"Confusion Matrix: {model_name}")
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("True Class")

        ax.set_xticks(np.arange(num_classes))
        ax.set_yticks(np.arange(num_classes))

        ax.set_xticklabels(
            class_names,
            rotation=90,
            fontsize=7,
        )

        ax.set_yticklabels(
            class_names,
            fontsize=7,
        )

        fig.tight_layout()

        fig.savefig(
            output_dir / f"confusion_matrix_{model_name}.png",
            dpi=200,
            bbox_inches="tight",
        )

        plt.close(fig)


def plot_per_class_accuracy(
    summaries: dict[str, dict],
    class_names: list[str],
    save_path: str | Path,
) -> None:
    """Compare per-class test accuracy across models."""

    model_names = list(summaries.keys())
    accuracy_matrix = []

    for model_name in model_names:

        targets = np.array(summaries[model_name]["test_targets"])
        predictions = np.array(summaries[model_name]["test_predictions"])

        class_accuracies = []

        for class_id in range(len(class_names)):

            mask = targets == class_id

            if mask.sum() == 0:
                class_accuracies.append(np.nan)
            else:
                accuracy = (
                    (predictions[mask] == targets[mask]).mean() * 100
                )

                class_accuracies.append(accuracy)

        accuracy_matrix.append(class_accuracies)

    accuracy_matrix = np.array(accuracy_matrix)

    fig, ax = plt.subplots(
        figsize=(17, max(3.5, 1.5 * len(model_names))),
    )

    im = ax.imshow(
        accuracy_matrix,
        aspect="auto",
        cmap="RdYlGn",
        vmin=0,
        vmax=100,
    )

    fig.colorbar(im, ax=ax, label="Accuracy (%)")

    ax.set_yticks(np.arange(len(model_names)))
    ax.set_yticklabels(model_names)

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_xticklabels(
        class_names,
        rotation=90,
        fontsize=7,
    )

    ax.set_title("Per-Class Test Accuracy")
    ax.set_xlabel("Texture Class")
    ax.set_ylabel("Model")

    fig.tight_layout()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def plot_gabor_parameters(
    model: nn.Module,
    title: str,
    save_path: str | Path,
) -> None:
    """Visualize the distributions of Gabor parameters."""

    if isinstance(model, ResNetGabor18):
        layer = model.gabor if model.net is None else None
    else:
        layer = model.conv1

    if layer is None or not hasattr(layer, "theta"):
        return

    parameters = {
        "Orientation (theta)": layer.theta,
        "Wavelength (lambda)": layer.lambd,
        "Sigma": layer.sigma,
        "Gamma": layer.gamma,
    }

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))

    for ax, (name, values) in zip(axes.flat, parameters.items()):

        values = values.detach().cpu().numpy()

        ax.hist(
            values,
            bins=12,
            edgecolor="black",
        )

        ax.set_title(name)
        ax.set_xlabel("Parameter value")
        ax.set_ylabel("Number of filters")
        ax.grid(alpha=0.2)

    fig.suptitle(title)
    fig.tight_layout()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_parameter_comparison(
    summaries: dict[str, dict],
    save_path: str | Path,
) -> None:
    """Compare total and trainable parameter counts."""

    names = list(summaries.keys())

    total = [
        summaries[name]["params"]["total"] / 1e6
        for name in names
    ]

    trainable = [
        summaries[name]["params"]["trainable"] / 1e6
        for name in names
    ]

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        x - width / 2,
        total,
        width,
        label="Total parameters",
    )

    ax.bar(
        x + width / 2,
        trainable,
        width,
        label="Trainable parameters",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15)

    ax.set_ylabel("Parameters (millions)")
    ax.set_title("Model Complexity Comparison")

    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)