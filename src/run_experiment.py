import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.dataset import get_dataloaders
from src.models import VALID_MODEL_TYPES, VALID_RESNET_VARIANTS
from src.train import train_model
from src.visualize import (
    plot_conv1_filters,
    plot_curves,
    plot_test_accuracy,
    plot_confusion_matrices,
    plot_per_class_accuracy,
    plot_gabor_parameters,
    plot_parameter_comparison,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare CNN and ResNet-18 + Gabor models on DTD."
    )

    parser.add_argument(
        "--backbone",
        type=str,
        default="resnet18",
        choices=["resnet18", "texture_cnn"],
    )

    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--gabor-channels", type=int, default=32)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--output-dir", type=str, default="outputs")

    parser.add_argument(
        "--no-auto-suffix",
        action="store_true",
        help="Keep --output-dir verbatim.",
    )

    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out-channels", type=int, default=32)
    parser.add_argument("--kernel-size", type=int, default=11)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


def resolve_output_dir(args: argparse.Namespace) -> Path:
    base = Path(args.output_dir)

    if args.no_auto_suffix or base.name in {
        "resnet_pretrained",
        "resnet_scratch",
        "resnet_pretrained_resfusion",
    }:
        return base

    regime = (
        "pretrained"
        if args.backbone == "resnet18" and args.pretrained
        else "scratch"
    )

    return base / f"{args.backbone}_{regime}"


def get_class_names(dataset) -> list[str]:
    """
    Retrieve class names from an ImageFolder dataset.
    Also supports datasets wrapped in torch.utils.data.Subset.
    """

    while hasattr(dataset, "dataset"):
        dataset = dataset.dataset

    if not hasattr(dataset, "classes"):
        raise AttributeError(
            "Could not find class names. "
            "Expected an ImageFolder dataset with a 'classes' attribute."
        )

    return dataset.classes


def main() -> None:
    args = parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    pin_memory = device.type == "cuda"

    train_loader, val_loader, test_loader = get_dataloaders(
        data_dir=args.data_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    class_names = get_class_names(test_loader.dataset)

    print(f"Number of classes: {len(class_names)}")

    out_dir = resolve_output_dir(args)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Saving artifacts to: {out_dir}")

    if args.backbone == "resnet18":
        model_types = VALID_RESNET_VARIANTS
    else:
        model_types = VALID_MODEL_TYPES

    summaries = {}

    # Train and evaluate each model
    for model_type in model_types:

        model, summary = train_model(
            model_type=model_type,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            device=device,
            backbone=args.backbone,
            pretrained=args.pretrained,
            gabor_channels=args.gabor_channels,
            epochs=args.epochs,
            lr=args.lr,
            out_channels=args.out_channels,
            kernel_size=args.kernel_size,
            seed=args.seed,
        )

        summaries[model_type] = summary

        # Save best model checkpoint
        torch.save(
            model.state_dict(),
            out_dir / f"{model_type}_best.pt",
        )

        # First-layer filters
        plot_conv1_filters(
            model,
            title=f"{args.backbone}/{model_type} - Stem Filters",
            save_path=out_dir / f"filters_{model_type}.png",
        )

        # Gabor parameter distributions
        plot_gabor_parameters(
            model,
            title=f"{model_type} - Gabor Parameters",
            save_path=out_dir / f"gabor_parameters_{model_type}.png",
        )

    # Training curves
    plot_curves(
        summaries,
        save_path=out_dir / "training_curves.png",
    )

    # Test accuracy comparison
    plot_test_accuracy(
        summaries,
        save_path=out_dir / "test_accuracy_comparison.png",
    )

    # Model complexity
    plot_parameter_comparison(
        summaries,
        save_path=out_dir / "parameter_comparison.png",
    )

    # Confusion matrices
    plot_confusion_matrices(
        summaries,
        class_names,
        output_dir=out_dir / "confusion_matrices",
    )

    # Per-class accuracy
    plot_per_class_accuracy(
        summaries,
        class_names,
        save_path=out_dir / "per_class_accuracy.png",
    )

    # Save predictions separately
    for model_type, info in summaries.items():

        np.savez(
            out_dir / f"predictions_{model_type}.npz",
            targets=info["test_targets"],
            predictions=info["test_predictions"],
        )

    # Exclude prediction arrays from JSON
    json_summaries = {
        model_type: {
            key: value
            for key, value in info.items()
            if key not in ("test_targets", "test_predictions")
        }
        for model_type, info in summaries.items()
    }

    with (out_dir / "results.json").open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(json_summaries, f, indent=2)

    # Print final summary
    print("\n=== Summary ===")

    for model_type, info in summaries.items():

        print(
            f"{model_type:25s} | "
            f"test_acc={info['test_acc'] * 100:6.2f}% | "
            f"conv1_params={info['params']['conv1_trainable']:6d} | "
            f"total_params={info['params']['total']:10d}"
        )

    print(f"\nAll results saved to: {out_dir}")


if __name__ == "__main__":
    main()