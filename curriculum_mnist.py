#!/usr/bin/env python3
"""Train baseline and curriculum MNIST CNN models with entropy-based difficulty ordering.

This script performs the following steps:

1. Downloads MNIST if needed and prepares train/test dataloaders.
2. Trains a reference model (CNN or MLP) on the standard shuffled training set.
3. Uses the trained model to produce logits on the entire training set, then
   computes the entropy of the predicted class probabilities for each sample.
4. Sorts the dataset from lowest (easiest/confident) to highest (hardest/uncertain)
   entropy and partitions it into curriculum stages.
5. Optionally exports exemplar images from each curriculum bucket for visual
   inspection.
6. Trains a second model with curriculum learning: the easiest stage is used
   first, progressively moving towards the hardest stage.
7. Generates comparison plots and exports metrics for downstream analysis.

The resulting artefacts are stored under ``results_dir`` (defaults to ``./results``):

- ``entropy_distribution.png``: Histogram of sample entropies with curriculum stage
  boundaries overlayed.
- ``accuracy_comparison.png``: Training and evaluation accuracy curves comparing the
  baseline and curriculum models.
- ``loss_comparison.png``: Training and evaluation loss curves for both models.
- ``curriculum_entropy_schedule.png``: Average entropy per curriculum stage.
- ``bucket_samples`` directory (optional): example images per curriculum bucket.
- ``metrics.json``: Serialized training/evaluation summaries for both runs.

Example usage:

```bash
python curriculum_mnist.py --baseline-epochs 5 --curriculum-stages 100 --epochs-per-stage 1
```
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from torchvision.utils import save_image


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class SimpleMNISTCNN(nn.Module):
    """A deliberately compact CNN architecture suitable for MNIST."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 14x14
            nn.Dropout(0.25),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 7x7
            nn.Dropout(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


class SimpleMNISTMLP(nn.Module):
    """Compact single-hidden-layer MLP for MNIST."""

    def __init__(self, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class TrainingMetrics:
    train_loss: List[float]
    train_acc: List[float]
    eval_loss: List[float]
    eval_acc: List[float]

    def to_dict(self) -> Dict[str, List[float]]:
        return {
            "train_loss": self.train_loss,
            "train_acc": self.train_acc,
            "eval_loss": self.eval_loss,
            "eval_acc": self.eval_acc,
        }


def get_device(device_arg: str) -> torch.device:
    if device_arg:
        device = torch.device(device_arg)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return device


def prepare_dataloaders(
    data_dir: Path,
    batch_size: int,
    num_workers: int,
) -> Tuple[Dataset, Dataset, DataLoader, DataLoader]:
    """Download MNIST and return train/test datasets and dataloaders."""

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )

    train_dataset = datasets.MNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transform,
    )

    test_dataset = datasets.MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_dataset, test_dataset, train_loader, test_loader


def accuracy_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> float:
    predictions = logits.argmax(dim=1)
    correct = (predictions == labels).sum().item()
    return correct / labels.size(0)


def run_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    running_correct = 0
    running_samples = 0

    for inputs, targets in data_loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        logits = model(inputs)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        running_correct += (logits.argmax(dim=1) == targets).sum().item()
        running_samples += batch_size

    epoch_loss = running_loss / running_samples
    epoch_acc = running_correct / running_samples
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    running_loss = 0.0
    running_correct = 0
    running_samples = 0

    for inputs, targets in data_loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        logits = model(inputs)
        loss = criterion(logits, targets)

        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        running_correct += (logits.argmax(dim=1) == targets).sum().item()
        running_samples += batch_size

    epoch_loss = running_loss / running_samples
    epoch_acc = running_correct / running_samples
    return epoch_loss, epoch_acc


def train_baseline(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    num_epochs: int,
    learning_rate: float,
) -> TrainingMetrics:
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    train_losses: List[float] = []
    train_accs: List[float] = []
    test_losses: List[float] = []
    test_accs: List[float] = []

    for epoch in range(1, num_epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)

        train_losses.append(train_loss)
        train_accs.append(train_acc)
        test_losses.append(test_loss)
        test_accs.append(test_acc)

        print(
            f"[Baseline] Epoch {epoch:>2}/{num_epochs} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
            f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}"
        )

    return TrainingMetrics(train_losses, train_accs, test_losses, test_accs)


@torch.no_grad()
def compute_entropies(
    model: nn.Module,
    dataset: Dataset,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute logits and entropies for every sample in the dataset."""

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    model.eval()
    logits_list: List[torch.Tensor] = []

    for inputs, _ in loader:
        inputs = inputs.to(device)
        logits = model(inputs)
        logits_list.append(logits.cpu())

    logits_all = torch.cat(logits_list, dim=0)
    probabilities = F.softmax(logits_all, dim=1)
    log_probabilities = F.log_softmax(logits_all, dim=1)
    entropies = -(probabilities * log_probabilities).sum(dim=1)

    return logits_all, entropies


def build_curriculum_loaders_with_entropies(
    dataset: Dataset,
    sorted_indices: Sequence[int],
    entropies: torch.Tensor,
    batch_size: int,
    num_workers: int,
    stages: int,
) -> Tuple[List[DataLoader], List[float]]:
    """Create curriculum dataloaders and entropy stats per stage."""

    total_samples = len(sorted_indices)
    stage_size = math.ceil(total_samples / stages)
    loaders: List[DataLoader] = []
    stage_means: List[float] = []

    for stage in range(stages):
        start = stage * stage_size
        end = min(start + stage_size, total_samples)
        if start >= end:
            break

        stage_indices = list(sorted_indices[start:end])
        subset = Subset(dataset, stage_indices)
        loaders.append(
            DataLoader(
                subset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers,
                pin_memory=True,
            )
        )

        stage_entropy_values = entropies[list(stage_indices)]
        stage_means.append(stage_entropy_values.mean().item())

    return loaders, stage_means


def train_curriculum(
    model: nn.Module,
    stage_loaders: Sequence[DataLoader],
    test_loader: DataLoader,
    device: torch.device,
    learning_rate: float,
    epochs_per_stage: int,
) -> TrainingMetrics:
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    train_losses: List[float] = []
    train_accs: List[float] = []
    test_losses: List[float] = []
    test_accs: List[float] = []

    total_stages = len(stage_loaders)
    step = 0

    for stage_idx, loader in enumerate(stage_loaders, start=1):
        for epoch_idx in range(epochs_per_stage):
            step += 1
            train_loss, train_acc = run_epoch(model, loader, criterion, optimizer, device)
            test_loss, test_acc = evaluate(model, test_loader, criterion, device)

            train_losses.append(train_loss)
            train_accs.append(train_acc)
            test_losses.append(test_loss)
            test_accs.append(test_acc)

            print(
                f"[Curriculum] Stage {stage_idx:>3}/{total_stages} | Epoch {epoch_idx + 1}/{epochs_per_stage} | "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}"
            )

    return TrainingMetrics(train_losses, train_accs, test_losses, test_accs)


def plot_entropy_distribution(
    entropies: torch.Tensor,
    stage_means: Sequence[float],
    results_dir: Path,
) -> None:
    plt.style.use("seaborn-v0_8-darkgrid")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(entropies.numpy(), bins=80, color="#4C72B0", alpha=0.85, edgecolor="white")
    ax.set_title("MNIST Training Sample Entropy Distribution", fontsize=14)
    ax.set_xlabel("Entropy (nats)")
    ax.set_ylabel("Count")

    # Overlay running mean entropy per stage
    if stage_means:
        ax2 = ax.twinx()
        ax2.plot(
            np.linspace(entropies.min().item(), entropies.max().item(), len(stage_means)),
            stage_means,
            color="#DD8452",
            linewidth=2.0,
            label="Curriculum Stage Mean Entropy",
        )
        ax2.set_ylabel("Stage Mean Entropy")
        ax2.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(results_dir / "entropy_distribution.png", dpi=300)
    plt.close(fig)


def plot_metric_comparison(
    baseline: TrainingMetrics,
    curriculum: TrainingMetrics,
    results_dir: Path,
) -> None:
    plt.style.use("seaborn-v0_8-darkgrid")
    epochs = np.arange(1, len(baseline.train_acc) + 1)
    stages = np.arange(1, len(curriculum.train_acc) + 1)

    # Accuracy comparison
    fig_acc, ax_acc = plt.subplots(figsize=(10, 6))
    ax_acc.plot(epochs, baseline.train_acc, label="Baseline Train", color="#4C72B0", linewidth=2)
    ax_acc.plot(epochs, baseline.eval_acc, label="Baseline Test", color="#55A868", linewidth=2)
    ax_acc.plot(stages, curriculum.train_acc, label="Curriculum Train", color="#C44E52", linewidth=2, linestyle="--")
    ax_acc.plot(stages, curriculum.eval_acc, label="Curriculum Test", color="#8172B3", linewidth=2, linestyle="--")
    ax_acc.set_title("Training vs Curriculum Accuracy")
    ax_acc.set_xlabel("Epoch / Curriculum Step")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_ylim(0.8, 1.01)
    ax_acc.legend()
    fig_acc.tight_layout()
    fig_acc.savefig(results_dir / "accuracy_comparison.png", dpi=300)
    plt.close(fig_acc)

    # Loss comparison
    fig_loss, ax_loss = plt.subplots(figsize=(10, 6))
    ax_loss.plot(epochs, baseline.train_loss, label="Baseline Train", color="#4C72B0", linewidth=2)
    ax_loss.plot(epochs, baseline.eval_loss, label="Baseline Test", color="#55A868", linewidth=2)
    ax_loss.plot(stages, curriculum.train_loss, label="Curriculum Train", color="#C44E52", linewidth=2, linestyle="--")
    ax_loss.plot(stages, curriculum.eval_loss, label="Curriculum Test", color="#8172B3", linewidth=2, linestyle="--")
    ax_loss.set_title("Training vs Curriculum Loss")
    ax_loss.set_xlabel("Epoch / Curriculum Step")
    ax_loss.set_ylabel("Cross-Entropy Loss")
    ax_loss.legend()
    fig_loss.tight_layout()
    fig_loss.savefig(results_dir / "loss_comparison.png", dpi=300)
    plt.close(fig_loss)


def plot_curriculum_schedule(
    stage_means: Sequence[float],
    results_dir: Path,
) -> None:
    if not stage_means:
        return

    plt.style.use("seaborn-v0_8-darkgrid")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(np.arange(1, len(stage_means) + 1), stage_means, marker="o", color="#DD8452")
    ax.set_title("Average Entropy per Curriculum Stage")
    ax.set_xlabel("Curriculum Stage")
    ax.set_ylabel("Mean Entropy (nats)")
    fig.tight_layout()
    fig.savefig(results_dir / "curriculum_entropy_schedule.png", dpi=300)
    plt.close(fig)


def export_bucket_samples(
    dataset: Dataset,
    sorted_indices: Sequence[int],
    entropies: torch.Tensor,
    stages: int,
    samples_per_bucket: int,
    output_dir: Path,
) -> None:
    """Save exemplar images from each curriculum bucket for visual inspection."""

    ensure_directory(output_dir)
    total_samples = len(sorted_indices)
    stage_size = math.ceil(total_samples / stages)
    mean = 0.1307
    std = 0.3081

    for stage in range(stages):
        start = stage * stage_size
        end = min(start + stage_size, total_samples)
        stage_indices = list(sorted_indices[start:end])
        if not stage_indices:
            continue

        stage_dir = ensure_directory(output_dir / str(stage + 1))
        for local_rank, idx in enumerate(stage_indices[:samples_per_bucket]):
            image_tensor, label = dataset[idx]
            denormalized = image_tensor * std + mean
            denormalized = denormalized.clamp(0.0, 1.0)
            entropy_value = entropies[idx].item()
            filename = f"rank{local_rank:02d}_idx{idx}_y{label}_H{entropy_value:.3f}.png"
            save_image(denormalized, stage_dir / filename)


def ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MNIST Curriculum Learning Pipeline")
    parser.add_argument("--data-dir", type=Path, default=Path("./data"), help="Directory to store/download MNIST")
    parser.add_argument("--results-dir", type=Path, default=Path("./results"), help="Directory to write results")
    parser.add_argument("--batch-size", type=int, default=128, help="Mini-batch size")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of dataloader workers")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Learning rate for both models")
    parser.add_argument("--baseline-epochs", type=int, default=5, help="Epochs for the baseline model")
    parser.add_argument(
        "--curriculum-stages",
        type=int,
        default=100,
        help="Number of curriculum stages (easy to hard)",
    )
    parser.add_argument(
        "--epochs-per-stage",
        type=int,
        default=1,
        help="Number of epochs to train on each curriculum stage",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--device", type=str, default="", help="Device identifier (e.g. 'cuda:0', defaults to auto)")
    parser.add_argument(
        "--save-metrics",
        action="store_true",
        help="Persist metrics to JSON (enabled by default)",
    )
    parser.add_argument(
        "--no-save-metrics",
        dest="save_metrics",
        action="store_false",
        help="Disable metrics JSON export",
    )
    parser.add_argument(
        "--model",
        choices=["cnn", "mlp"],
        default="mlp",
        help="Backbone architecture to train (default: mlp)",
    )
    parser.add_argument(
        "--export-bucket-samples",
        action="store_true",
        help="Export exemplar images from each curriculum bucket",
    )
    parser.add_argument(
        "--samples-per-bucket",
        type=int,
        default=8,
        help="Number of images to export per bucket when exporting samples",
    )
    parser.add_argument(
        "--samples-only",
        action="store_true",
        help="Skip curriculum training after exporting bucket samples",
    )
    parser.set_defaults(save_metrics=True)
    args = parser.parse_args()

    if args.curriculum_stages <= 0:
        parser.error("--curriculum-stages must be positive")
    if args.epochs_per_stage <= 0:
        parser.error("--epochs-per-stage must be positive")
    if args.samples_per_bucket <= 0:
        parser.error("--samples-per-bucket must be positive")
    if args.samples_only and not args.export_bucket_samples:
        parser.error("--samples-only requires --export-bucket-samples")

    return args


def build_model(name: str) -> nn.Module:
    name = name.lower()
    if name == "cnn":
        return SimpleMNISTCNN()
    if name == "mlp":
        return SimpleMNISTMLP()
    raise ValueError(f"Unsupported model type: {name}")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = get_device(args.device)
    print(f"Using device: {device}")

    train_dataset, test_dataset, train_loader, test_loader = prepare_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    results_dir = ensure_directory(args.results_dir)

    # Baseline training
    baseline_model = build_model(args.model).to(device)
    baseline_metrics = train_baseline(
        baseline_model,
        train_loader,
        test_loader,
        device,
        num_epochs=args.baseline_epochs,
        learning_rate=args.learning_rate,
    )

    # Compute entropies and build curriculum
    _, entropies = compute_entropies(
        baseline_model,
        train_dataset,
        device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    sorted_indices = torch.argsort(entropies, descending=False)

    curriculum_loaders, stage_means = build_curriculum_loaders_with_entropies(
        train_dataset,
        sorted_indices.tolist(),
        entropies,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        stages=args.curriculum_stages,
    )

    plot_entropy_distribution(entropies.cpu(), stage_means, results_dir)
    plot_curriculum_schedule(stage_means, results_dir)

    if args.export_bucket_samples:
        samples_dir = results_dir / "bucket_samples"
        export_bucket_samples(
            dataset=train_dataset,
            sorted_indices=sorted_indices.tolist(),
            entropies=entropies,
            stages=args.curriculum_stages,
            samples_per_bucket=args.samples_per_bucket,
            output_dir=samples_dir,
        )
        print(f"Exported bucket samples to {samples_dir.resolve()}")

    if args.samples_only:
        if args.save_metrics:
            metrics_payload = {
                "baseline": baseline_metrics.to_dict(),
                "stage_mean_entropies": stage_means,
            }
            metrics_path = results_dir / "metrics.json"
            with metrics_path.open("w", encoding="utf-8") as fp:
                json.dump(metrics_payload, fp, indent=2)
            print(f"Saved metrics to {metrics_path}")

        print("Baseline training and bucket export complete. Curriculum training skipped.")
        return

    curriculum_model = build_model(args.model).to(device)
    curriculum_metrics = train_curriculum(
        curriculum_model,
        curriculum_loaders,
        test_loader,
        device,
        learning_rate=args.learning_rate,
        epochs_per_stage=args.epochs_per_stage,
    )

    plot_metric_comparison(baseline_metrics, curriculum_metrics, results_dir)

    if args.save_metrics:
        metrics_payload = {
            "baseline": baseline_metrics.to_dict(),
            "curriculum": curriculum_metrics.to_dict(),
            "stage_mean_entropies": stage_means,
        }
        metrics_path = results_dir / "metrics.json"
        with metrics_path.open("w", encoding="utf-8") as fp:
            json.dump(metrics_payload, fp, indent=2)
        print(f"Saved metrics to {metrics_path}")

    print("Pipeline complete. Results stored in:", results_dir.resolve())


if __name__ == "__main__":
    main()


