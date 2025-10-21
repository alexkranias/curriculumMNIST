#!/usr/bin/env python3
"""Data efficiency experiment: Compare standard SGD vs curriculum learning after single epoch.

This script implements three training methods to test data efficiency:

1. Standard learning: Train on shuffled data with batch size 16
2. Standard curriculum: Train on sorted data (easy to hard) with batch size 16
3. Curriculum with review: Sample from growing uniform distribution [0,k] with batch size 16

The experiment measures test accuracy after a single epoch and tracks accuracy
for three difficulty buckets (1st, 50th, 99th percentiles) over training.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from tqdm import tqdm


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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
class BucketMetrics:
    """Metrics for a specific difficulty bucket."""
    accuracies: List[float]
    indices: List[int]


@dataclass
class ExperimentMetrics:
    """Metrics for the entire experiment."""
    standard: BucketMetrics
    curriculum_standard: BucketMetrics
    curriculum_review: BucketMetrics
    bucket_percentiles: List[int]


def get_device(device_arg: str) -> torch.device:
    if device_arg:
        device = torch.device(device_arg)
    else:
        # Prioritize MPS on Mac, then CUDA, then CPU
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    return device


def create_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    device: torch.device,
) -> DataLoader:
    """Create DataLoader with device-appropriate settings."""
    # MPS doesn't support pin_memory, so only use it for CUDA
    pin_memory = device.type == "cuda"

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def prepare_dataloaders(
    data_dir: Path,
    batch_size: int,
    num_workers: int,
    device: torch.device,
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

    train_loader = create_dataloader(
        train_dataset, batch_size, shuffle=True, num_workers=num_workers, device=device
    )

    test_loader = create_dataloader(
        test_dataset, batch_size, shuffle=False, num_workers=num_workers, device=device
    )

    return train_dataset, test_dataset, train_loader, test_loader


@torch.no_grad()
def compute_entropies(
    model: nn.Module,
    dataset: Dataset,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute logits and entropies for every sample in the dataset."""

    loader = create_dataloader(
        dataset, batch_size, shuffle=False, num_workers=num_workers, device=device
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


def create_test_buckets(
    test_dataset: Dataset,
    entropies: torch.Tensor,
    percentiles: List[int] = [1, 50, 99],
    samples_per_bucket: int = 100
) -> Dict[int, List[int]]:
    """Create test sample buckets based on entropy percentiles."""
    sorted_indices = torch.argsort(entropies, descending=False)
    total_samples = len(entropies)
    buckets = {}

    for percentile in percentiles:
        # Find the range around this percentile
        center_idx = int((percentile / 100.0) * (total_samples - 1))

        # Create a bucket around the percentile (take samples_per_bucket samples around the center)
        start_idx = max(0, center_idx - samples_per_bucket // 2)
        end_idx = min(total_samples, center_idx + samples_per_bucket // 2)

        # If we don't have enough samples, take what we can
        bucket_indices = sorted_indices[start_idx:end_idx].tolist()

        # Ensure we have at least some samples
        if len(bucket_indices) == 0:
            bucket_indices = [sorted_indices[center_idx].item()]

        buckets[percentile] = bucket_indices

    return buckets


def evaluate_bucket_accuracy(
    model: nn.Module,
    dataset: Dataset,
    bucket_indices: List[int],
    device: torch.device,
    batch_size: int = 32,
) -> float:
    """Evaluate model accuracy on specific bucket samples."""
    if not bucket_indices:
        return 0.0

    # Create a subset with the bucket indices
    subset = Subset(dataset, bucket_indices)
    loader = create_dataloader(subset, batch_size, shuffle=False, num_workers=0, device=device)

    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            logits = model(inputs)
            predictions = logits.argmax(dim=1)
            correct += (predictions == targets).sum().item()
            total += targets.size(0)

    return correct / total if total > 0 else 0.0


def run_epochs_with_bucket_tracking(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    test_dataset: Dataset,
    test_buckets: Dict[int, List[int]],
    bucket_accuracies: Dict[int, List[float]],
    num_epochs: int = 1,
    eval_frequency: int = 50,  # Evaluate every N mini-batches
) -> Tuple[List[float], List[float]]:
    """Run multiple epochs and track bucket accuracies at regular intervals during training."""
    epoch_losses = []
    epoch_accs = []

    total_batches_processed = 0

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_samples = 0
        epoch_batch_count = 0

        for inputs, targets in tqdm(data_loader, desc=f"Epoch {epoch+1}/{num_epochs}", leave=False):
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
            epoch_batch_count += 1
            total_batches_processed += 1

            # Evaluate bucket accuracies at regular intervals
            if total_batches_processed % eval_frequency == 0 or epoch_batch_count == len(data_loader):
                for percentile, indices in test_buckets.items():
                    acc = evaluate_bucket_accuracy(model, test_dataset, indices, device)
                    bucket_accuracies[percentile].append(acc)

        epoch_loss = running_loss / running_samples
        epoch_acc = running_correct / running_samples

        epoch_losses.append(epoch_loss)
        epoch_accs.append(epoch_acc)

    return epoch_losses, epoch_accs


def train_standard_learning(
    model: nn.Module,
    train_dataset: Dataset,
    test_dataset: Dataset,
    test_buckets: Dict[int, List[int]],
    device: torch.device,
    num_epochs: int = 10,
    batch_size: int = 16,
    num_workers: int = 4,
    learning_rate: float = 1e-3,
) -> BucketMetrics:
    """Train with standard learning: shuffled data, batch size 16."""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    train_loader = create_dataloader(
        train_dataset, batch_size, shuffle=True, num_workers=num_workers, device=device
    )

    bucket_accuracies: Dict[int, List[float]] = {p: [] for p in test_buckets.keys()}

    # Multiple epoch training
    train_losses, train_accs = run_epochs_with_bucket_tracking(
        model, train_loader, criterion, optimizer, device,
        test_dataset, test_buckets, bucket_accuracies, num_epochs=num_epochs, eval_frequency=50
    )

    print(".4f")
    return BucketMetrics(
        accuracies=list(bucket_accuracies.values()),
        indices=list(bucket_accuracies.keys())
    )


def train_curriculum_standard(
    model: nn.Module,
    train_dataset: Dataset,
    test_dataset: Dataset,
    test_buckets: Dict[int, List[int]],
    sorted_indices: List[int],
    device: torch.device,
    num_epochs: int = 10,
    batch_size: int = 16,
    num_workers: int = 4,
    learning_rate: float = 1e-3,
) -> BucketMetrics:
    """Train with standard curriculum: sorted data (easy to hard), batch size 16."""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    train_loader = create_dataloader(
        Subset(train_dataset, sorted_indices), batch_size, shuffle=False, num_workers=num_workers, device=device
    )

    bucket_accuracies: Dict[int, List[float]] = {p: [] for p in test_buckets.keys()}

    # Multiple epoch training
    train_losses, train_accs = run_epochs_with_bucket_tracking(
        model, train_loader, criterion, optimizer, device,
        test_dataset, test_buckets, bucket_accuracies, num_epochs=num_epochs, eval_frequency=50
    )

    print(".4f")
    return BucketMetrics(
        accuracies=list(bucket_accuracies.values()),
        indices=list(bucket_accuracies.keys())
    )


def create_curriculum_review_batches(
    sorted_indices: List[int],
    batch_size: int = 16,
    review_speed: float = 1.0,
) -> List[List[int]]:
    """Pre-compute all mini-batches for curriculum review training."""
    total_samples = len(sorted_indices)
    total_batches = (total_samples + batch_size - 1) // batch_size
    batches = []

    for batch_idx in tqdm(range(total_batches), desc="Creating curriculum review batches", leave=False):
        # Linear growth of upper bound over the epoch, modulated by review_speed
        progress = (batch_idx + 1) / total_batches
        upper_bound = int(review_speed * progress * total_samples)
        upper_bound = min(upper_bound, total_samples)  # Don't exceed total samples
        upper_bound = max(upper_bound, batch_size)  # At least batch_size samples

        # Sample batch_size indices from [0, upper_bound) with replacement allowed
        available_indices = sorted_indices[:upper_bound]
        if len(available_indices) <= batch_size:
            # If we don't have enough samples yet, use all available (with replacement if needed)
            batch_indices = np.random.choice(available_indices, size=batch_size, replace=True).tolist()
        else:
            # Sample with replacement to allow for mixed difficulty within batch
            batch_indices = np.random.choice(available_indices, size=batch_size, replace=True).tolist()

        batches.append(batch_indices)

    return batches


def train_curriculum_review(
    model: nn.Module,
    train_dataset: Dataset,
    test_dataset: Dataset,
    test_buckets: Dict[int, List[int]],
    sorted_indices: List[int],
    device: torch.device,
    num_epochs: int = 10,
    review_speed: float = 1.0,
    batch_size: int = 16,
    num_workers: int = 4,
    learning_rate: float = 1e-3,
) -> BucketMetrics:
    """Train with curriculum review: sample from growing uniform distribution."""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    total_samples = len(sorted_indices)
    total_batches = (total_samples + batch_size - 1) // batch_size

    bucket_accuracies: Dict[int, List[float]] = {p: [] for p in test_buckets.keys()}

    # Multiple epochs with growing upper bound
    for epoch in range(num_epochs):
        for batch_idx in tqdm(range(total_batches), desc=f"Epoch {epoch+1}/{num_epochs} - Curriculum review", leave=False):
            # Linear growth of upper bound over the epoch, modulated by review_speed
            progress = (batch_idx + 1) / total_batches
            upper_bound = int(review_speed * progress * total_samples)
            upper_bound = min(upper_bound, total_samples)  # Don't exceed total samples
            upper_bound = max(upper_bound, batch_size)  # At least batch_size samples

            # Sample batch_size indices from [0, upper_bound) with replacement allowed
            available_indices = sorted_indices[:upper_bound]
            if len(available_indices) <= batch_size:
                # If we don't have enough samples yet, use all available (with replacement if needed)
                batch_indices = np.random.choice(available_indices, size=batch_size, replace=True).tolist()
            else:
                # Sample with replacement to allow for mixed difficulty within batch
                batch_indices = np.random.choice(available_indices, size=batch_size, replace=True).tolist()

            # Get the batch data directly from dataset (much faster than creating DataLoader each time)
            inputs = torch.stack([train_dataset[idx][0] for idx in batch_indices])
            targets = torch.tensor([train_dataset[idx][1] for idx in batch_indices])

            inputs = inputs.to(device)
            targets = targets.to(device)

            # Train step
            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

        # Evaluate bucket accuracies after each epoch
        for percentile, indices in test_buckets.items():
            acc = evaluate_bucket_accuracy(model, test_dataset, indices, device)
            bucket_accuracies[percentile].append(acc)

    print(".4f")
    return BucketMetrics(
        accuracies=list(bucket_accuracies.values()),
        indices=list(bucket_accuracies.keys())
    )


def plot_bucket_accuracies(
    metrics: ExperimentMetrics,
    num_epochs: int,
    batch_size: int,
    results_dir: Path,
    eval_frequency: int = 50,
) -> None:
    """Plot accuracy curves for three difficulty buckets over mini-batch updates."""
    plt.style.use("seaborn-v0_8-darkgrid")
    fig, ax = plt.subplots(figsize=(12, 8))

    colors = ['#4C72B0', '#55A868', '#C44E52']  # Blue, green, red
    labels = ['1st Percentile (Easy)', '50th Percentile (Medium)', '99th Percentile (Hard)']

    # Calculate total batches per epoch
    total_samples = 60000  # MNIST training set size
    batches_per_epoch = (total_samples + batch_size - 1) // batch_size

    # Plot each method
    methods = [
        ('Standard Learning', metrics.standard),
        ('Standard Curriculum', metrics.curriculum_standard),
        ('Curriculum with Review', metrics.curriculum_review)
    ]

    for i, (method_name, bucket_metrics) in enumerate(methods):
        for j, (percentile, accuracies) in enumerate(zip(bucket_metrics.indices, bucket_metrics.accuracies)):
            # Create mini-batch update numbers (every eval_frequency batches)
            mini_batch_updates = np.arange(eval_frequency, len(accuracies) * eval_frequency + 1, eval_frequency)

            # Ensure we don't exceed the total batches for the epoch
            mini_batch_updates = mini_batch_updates[:len(accuracies)]

            # Plot as lines with markers
            ax.plot(mini_batch_updates, accuracies,
                   label=f'{method_name} - {labels[j]}',
                   color=colors[j],
                   linestyle=['-', '--', '-.'][i],
                   linewidth=2, marker=['o', 's', '^'][i], markersize=4, markevery=max(1, len(accuracies)//20))

    ax.set_title('Data Efficiency: Test Accuracy by Difficulty Level', fontsize=14)
    ax.set_xlabel('Mini-batch Updates')
    ax.set_ylabel('Test Accuracy')
    ax.set_ylim(0.0, 1.05)

    # Format x-axis ticks to show thousands
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x):,}'))

    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(results_dir / "difficulty_accuracy_comparison.png", dpi=300, bbox_inches='tight')
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MNIST Data Efficiency Experiment")
    parser.add_argument("--data-dir", type=Path, default=Path("./data"), help="Directory to store/download MNIST")
    parser.add_argument("--results-dir", type=Path, default=Path("./results"), help="Directory to write results")
    parser.add_argument("--batch-size", type=int, default=16, help="Mini-batch size for experiment")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of dataloader workers")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Learning rate for all models")
    parser.add_argument("--baseline-epochs", type=int, default=5, help="Epochs for baseline model to compute entropies")
    parser.add_argument("--num-epochs", type=int, default=10, help="Number of epochs to train each method")
    parser.add_argument("--review-speed", type=float, default=1.0, help="Speed of upper bound growth for curriculum review")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--device", type=str, default="", help="Device identifier (e.g. 'cuda:0', defaults to auto)")
    parser.add_argument("--eval-frequency", type=int, default=50, help="Evaluate bucket accuracies every N batches")
    parser.add_argument("--eval-frequency-curriculum", type=int, default=200, help="Evaluate bucket accuracies every N batches for curriculum methods")
    parser.add_argument("--save-metrics", action="store_true", default=True, help="Save metrics to JSON")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = get_device(args.device)
    print(f"Using device: {device}")

    # Prepare data
    train_dataset, test_dataset, _, _ = prepare_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=device,
    )

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Train baseline model to compute entropies
    print("Training baseline model to compute sample difficulties...")
    baseline_model = SimpleMNISTMLP().to(device)
    baseline_loader = create_dataloader(train_dataset, 128, shuffle=True, num_workers=args.num_workers, device=device)
    baseline_criterion = nn.CrossEntropyLoss()
    baseline_optimizer = optim.Adam(baseline_model.parameters(), lr=args.learning_rate)

    for epoch in tqdm(range(args.baseline_epochs), desc="Baseline training"):
        baseline_model.train()
        running_loss = 0.0
        running_correct = 0
        running_samples = 0

        for inputs, targets in baseline_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            baseline_optimizer.zero_grad()
            logits = baseline_model(inputs)
            loss = baseline_criterion(logits, targets)
            loss.backward()
            baseline_optimizer.step()

            batch_size = targets.size(0)
            running_loss += loss.item() * batch_size
            running_correct += (logits.argmax(dim=1) == targets).sum().item()
            running_samples += batch_size

        train_loss = running_loss / running_samples
        train_acc = running_correct / running_samples
        print(".4f")

    # Compute entropies for all training samples
    _, train_entropies = compute_entropies(
        baseline_model, train_dataset, device, batch_size=128, num_workers=args.num_workers
    )
    _, test_entropies = compute_entropies(
        baseline_model, test_dataset, device, batch_size=128, num_workers=args.num_workers
    )

    # Sort training indices by entropy (easy to hard)
    sorted_train_indices = torch.argsort(train_entropies, descending=False).tolist()

    # Create test buckets for difficulty percentiles
    test_buckets = create_test_buckets(test_dataset, test_entropies, percentiles=[1, 50, 99], samples_per_bucket=100)
    print(f"Created test buckets: {test_buckets}")

    # Run three training experiments
    print("\n=== Running Data Efficiency Experiments ===")

    # 1. Standard learning
    print("\n1. Training with standard learning...")
    model1 = SimpleMNISTMLP().to(device)
    standard_metrics = train_standard_learning(
        model1, train_dataset, test_dataset, test_buckets, device,
        num_epochs=args.num_epochs, batch_size=args.batch_size, num_workers=args.num_workers, learning_rate=args.learning_rate
    )

    # 2. Standard curriculum
    print("\n2. Training with standard curriculum...")
    model2 = SimpleMNISTMLP().to(device)
    curriculum_standard_metrics = train_curriculum_standard(
        model2, train_dataset, test_dataset, test_buckets, sorted_train_indices, device,
        num_epochs=args.num_epochs, batch_size=args.batch_size, num_workers=args.num_workers, learning_rate=args.learning_rate
    )

    # 3. Curriculum with review
    print("\n3. Training with curriculum review...")
    model3 = SimpleMNISTMLP().to(device)
    curriculum_review_metrics = train_curriculum_review(
        model3, train_dataset, test_dataset, test_buckets, sorted_train_indices, device,
        num_epochs=args.num_epochs, review_speed=args.review_speed, batch_size=args.batch_size,
        num_workers=args.num_workers, learning_rate=args.learning_rate
    )

    # Combine metrics
    experiment_metrics = ExperimentMetrics(
        standard=standard_metrics,
        curriculum_standard=curriculum_standard_metrics,
        curriculum_review=curriculum_review_metrics,
        bucket_percentiles=[1, 50, 99]
    )

    # Plot results
    plot_bucket_accuracies(experiment_metrics, args.num_epochs, args.batch_size, results_dir, eval_frequency=50)

    # Save metrics
    if args.save_metrics:
        metrics_dict = {
            "standard": {
                "accuracies": standard_metrics.accuracies,
                "indices": standard_metrics.indices
            },
            "curriculum_standard": {
                "accuracies": curriculum_standard_metrics.accuracies,
                "indices": curriculum_standard_metrics.indices
            },
            "curriculum_review": {
                "accuracies": curriculum_review_metrics.accuracies,
                "indices": curriculum_review_metrics.indices
            },
            "bucket_percentiles": experiment_metrics.bucket_percentiles
        }

        metrics_path = results_dir / "data_efficiency_metrics.json"
        with metrics_path.open("w", encoding="utf-8") as fp:
            json.dump(metrics_dict, fp, indent=2)
        print(f"\nSaved metrics to {metrics_path}")

    print(f"\nData efficiency experiment complete. Results saved to {results_dir}")


if __name__ == "__main__":
    main()
