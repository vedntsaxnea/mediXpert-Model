"""
STEP 5: Training Setup

This module defines a complete training setup for diabetic retinopathy classification:
- Loss function: CrossEntropyLoss
- Optimizer: Adam
- Learning rate scheduler
- Metrics tracking: accuracy, precision, recall
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
from urllib.error import URLError

import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, precision_score, recall_score

from model import get_model, freeze_backbone
from data_loader_local import LocalDiablopeDataLoader


@dataclass
class TrainingConfig:
    """Configuration for training setup."""

    model_name: str = "resnet50"
    num_classes: int = 5
    pretrained: bool = True
    freeze_feature_extractor: bool = True

    batch_size: int = 8
    img_size: int = 224

    learning_rate: float = 1e-3
    weight_decay: float = 1e-4

    scheduler_step_size: int = 5
    scheduler_gamma: float = 0.1

    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class MetricsTracker:
    """Track and compute classification metrics."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.losses: List[float] = []
        self.all_preds: List[int] = []
        self.all_labels: List[int] = []

    def update(self, loss_value: float, logits: torch.Tensor, labels: torch.Tensor) -> None:
        self.losses.append(float(loss_value))

        preds = torch.argmax(logits, dim=1)
        self.all_preds.extend(preds.detach().cpu().tolist())
        self.all_labels.extend(labels.detach().cpu().tolist())

    def compute(self) -> Dict[str, float]:
        if not self.all_labels:
            return {
                "loss": 0.0,
                "accuracy": 0.0,
                "precision": 0.0,
                "recall": 0.0,
            }

        avg_loss = sum(self.losses) / max(len(self.losses), 1)
        accuracy = accuracy_score(self.all_labels, self.all_preds)
        precision = precision_score(self.all_labels, self.all_preds, average="weighted", zero_division=0)
        recall = recall_score(self.all_labels, self.all_preds, average="weighted", zero_division=0)

        return {
            "loss": float(avg_loss),
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
        }


def create_training_components(
    config: TrainingConfig,
) -> Tuple[nn.Module, nn.Module, optim.Optimizer, optim.lr_scheduler._LRScheduler]:
    """
    Build model and core training components.

    Returns:
        model, criterion, optimizer, scheduler
    """
    try:
        model = get_model(
            model_name=config.model_name,
            num_classes=config.num_classes,
            pretrained=config.pretrained,
        )
    except (URLError, ConnectionError, OSError) as exc:
        # Fallback lets setup continue if pretrained weights cannot be downloaded.
        print("⚠️  Pretrained weight download failed; falling back to random initialization.")
        print(f"   Reason: {exc}")
        model = get_model(
            model_name=config.model_name,
            num_classes=config.num_classes,
            pretrained=False,
        )

    if config.freeze_feature_extractor:
        freeze_backbone(model, config.model_name)

    model = model.to(config.device)

    criterion = nn.CrossEntropyLoss()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.Adam(
        trainable_params,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=config.scheduler_step_size,
        gamma=config.scheduler_gamma,
    )

    return model, criterion, optimizer, scheduler


def preview_batch_and_metrics(config: TrainingConfig) -> None:
    """Quick smoke test for data + setup + metric computation."""
    print("\n" + "=" * 72)
    print("STEP 5: TRAINING SETUP")
    print("=" * 72)

    print("\n1) Loading DataLoaders...")
    loader = LocalDiablopeDataLoader(dataset_path="./data/synthetic_dr")
    dataloaders = loader.create_dataloaders(
        batch_size=config.batch_size,
        img_size=config.img_size,
    )

    print("\n2) Creating Model + Loss + Optimizer + Scheduler...")
    model, criterion, optimizer, scheduler = create_training_components(config)

    print(f"   Device: {config.device}")
    print(f"   Model: {config.model_name}")
    print(f"   Loss: {criterion.__class__.__name__}")
    print(f"   Optimizer: {optimizer.__class__.__name__} (lr={config.learning_rate})")
    print(
        f"   Scheduler: StepLR(step_size={config.scheduler_step_size}, gamma={config.scheduler_gamma})"
    )

    print("\n3) Running one forward pass to validate setup...")
    model.train()
    tracker = MetricsTracker()

    batch = next(iter(dataloaders["train"]))
    images = batch["image"].to(config.device)
    labels = batch["label"].to(config.device)

    logits = model(images)
    loss = criterion(logits, labels)

    tracker.update(loss.item(), logits, labels)
    metrics = tracker.compute()

    print(f"   Input batch shape: {tuple(images.shape)}")
    print(f"   Output logits shape: {tuple(logits.shape)}")
    print(f"   One-batch loss: {metrics['loss']:.4f}")
    print(f"   One-batch accuracy: {metrics['accuracy']:.4f}")
    print(f"   One-batch precision: {metrics['precision']:.4f}")
    print(f"   One-batch recall: {metrics['recall']:.4f}")

    print("\n4) Checking scheduler behavior...")
    current_lr = optimizer.param_groups[0]["lr"]
    print(f"   LR before step: {current_lr:.6f}")
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    scheduler.step()
    next_lr = optimizer.param_groups[0]["lr"]
    print(f"   LR after step:  {next_lr:.6f}")

    print("\n" + "=" * 72)
    print("STEP 5 COMPLETED: Training setup is ready.")
    print("=" * 72)


if __name__ == "__main__":
    cfg = TrainingConfig(
        model_name="resnet50",
        num_classes=5,
        pretrained=True,
        freeze_feature_extractor=True,
        batch_size=8,
        img_size=224,
        learning_rate=1e-3,
        scheduler_step_size=5,
        scheduler_gamma=0.1,
    )
    preview_batch_and_metrics(cfg)
