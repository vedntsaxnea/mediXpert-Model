"""
STEP 6: Model Training

Complete training pipeline with:
- Training and validation loops
- Epoch-by-epoch accuracy tracking
- Loss curves
- Early stopping
- Model checkpointing (save best model)
- Clear progress output
"""

import os
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from model import get_model, freeze_backbone, count_parameters
from training_setup import TrainingConfig, MetricsTracker, create_training_components
from data_loader_local import LocalDiablopeDataLoader


class ModelTrainer:
    """Complete trainer with logging, checkpointing, and early stopping."""

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler._LRScheduler,
        config: TrainingConfig,
        device: str,
        checkpoint_dir: str = "./checkpoints",
    ):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.device = device

        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(exist_ok=True)

        # Track metrics across epochs
        self.history = {
            "train_loss": [],
            "train_acc": [],
            "train_prec": [],
            "train_rec": [],
            "val_loss": [],
            "val_acc": [],
            "val_prec": [],
            "val_rec": [],
        }

        self.best_val_acc = 0.0
        self.best_epoch = 0

    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        """
        Run one training epoch.

        Returns:
            Dictionary with loss, accuracy, precision, recall
        """
        self.model.train()
        tracker = MetricsTracker()

        for batch_idx, batch in enumerate(dataloader):
            images = batch["image"].to(self.device)
            labels = batch["label"].to(self.device)

            # Forward pass
            self.optimizer.zero_grad()
            logits = self.model(images)
            loss = self.criterion(logits, labels)

            # Backward pass
            loss.backward()
            self.optimizer.step()

            # Track metrics
            tracker.update(loss.item(), logits, labels)

        return tracker.compute()

    def validate_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        """
        Run one validation epoch (no backprop).

        Returns:
            Dictionary with loss, accuracy, precision, recall
        """
        self.model.eval()
        tracker = MetricsTracker()

        with torch.no_grad():
            for batch in dataloader:
                images = batch["image"].to(self.device)
                labels = batch["label"].to(self.device)

                logits = self.model(images)
                loss = self.criterion(logits, labels)

                tracker.update(loss.item(), logits, labels)

        return tracker.compute()

    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            "epoch": epoch,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
        }

        if is_best:
            path = self.checkpoint_dir / "best_model.pth"
            torch.save(checkpoint, path)
            print(f"   💾 Best model saved to {path}")
        else:
            path = self.checkpoint_dir / f"epoch_{epoch}.pth"
            torch.save(checkpoint, path)

    def fit(
        self,
        train_dataloader: DataLoader,
        val_dataloader: DataLoader,
        num_epochs: int = 10,
        early_stopping_patience: int = 5,
    ):
        """
        Full training loop with validation and early stopping.

        Args:
            train_dataloader: Training DataLoader
            val_dataloader: Validation DataLoader
            num_epochs: Number of epochs to train
            early_stopping_patience: Epochs to wait before early stopping
        """
        print("\n" + "=" * 80)
        print("STEP 6: MODEL TRAINING")
        print("=" * 80)

        total_params, trainable_params = count_parameters(self.model)
        print(f"\n📊 Model Summary:")
        print(f"   Model: {self.config.model_name}")
        print(f"   Total parameters: {total_params:,}")
        print(f"   Trainable parameters: {trainable_params:,}")
        print(f"   Device: {self.device}")

        print(f"\n⚙️  Training Configuration:")
        print(f"   Batch size: {self.config.batch_size}")
        print(f"   Learning rate: {self.config.learning_rate}")
        print(f"   Scheduler: StepLR (step_size={self.config.scheduler_step_size}, gamma={self.config.scheduler_gamma})")
        print(f"   Epochs: {num_epochs}")
        print(f"   Early stopping patience: {early_stopping_patience}")

        patience_counter = 0

        print("\n" + "=" * 80)
        print("TRAINING PROGRESS")
        print("=" * 80)

        for epoch in range(num_epochs):
            print(f"\n🔄 Epoch {epoch + 1}/{num_epochs}")
            print("-" * 80)

            # Train
            train_metrics = self.train_epoch(train_dataloader)
            self.history["train_loss"].append(train_metrics["loss"])
            self.history["train_acc"].append(train_metrics["accuracy"])
            self.history["train_prec"].append(train_metrics["precision"])
            self.history["train_rec"].append(train_metrics["recall"])

            # Validate
            val_metrics = self.validate_epoch(val_dataloader)
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["val_acc"].append(val_metrics["accuracy"])
            self.history["val_prec"].append(val_metrics["precision"])
            self.history["val_rec"].append(val_metrics["recall"])

            # Print metrics
            print(f"   📈 Train - Loss: {train_metrics['loss']:.4f} | Acc: {train_metrics['accuracy']:.4f} | Prec: {train_metrics['precision']:.4f} | Rec: {train_metrics['recall']:.4f}")
            print(f"   📈 Val   - Loss: {val_metrics['loss']:.4f} | Acc: {val_metrics['accuracy']:.4f} | Prec: {val_metrics['precision']:.4f} | Rec: {val_metrics['recall']:.4f}")

            # Learning rate
            current_lr = self.optimizer.param_groups[0]["lr"]
            print(f"   🔧 Learning rate: {current_lr:.6f}")

            # Early stopping & best model
            is_best = val_metrics["accuracy"] > self.best_val_acc
            if is_best:
                self.best_val_acc = val_metrics["accuracy"]
                self.best_epoch = epoch + 1
                patience_counter = 0
                self.save_checkpoint(epoch + 1, is_best=True)
                print(f"   ✨ New best validation accuracy: {self.best_val_acc:.4f}")
            else:
                patience_counter += 1
                print(f"   ⏳ No improvement (patience: {patience_counter}/{early_stopping_patience})")

            # Scheduler step
            self.scheduler.step()

            # Early stopping
            if patience_counter >= early_stopping_patience:
                print(f"\n⛔ Early stopping triggered at epoch {epoch + 1}")
                break

        print("\n" + "=" * 80)
        print("TRAINING COMPLETED")
        print("=" * 80)
        print(f"✅ Best validation accuracy: {self.best_val_acc:.4f} (epoch {self.best_epoch})")
        print(f"✅ Total epochs trained: {epoch + 1}")
        print(f"✅ Best model saved to: {self.checkpoint_dir / 'best_model.pth'}")
        print("=" * 80 + "\n")

    def plot_training_history(self, save_path: str = "training_history.png"):
        """Plot training and validation curves."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Loss
        axes[0, 0].plot(self.history["train_loss"], label="Train", marker="o")
        axes[0, 0].plot(self.history["val_loss"], label="Validation", marker="s")
        axes[0, 0].set_xlabel("Epoch")
        axes[0, 0].set_ylabel("Loss")
        axes[0, 0].set_title("Training & Validation Loss")
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # Accuracy
        axes[0, 1].plot(self.history["train_acc"], label="Train", marker="o")
        axes[0, 1].plot(self.history["val_acc"], label="Validation", marker="s")
        axes[0, 1].set_xlabel("Epoch")
        axes[0, 1].set_ylabel("Accuracy")
        axes[0, 1].set_title("Training & Validation Accuracy")
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # Precision
        axes[1, 0].plot(self.history["train_prec"], label="Train", marker="o")
        axes[1, 0].plot(self.history["val_prec"], label="Validation", marker="s")
        axes[1, 0].set_xlabel("Epoch")
        axes[1, 0].set_ylabel("Precision")
        axes[1, 0].set_title("Training & Validation Precision")
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # Recall
        axes[1, 1].plot(self.history["train_rec"], label="Train", marker="o")
        axes[1, 1].plot(self.history["val_rec"], label="Validation", marker="s")
        axes[1, 1].set_xlabel("Epoch")
        axes[1, 1].set_ylabel("Recall")
        axes[1, 1].set_title("Training & Validation Recall")
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)

        plt.suptitle("Training History - Diabetic Retinopathy Detection", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(save_path, dpi=100, bbox_inches="tight")
        print(f"✅ Training history plot saved to {save_path}")
        plt.show()


def main():
    """Run complete training pipeline."""
    # Configuration
    config = TrainingConfig(
        model_name="resnet50",
        num_classes=5,
        pretrained=True,
        freeze_feature_extractor=True,
        batch_size=8,
        img_size=224,
        learning_rate=1e-3,
        scheduler_step_size=5,
        scheduler_gamma=0.1,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    # Load DataLoaders
    print("Loading dataset...")
    loader = LocalDiablopeDataLoader(dataset_path="./data/synthetic_dr")
    dataloaders = loader.create_dataloaders(
        batch_size=config.batch_size,
        img_size=config.img_size,
    )

    # Create training components
    print("Creating model and training components...")
    model, criterion, optimizer, scheduler = create_training_components(config)

    # Initialize trainer
    trainer = ModelTrainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
        device=config.device,
        checkpoint_dir="./checkpoints",
    )

    # Train
    trainer.fit(
        train_dataloader=dataloaders["train"],
        val_dataloader=dataloaders["val"],
        num_epochs=15,
        early_stopping_patience=5,
    )

    # Plot results
    print("\nGenerating training history plots...")
    trainer.plot_training_history(save_path="training_history.png")


if __name__ == "__main__":
    main()
