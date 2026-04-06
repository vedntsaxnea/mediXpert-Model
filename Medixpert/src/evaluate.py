"""
STEP 7: Model Evaluation

Complete evaluation pipeline with:
- Test set evaluation
- Confusion matrix
- Classification report (precision, recall, F1-score per class)
- Visualization
- Model predictions on test data
"""

import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
import seaborn as sns

from model import get_model, count_parameters
from training_setup import TrainingConfig
from data_loader_local import LocalDiablopeDataLoader


# Class labels for diabetic retinopathy
CLASS_LABELS = {
    0: "No DR (Normal)",
    1: "Mild DR",
    2: "Moderate DR",
    3: "Severe DR",
    4: "Proliferative DR",
}


class ModelEvaluator:
    """Evaluate model on test set with detailed metrics and visualizations."""

    def __init__(
        self,
        model: nn.Module,
        checkpoint_path: str,
        device: str,
    ):
        self.model = model
        self.device = device

        # Load best checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()
        print(f"✅ Loaded best model from {checkpoint_path}")

        self.predictions = []
        self.true_labels = []
        self.confidences = []

    def evaluate(self, dataloader: DataLoader) -> dict:
        """
        Evaluate model on test set.

        Returns:
            Dictionary with all metrics
        """
        print(f"\n🔍 Evaluating on test set...")
        print("=" * 80)

        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                images = batch["image"].to(self.device)
                labels = batch["label"].to(self.device)

                logits = self.model(images)
                probs = torch.softmax(logits, dim=1)
                preds = torch.argmax(probs, dim=1)

                # Store predictions
                self.predictions.extend(preds.cpu().numpy())
                self.true_labels.extend(labels.cpu().numpy())
                self.confidences.extend(probs.max(dim=1)[0].cpu().numpy())

        self.predictions = np.array(self.predictions)
        self.true_labels = np.array(self.true_labels)
        self.confidences = np.array(self.confidences)

        # Compute metrics
        accuracy = accuracy_score(self.true_labels, self.predictions)
        precision = precision_score(self.true_labels, self.predictions, average="weighted", zero_division=0)
        recall = recall_score(self.true_labels, self.predictions, average="weighted", zero_division=0)
        f1 = f1_score(self.true_labels, self.predictions, average="weighted", zero_division=0)

        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    def print_classification_report(self):
        """Print detailed classification report."""
        print("\n" + "=" * 80)
        print("CLASSIFICATION REPORT (Per-Class Metrics)")
        print("=" * 80)

        report = classification_report(
            self.true_labels,
            self.predictions,
            target_names=[CLASS_LABELS[i] for i in range(5)],
            digits=4,
        )
        print(report)

    def plot_confusion_matrix(self, save_path: str = "confusion_matrix.png"):
        """Plot and save confusion matrix."""
        cm = confusion_matrix(self.true_labels, self.predictions, labels=list(range(5)))

        # Normalize for better visualization
        cm_normalized = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # Raw counts
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=[CLASS_LABELS[i] for i in range(5)],
            yticklabels=[CLASS_LABELS[i] for i in range(5)],
            ax=axes[0],
            cbar_kws={"label": "Count"},
        )
        axes[0].set_xlabel("Predicted Label")
        axes[0].set_ylabel("True Label")
        axes[0].set_title("Confusion Matrix (Raw Counts)")

        # Normalized (percentages)
        sns.heatmap(
            cm_normalized,
            annot=True,
            fmt=".2%",
            cmap="Greens",
            xticklabels=[CLASS_LABELS[i] for i in range(5)],
            yticklabels=[CLASS_LABELS[i] for i in range(5)],
            ax=axes[1],
            cbar_kws={"label": "Percentage"},
        )
        axes[1].set_xlabel("Predicted Label")
        axes[1].set_ylabel("True Label")
        axes[1].set_title("Confusion Matrix (Normalized %)")

        plt.suptitle("Confusion Matrix - Diabetic Retinopathy Detection", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(save_path, dpi=100, bbox_inches="tight")
        print(f"\n✅ Confusion matrix saved to {save_path}")
        plt.show()

    def plot_confidence_distribution(self, save_path: str = "confidence_distribution.png"):
        """Plot model confidence distribution."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Overall confidence
        axes[0].hist(self.confidences, bins=20, edgecolor="black", alpha=0.7, color="skyblue")
        axes[0].axvline(self.confidences.mean(), color="red", linestyle="--", linewidth=2, label=f"Mean: {self.confidences.mean():.3f}")
        axes[0].set_xlabel("Model Confidence")
        axes[0].set_ylabel("Frequency")
        axes[0].set_title("Distribution of Model Confidence")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Confidence by correctness
        correct_mask = self.predictions == self.true_labels
        axes[1].hist(self.confidences[correct_mask], bins=15, alpha=0.7, label="Correct", color="green", edgecolor="black")
        axes[1].hist(self.confidences[~correct_mask], bins=15, alpha=0.7, label="Incorrect", color="red", edgecolor="black")
        axes[1].set_xlabel("Model Confidence")
        axes[1].set_ylabel("Frequency")
        axes[1].set_title("Confidence: Correct vs Incorrect Predictions")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=100, bbox_inches="tight")
        print(f"✅ Confidence distribution saved to {save_path}")
        plt.show()

    def print_summary(self, metrics: dict):
        """Print overall evaluation summary."""
        print("\n" + "=" * 80)
        print("TEST SET EVALUATION SUMMARY")
        print("=" * 80)

        total_params, trainable_params = count_parameters(self.model)
        print(f"\n📊 Model Information:")
        print(f"   Total parameters: {total_params:,}")
        print(f"   Trainable parameters: {trainable_params:,}")
        print(f"   Device: {self.device}")

        print(f"\n🎯 Overall Metrics:")
        print(f"   Accuracy:  {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
        print(f"   Precision: {metrics['precision']:.4f}")
        print(f"   Recall:    {metrics['recall']:.4f}")
        print(f"   F1-Score:  {metrics['f1']:.4f}")

        # Per-class accuracy
        print(f"\n📈 Per-Class Accuracy:")
        for class_id in range(5):
            mask = self.true_labels == class_id
            if mask.sum() > 0:
                class_acc = (self.predictions[mask] == self.true_labels[mask]).mean()
                count = mask.sum()
                print(f"   {CLASS_LABELS[class_id]:20s}: {class_acc:.4f} ({count} samples)")

        # Prediction statistics
        correct = (self.predictions == self.true_labels).sum()
        total = len(self.true_labels)
        print(f"\n✅ Correct predictions: {correct}/{total}")
        print(f"❌ Incorrect predictions: {total - correct}/{total}")
        print("=" * 80)


def main():
    """Run complete evaluation pipeline."""
    # Configuration
    config = TrainingConfig(
        model_name="resnet50",
        num_classes=5,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    # Load DataLoaders
    print("Loading dataset...")
    loader = LocalDiablopeDataLoader(dataset_path="./data/synthetic_dr")
    dataloaders = loader.create_dataloaders(
        batch_size=8,
        img_size=224,
    )

    # Load model
    print("Creating model...")
    model = get_model(config.model_name, config.num_classes, pretrained=False)
    model = model.to(config.device)

    # Initialize evaluator
    evaluator = ModelEvaluator(
        model=model,
        checkpoint_path="./checkpoints/best_model.pth",
        device=config.device,
    )

    # Evaluate
    metrics = evaluator.evaluate(dataloaders["test"])

    # Visualizations
    print("\nGenerating visualizations...")
    evaluator.plot_confusion_matrix(save_path="confusion_matrix.png")
    evaluator.plot_confidence_distribution(save_path="confidence_distribution.png")

    # Reports
    evaluator.print_classification_report()
    evaluator.print_summary(metrics)


if __name__ == "__main__":
    main()
