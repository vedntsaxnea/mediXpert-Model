"""
Data Loader for Diabetic Retinopathy Detection Dataset

This module handles:
- Loading dataset from Hugging Face
- Exploring dataset structure
- Visualizing sample images
- Analyzing class distribution
"""

import os
import sys
from pathlib import Path
import json
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image

from datasets import load_dataset, load_from_disk
import cv2
from huggingface_hub import login


class DiablopeDataLoader:
    """
    Data loader for Diabetic Retinopathy dataset from Hugging Face
    
    Dataset: https://huggingface.co/datasets/mzakariaz/diabetic_retinopathy
    Classes: 
    - 0: No Diabetic Retinopathy
    - 1: Mild Diabetic Retinopathy
    - 2: Moderate Diabetic Retinopathy
    - 3: Severe Diabetic Retinopathy
    - 4: Proliferative Diabetic Retinopathy
    """
    
    # Class labels
    CLASS_LABELS = {
        0: "No DR",
        1: "Mild",
        2: "Moderate", 
        3: "Severe",
        4: "Proliferative"
    }
    
    # Class colors for visualization
    CLASS_COLORS = {
        0: "#00AA00",  # Green
        1: "#FFFF00",  # Yellow
        2: "#FFA500",  # Orange
        3: "#FF6600",  # Red-Orange
        4: "#FF0000"   # Red
    }
    
    def __init__(self, hf_token=None, cache_dir="./data"):
        """
        Initialize data loader
        
        Args:
            hf_token (str): Hugging Face API token
            cache_dir (str): Directory to cache downloaded dataset
        """
        self.hf_token = hf_token or os.getenv("HF_TOKEN")
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        
        self.dataset = None
        self.dataset_info = None
        
        # Authenticate if token provided
        if self.hf_token:
            try:
                login(token=self.hf_token, add_to_git_credential=False)
                print("✅ Logged into Hugging Face")
            except Exception as e:
                print(f"⚠️  HF login warning: {e}")
    
    def load_dataset(self, dataset_name="mzakariaz/diabetic_retinopathy", split="train"):
        """
        Load dataset from Hugging Face
        
        Args:
            dataset_name (str): HF dataset name
            split (str): Dataset split (train/validation/test)
        
        Returns:
            Dataset object
        """
        try:
            # Try to load from cache first
            cached_path = self.cache_dir / f"{dataset_name}_{split}"
            if cached_path.exists():
                print(f"📦 Loading cached dataset from {cached_path}")
                self.dataset = load_from_disk(str(cached_path))
            else:
                print(f"📥 Downloading dataset: {dataset_name} (split: {split})...")
                self.dataset = load_dataset(
                    dataset_name,
                    split=split,
                    cache_dir=str(self.cache_dir),
                    trust_remote_code=True
                )
                # Save to cache
                print(f"💾 Saving dataset to cache...")
                self.dataset.save_to_disk(str(cached_path))
            
            print(f"✅ Dataset loaded successfully!")
            return self.dataset
            
        except Exception as e:
            print(f"❌ Error loading dataset: {e}")
            print(f"Dataset URL: https://huggingface.co/datasets/{dataset_name}")
            return None
    
    def get_dataset_info(self):
        """
        Get information about the dataset
        
        Returns:
            Dictionary with dataset statistics
        """
        if self.dataset is None:
            print("❌ No dataset loaded. Call load_dataset() first.")
            return None
        
        info = {
            "num_samples": len(self.dataset),
            "num_features": len(self.dataset.column_names),
            "column_names": self.dataset.column_names,
            "features": self.dataset.features,
        }
        
        # Get class distribution if label exists
        if "label" in self.dataset.column_names:
            labels = self.dataset["label"]
            class_dist = Counter(labels)
            info["class_distribution"] = dict(sorted(class_dist.items()))
            info["class_names"] = {k: self.CLASS_LABELS[k] for k in info["class_distribution"].keys()}
        
        self.dataset_info = info
        return info
    
    def print_dataset_info(self):
        """Print formatted dataset information"""
        if self.dataset is None:
            print("❌ No dataset loaded.")
            return
        
        info = self.get_dataset_info()
        
        print("\n" + "="*60)
        print("📊 DATASET INFORMATION")
        print("="*60)
        print(f"\n📈 Total Samples: {info['num_samples']}")
        print(f"🏷️  Total Features: {info['num_features']}")
        print(f"📝 Column Names: {info['column_names']}")
        
        if "class_distribution" in info:
            print(f"\n📊 CLASS DISTRIBUTION:")
            print("-" * 40)
            for class_id, count in sorted(info["class_distribution"].items()):
                class_name = self.CLASS_LABELS.get(class_id, f"Class {class_id}")
                percentage = (count / info['num_samples']) * 100
                print(f"  {class_id}: {class_name:15} - {count:5} samples ({percentage:5.1f}%)")
            print("-" * 40)
        
        print("\n📋 SAMPLE 1:")
        sample = self.dataset[0]
        for key, val in sample.items():
            if key == "image":
                if isinstance(val, Image.Image):
                    print(f"  {key}: PIL Image, size={val.size}")
                elif isinstance(val, dict) and "path" in val:
                    print(f"  {key}: Image path")
            else:
                print(f"  {key}: {val}")
        
        print("="*60 + "\n")
    
    def visualize_samples(self, num_samples=12, figsize=(15, 10)):
        """
        Visualize sample images from dataset
        
        Args:
            num_samples (int): Number of samples to visualize
            figsize (tuple): Figure size (width, height)
        """
        if self.dataset is None:
            print("❌ No dataset loaded.")
            return
        
        # Limit samples
        num_samples = min(num_samples, len(self.dataset))
        
        # Create subplot grid
        cols = 3
        rows = (num_samples + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=figsize)
        axes = axes.flatten()
        
        print(f"🖼️  Visualizing {num_samples} samples...")
        
        for idx in range(num_samples):
            sample = self.dataset[idx]
            ax = axes[idx]
            
            # Get image
            image = sample.get("image")
            if image is None and "image" in sample:
                image = Image.open(sample["image"]["path"])
            
            if image is not None:
                # Convert to numpy array if PIL Image
                if isinstance(image, Image.Image):
                    img_array = np.array(image)
                else:
                    img_array = image
                
                # Display image
                ax.imshow(img_array)
                
                # Add title with label if exists
                if "label" in sample:
                    label = sample["label"]
                    class_name = self.CLASS_LABELS.get(label, f"Class {label}")
                    color = self.CLASS_COLORS.get(label, "#000000")
                    ax.set_title(f"{class_name} (Label: {label})", 
                               color=color, fontweight="bold", fontsize=10)
            
            ax.axis("off")
        
        # Hide unused subplots
        for idx in range(num_samples, len(axes)):
            axes[idx].axis("off")
        
        plt.tight_layout()
        plt.savefig("sample_images.png", dpi=100, bbox_inches="tight")
        print("✅ Sample visualization saved as 'sample_images.png'")
        plt.show()
    
    def plot_class_distribution(self):
        """Plot class distribution histogram"""
        if self.dataset is None:
            print("❌ No dataset loaded.")
            return
        
        if "label" not in self.dataset.column_names:
            print("⚠️  Dataset has no 'label' column.")
            return
        
        info = self.get_dataset_info()
        class_dist = info["class_distribution"]
        
        # Create figure
        fig, ax = plt.subplots(figsize=(10, 6))
        
        classes = list(class_dist.keys())
        counts = list(class_dist.values())
        class_names = [self.CLASS_LABELS[c] for c in classes]
        colors = [self.CLASS_COLORS[c] for c in classes]
        
        # Create bar plot
        bars = ax.bar(class_names, counts, color=colors, edgecolor="black", linewidth=1.5)
        
        # Add value labels on bars
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{count}\n({count/len(self.dataset)*100:.1f}%)',
                   ha='center', va='bottom', fontweight='bold')
        
        ax.set_xlabel("Retinopathy Class", fontsize=12, fontweight="bold")
        ax.set_ylabel("Number of Samples", fontsize=12, fontweight="bold")
        ax.set_title("Diabetic Retinopathy Dataset - Class Distribution", 
                    fontsize=14, fontweight="bold")
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig("class_distribution.png", dpi=100, bbox_inches="tight")
        print("✅ Class distribution saved as 'class_distribution.png'")
        plt.show()
    
    def get_sample_batch(self, batch_size=32):
        """
        Get a batch of samples
        
        Args:
            batch_size (int): Number of samples in batch
        
        Returns:
            Dictionary with images and labels
        """
        if self.dataset is None:
            print("❌ No dataset loaded.")
            return None
        
        indices = np.random.choice(len(self.dataset), batch_size, replace=False)
        batch = {
            "images": [],
            "labels": []
        }
        
        for idx in indices:
            sample = self.dataset[idx]
            batch["images"].append(sample["image"])
            batch["labels"].append(sample["label"])
        
        return batch


def main():
    """Main execution"""
    
    print("🏥 Diabetic Retinopathy Dataset Loader")
    print("="*60)
    
    # Get HF token
    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        print("⚠️  HF_TOKEN not set. Using anonymous access (limited datasets).")
    
    # Initialize loader
    loader = DiablopeDataLoader(hf_token=hf_token, cache_dir="./data")
    
    # Load dataset
    print("\n1️⃣  Loading dataset...")
    dataset = loader.load_dataset(split="train")
    
    if dataset is None:
        print("❌ Failed to load dataset. Check internet connection and HF token.")
        return
    
    # Print info
    print("\n2️⃣  Dataset Information:")
    loader.print_dataset_info()
    
    # Visualize samples
    print("\n3️⃣  Generating sample visualizations...")
    loader.visualize_samples(num_samples=12)
    
    # Plot distribution
    print("\n4️⃣  Plotting class distribution...")
    loader.plot_class_distribution()
    
    print("\n✅ STEP 2 COMPLETED - Dataset loaded and explored!")


if __name__ == "__main__":
    main()
