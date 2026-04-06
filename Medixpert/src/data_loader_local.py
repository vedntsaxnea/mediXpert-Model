"""
Data Loader for Diabetic Retinopathy Detection Dataset

This module handles:
- Loading synthetic dataset from local files
- Exploring dataset structure
- Visualizing sample images
- Analyzing class distribution
"""

import os
import sys
from pathlib import Path
import json
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torch
import torchvision.transforms as transforms


class DiablopeDataset(Dataset):
    """PyTorch Dataset for Diabetic Retinopathy"""
    
    CLASS_LABELS = {
        0: "No DR",
        1: "Mild",
        2: "Moderate",
        3: "Severe",
        4: "Proliferative"
    }
    
    def __init__(self, metadata_list: List[Dict], transform=None):
        """
        Initialize dataset
        
        Args:
            metadata_list: List of metadata dictionaries with 'image_path' and 'label'
            transform: Optional image transforms
        """
        self.metadata = metadata_list
        self.transform = transform
    
    def __len__(self):
        return len(self.metadata)
    
    def __getitem__(self, idx):
        """Get a single sample"""
        sample = self.metadata[idx]
        
        # Load image
        image = Image.open(sample['image_path']).convert('RGB')
        
        # Apply transforms if any
        if self.transform:
            image = self.transform(image)
        else:
            # Default: Convert to tensor without augmentation
            image = transforms.ToTensor()(image)
        
        label = torch.LongTensor([sample['label']])[0]
        
        return {
            'image': image,
            'label': label,
            'image_path': sample['image_path'],
            'class_name': self.CLASS_LABELS[sample['label']]
        }


class LocalDiablopeDataLoader:
    """
    Data loader for local Diabetic Retinopathy dataset
    """
    
    CLASS_LABELS = {
        0: "No DR",
        1: "Mild",
        2: "Moderate",
        3: "Severe",
        4: "Proliferative"
    }
    
    CLASS_COLORS = {
        0: "#00AA00",  # Green
        1: "#FFFF00",  # Yellow
        2: "#FFA500",  # Orange
        3: "#FF6600",  # Red-Orange
        4: "#FF0000"   # Red
    }
    
    # ImageNet normalization statistics
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]
    
    def __init__(self, dataset_path="./data/synthetic_dr"):
        """
        Initialize data loader
        
        Args:
            dataset_path: Path to dataset directory
        """
        self.dataset_path = Path(dataset_path)
        self.metadata = None
        self.split_info = None
        self.dataset = None
    
    @staticmethod
    def get_train_transforms(img_size=224):
        """
        Get training data augmentation transforms (with augmentation)
        
        Args:
            img_size: Image size (default 224 for ResNet/EfficientNet)
        
        Returns:
            torchvision.transforms.Compose object
        """
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),  # 50% chance
            transforms.RandomVerticalFlip(p=0.5),    # 50% chance (realistic for retinal images)
            transforms.RandomRotation(degrees=20),   # ±20 degree rotation
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.1
            ),
            transforms.RandomAffine(
                degrees=0,
                translate=(0.1, 0.1)
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=LocalDiablopeDataLoader.IMAGENET_MEAN,
                std=LocalDiablopeDataLoader.IMAGENET_STD
            )
        ])
    
    @staticmethod
    def get_val_transforms(img_size=224):
        """
        Get validation/test data transforms (no augmentation)
        
        Args:
            img_size: Image size (default 224 for ResNet/EfficientNet)
        
        Returns:
            torchvision.transforms.Compose object
        """
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=LocalDiablopeDataLoader.IMAGENET_MEAN,
                std=LocalDiablopeDataLoader.IMAGENET_STD
            )
        ])
    
    def load_dataset(self) -> List[Dict]:
        """
        Load dataset metadata
        
        Returns:
            List of metadata dictionaries
        """
        metadata_file = self.dataset_path / "metadata.json"
        
        if not metadata_file.exists():
            print(f"❌ Metadata file not found: {metadata_file}")
            return None
        
        try:
            with open(metadata_file, 'r') as f:
                self.metadata = json.load(f)
            
            print(f"✅ Loaded {len(self.metadata)} samples from {metadata_file}")
            return self.metadata
            
        except Exception as e:
            print(f"❌ Error loading metadata: {e}")
            return None
    
    def load_split_info(self) -> Dict:
        """Load dataset split information"""
        split_file = self.dataset_path / "split_info.json"
        
        if split_file.exists():
            with open(split_file, 'r') as f:
                self.split_info = json.load(f)
        
        return self.split_info
    
    def get_dataset_info(self) -> Dict:
        """
        Get comprehensive dataset information
        
        Returns:
            Dictionary with dataset statistics
        """
        if self.metadata is None:
            self.load_dataset()
        
        if self.metadata is None:
            return None
        
        labels = [m['label'] for m in self.metadata]
        class_dist = Counter(labels)
        
        info = {
            "num_samples": len(self.metadata),
            "num_classes": len(set(labels)),
            "class_distribution": dict(sorted(class_dist.items())),
            "class_names": {k: self.CLASS_LABELS[k] for k in class_dist.keys()},
            "dataset_path": str(self.dataset_path),
            "split_info": self.load_split_info()
        }
        
        return info
    
    def print_dataset_info(self):
        """Print formatted dataset information"""
        if self.metadata is None:
            self.load_dataset()
        
        info = self.get_dataset_info()
        
        print("\n" + "="*70)
        print("📊 DIABETIC RETINOPATHY DATASET INFORMATION")
        print("="*70)
        print(f"\n📁 Dataset Path: {info['dataset_path']}")
        print(f"📈 Total Samples: {info['num_samples']}")
        print(f"🏷️  Total Classes: {info['num_classes']}")
        
        if info['split_info']:
            print(f"\n📋 DATASET SPLIT:")
            print(f"   Train: {info['split_info'].get('train', 'N/A')} samples")
            print(f"   Val:   {info['split_info'].get('val', 'N/A')} samples")
            print(f"   Test:  {info['split_info'].get('test', 'N/A')} samples")
        
        print(f"\n📊 CLASS DISTRIBUTION:")
        print("-" * 70)
        for class_id in sorted(info["class_distribution"].keys()):
            count = info["class_distribution"][class_id]
            class_name = self.CLASS_LABELS.get(class_id, f"Class {class_id}")
            percentage = (count / info['num_samples']) * 100
            bar_length = int(percentage / 2)
            bar = "█" * bar_length
            print(f"  {class_id}: {class_name:20} | {count:3} | {percentage:5.1f}% | {bar}")
        print("-" * 70)
        
        print(f"\n📷 SAMPLE IMAGE:")
        sample = self.metadata[0]
        print(f"   Path: {sample['image_path']}")
        print(f"   Label: {self.CLASS_LABELS[sample['label']]}")
        print(f"   Size: 224x224 (assumed)")
        
        print("\n" + "="*70 + "\n")
    
    def visualize_samples(self, num_samples=12, figsize=(15, 10)):
        """
        Visualize sample images from dataset
        
        Args:
            num_samples (int): Number of samples to visualize
            figsize (tuple): Figure size (width, height)
        """
        if self.metadata is None:
            self.load_dataset()
        
        num_samples = min(num_samples, len(self.metadata))
        
        # Create subplot grid
        cols = 3
        rows = (num_samples + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=figsize)
        axes = axes.flatten()
        
        print(f"🖼️  Visualizing {num_samples} random samples...")
        
        # Create a stratified sample (one from each class if possible)
        indices = []
        for class_id in range(5):
            class_samples = [i for i, m in enumerate(self.metadata) if m['label'] == class_id]
            if class_samples:
                indices.append(np.random.choice(class_samples))
        
        # Add random samples
        remaining = num_samples - len(indices)
        if remaining > 0:
            remaining_indices = [i for i in range(len(self.metadata)) if i not in indices]
            indices.extend(np.random.choice(remaining_indices, min(remaining, len(remaining_indices)), replace=False))
        
        for plot_idx, sample_idx in enumerate(indices[:num_samples]):
            ax = axes[plot_idx]
            sample = self.metadata[sample_idx]
            
            try:
                # Load and display image
                image = Image.open(sample['image_path'])
                ax.imshow(image)
                
                # Add title with label
                label = sample['label']
                class_name = self.CLASS_LABELS.get(label, f"Class {label}")
                color = self.CLASS_COLORS.get(label, "#000000")
                ax.set_title(f"{class_name}\n(Class {label})", 
                           color=color, fontweight="bold", fontsize=10)
            except Exception as e:
                ax.text(0.5, 0.5, f"Error loading\n{str(e)[:20]}", 
                       ha='center', va='center', transform=ax.transAxes)
            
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
        if self.metadata is None:
            self.load_dataset()
        
        info = self.get_dataset_info()
        class_dist = info["class_distribution"]
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 6))
        
        classes = sorted(list(class_dist.keys()))
        counts = [class_dist[c] for c in classes]
        class_names = [self.CLASS_LABELS[c] for c in classes]
        colors = [self.CLASS_COLORS[c] for c in classes]
        
        # Create bar plot
        bars = ax.bar(class_names, counts, color=colors, edgecolor="black", linewidth=2, alpha=0.8)
        
        # Add value labels on bars
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            percentage = (count / len(self.metadata)) * 100
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{count}\n({percentage:.1f}%)',
                   ha='center', va='bottom', fontweight='bold', fontsize=11)
        
        ax.set_xlabel("Diabetic Retinopathy Class", fontsize=13, fontweight="bold")
        ax.set_ylabel("Number of Samples", fontsize=13, fontweight="bold")
        ax.set_title("Diabetic Retinopathy Dataset - Class Distribution", 
                    fontsize=14, fontweight="bold", pad=20)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.set_ylim(0, max(counts) * 1.15)
        
        plt.tight_layout()
        plt.savefig("class_distribution.png", dpi=100, bbox_inches="tight")
        print("✅ Class distribution saved as 'class_distribution.png'")
        plt.show()
    
    def create_dataloaders(self, batch_size=32, num_workers=0, shuffle=True, train_fraction=0.7, img_size=224):
        """
        Create PyTorch DataLoaders for train/val/test with proper transforms
        
        Args:
            batch_size: Batch size
            num_workers: Number of workers
            shuffle: Whether to shuffle
            train_fraction: Fraction for training set
            img_size: Image size (default 224 for ResNet/EfficientNet)
        
        Returns:
            Dictionary with train/val/test DataLoaders
        """
        if self.metadata is None:
            self.load_dataset()
        
        # Get transforms
        train_transform = self.get_train_transforms(img_size=img_size)
        val_transform = self.get_val_transforms(img_size=img_size)
        
        # Split dataset
        indices = list(range(len(self.metadata)))
        if shuffle:
            np.random.shuffle(indices)
        
        train_size = int(len(indices) * train_fraction)
        val_size = int(len(indices) * 0.15)
        
        train_indices = indices[:train_size]
        val_indices = indices[train_size:train_size+val_size]
        test_indices = indices[train_size+val_size:]
        
        train_metadata = [self.metadata[i] for i in train_indices]
        val_metadata = [self.metadata[i] for i in val_indices]
        test_metadata = [self.metadata[i] for i in test_indices]
        
        # Create datasets with proper transforms
        train_dataset = DiablopeDataset(train_metadata, transform=train_transform)
        val_dataset = DiablopeDataset(val_metadata, transform=val_transform)
        test_dataset = DiablopeDataset(test_metadata, transform=val_transform)
        
        # Custom collate function to handle mixed types (tensors + strings)
        def collate_fn(batch):
            """Custom collation to handle images, labels, and metadata"""
            images = torch.stack([item['image'] for item in batch])
            labels = torch.stack([item['label'] for item in batch])
            image_paths = [item['image_path'] for item in batch]
            class_names = [item['class_name'] for item in batch]
            
            return {
                'image': images,
                'label': labels,
                'image_path': image_paths,
                'class_name': class_names
            }
        
        # Create dataloaders with custom collate function
        loaders = {
            'train': DataLoader(
                train_dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers,
                collate_fn=collate_fn
            ),
            'val': DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                collate_fn=collate_fn
            ),
            'test': DataLoader(
                test_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                collate_fn=collate_fn
            )
        }
        
        print(f"✅ Created DataLoaders with proper transforms:")
        print(f"   Train: {len(train_indices)} samples (with augmentation)")
        print(f"   Val:   {len(val_indices)} samples (no augmentation)")
        print(f"   Test:  {len(test_indices)} samples (no augmentation)")
        print(f"\n📊 Transform Statistics:")
        print(f"   Image size: {img_size}x{img_size}")
        print(f"   Normalization: ImageNet (mean={self.IMAGENET_MEAN}, std={self.IMAGENET_STD})")
        print(f"   Train augmentations: Flip, Rotation, ColorJitter, Affine")
        
        return loaders


def main():
    """Main execution"""
    
    print("🏥 Diabetic Retinopathy Dataset Loader - Local Version (FIXED)")
    print("="*70)
    
    # Initialize loader
    loader = LocalDiablopeDataLoader(dataset_path="./data/synthetic_dr")
    
    # Load dataset
    print("\n1️⃣  Loading dataset...")
    dataset = loader.load_dataset()
    
    if dataset is None:
        print("❌ Failed to load dataset.")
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
    
    # Create dataloaders with FIXED transforms
    print("\n5️⃣  Creating PyTorch DataLoaders with proper transforms...")
    loaders = loader.create_dataloaders(batch_size=8, img_size=224)
    
    # Test batch
    print("\n6️⃣  Testing DataLoader with ImageNet normalization...")
    batch = next(iter(loaders['train']))
    print(f"   Batch shape: {batch['image'].shape}")
    print(f"   Batch labels: {batch['label']}")
    print(f"   Label names: {batch['class_name']}")
    print(f"\n   Image statistics (after normalization):")
    print(f"   - Min: {batch['image'].min():.4f}")
    print(f"   - Max: {batch['image'].max():.4f}")
    print(f"   - Mean: {batch['image'].mean():.4f}")
    print(f"   - Std: {batch['image'].std():.4f}")
    
    # Test val batch (should have no augmentation)
    print(f"\n7️⃣  Testing Validation DataLoader (no augmentation)...")
    val_batch = next(iter(loaders['val']))
    print(f"   Val batch shape: {val_batch['image'].shape}")
    print(f"   Val batch labels: {val_batch['label']}")
    
    print("\n✅ STEP 2 COMPLETED - Dataset loaded with ALL FIXES applied!")
    print("\n📋 FIXES APPLIED:")
    print("   ✅ Issue #1: ImageNet normalization (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])")
    print("   ✅ Issue #2: Data augmentation pipeline (flip, rotation, colorjitter, affine)")
    print("   ✅ Issue #3: Float coordinates converted to integers in synthetic generator")
    print("   ✅ Issue #4: Proper batch collation with custom collate_fn")
    print("   ✅ Issue #5: Efficient tensor conversion using torchvision.transforms")


if __name__ == "__main__":
    main()
