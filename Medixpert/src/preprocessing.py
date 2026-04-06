"""
Data Preprocessing Module for Diabetic Retinopathy Detection

This module provides:
- Advanced image preprocessing pipeline
- Data augmentation strategies
- Before/after visualization
- Preprocessing utilities and statistics
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from typing import Tuple, List, Dict
from PIL import Image

import torch
import torchvision.transforms as transforms
from torchvision.transforms import functional as TF


class RetinalImagePreprocessor:
    """
    Advanced preprocessing for retinal images
    
    Includes:
    - Resizing with aspect ratio preservation
    - Normalization (ImageNet statistics)
    - Data augmentation
    - Statistics computation
    """
    
    # ImageNet normalization
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]
    
    # Standard image size for models
    DEFAULT_SIZE = 224
    
    CLASS_LABELS = {
        0: "No DR", 1: "Mild", 2: "Moderate", 3: "Severe", 4: "Proliferative"
    }
    
    def __init__(self, img_size=224):
        """Initialize preprocessor"""
        self.img_size = img_size
        self.stats = {
            'original_sizes': [],
            'pixel_means': [],
            'pixel_stds': []
        }
    
    @staticmethod
    def resize_with_padding(image, size=224, fill_color=(128, 128, 128)):
        """
        Resize image maintaining aspect ratio with padding
        
        Args:
            image: PIL Image
            size: Target size (square)
            fill_color: Padding color (RGB tuple)
        
        Returns:
            PIL Image with square size
        """
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Get original size
        w, h = image.size
        
        # Calculate scaling factor
        scale = min(size / w, size / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        # Resize
        image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
        
        # Create new image with padding
        new_image = Image.new('RGB', (size, size), fill_color)
        offset_x = (size - new_w) // 2
        offset_y = (size - new_h) // 2
        new_image.paste(image, (offset_x, offset_y))
        
        return new_image
    
    @staticmethod
    def get_basic_transforms(img_size=224):
        """
        Get basic transforms (resize + normalize)
        Used for inference and validation
        
        Args:
            img_size: Target image size
        
        Returns:
            Transform pipeline
        """
        return transforms.Compose([
            transforms.Lambda(lambda x: RetinalImagePreprocessor.resize_with_padding(x, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=RetinalImagePreprocessor.IMAGENET_MEAN,
                std=RetinalImagePreprocessor.IMAGENET_STD
            )
        ])
    
    @staticmethod
    def get_augmentation_transforms(img_size=224):
        """
        Get augmentation transforms for training
        
        Includes:
        - Resize with padding
        - Random horizontal flip (50%)
        - Random vertical flip (50%) - realistic for retinal images
        - Random rotation (±20°)
        - Random color jitter
        - Random affine transform (translation)
        - Random Gaussian blur
        - Normalization
        
        Args:
            img_size: Target image size
        
        Returns:
            Transform pipeline with augmentation
        """
        return transforms.Compose([
            # 1. Resize maintaining aspect ratio
            transforms.Lambda(lambda x: RetinalImagePreprocessor.resize_with_padding(x, img_size)),
            
            # 2. Flip transforms (realistic for medical images)
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            
            # 3. Rotation (±20 degrees is realistic)
            transforms.RandomRotation(degrees=20),
            
            # 4. Color jitter (brightness, contrast, saturation, hue)
            transforms.ColorJitter(
                brightness=0.2,      # ±20% brightness
                contrast=0.2,        # ±20% contrast
                saturation=0.2,      # ±20% saturation
                hue=0.1              # ±10% hue
            ),
            
            # 5. Random affine (translation)
            transforms.RandomAffine(
                degrees=0,
                translate=(0.1, 0.1)  # ±10% translation
            ),
            
            # 6. Random blur (simulate motion blur or slight focus variation)
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
            
            # 7. Convert to tensor
            transforms.ToTensor(),
            
            # 8. Normalize using ImageNet statistics
            transforms.Normalize(
                mean=RetinalImagePreprocessor.IMAGENET_MEAN,
                std=RetinalImagePreprocessor.IMAGENET_STD
            )
        ])
    
    def analyze_image(self, image_path):
        """
        Analyze single image statistics
        
        Args:
            image_path: Path to image
        
        Returns:
            Dictionary with image stats
        """
        image = Image.open(image_path).convert('RGB')
        img_array = np.array(image, dtype=np.float32) / 255.0
        
        stats = {
            'path': str(image_path),
            'size': image.size,
            'mean': img_array.mean(axis=(0, 1)),
            'std': img_array.std(axis=(0, 1)),
            'min': img_array.min(),
            'max': img_array.max()
        }
        
        self.stats['original_sizes'].append(image.size)
        self.stats['pixel_means'].append(stats['mean'])
        self.stats['pixel_stds'].append(stats['std'])
        
        return stats
    
    def get_dataset_statistics(self, image_paths):
        """
        Compute statistics for dataset
        
        Args:
            image_paths: List of image paths
        
        Returns:
            Dictionary with dataset statistics
        """
        print(f"📊 Computing statistics for {len(image_paths)} images...")
        
        stats_list = []
        for i, path in enumerate(image_paths):
            try:
                stats = self.analyze_image(path)
                stats_list.append(stats)
                if (i + 1) % 20 == 0:
                    print(f"   ✓ Analyzed {i + 1}/{len(image_paths)} images")
            except Exception as e:
                print(f"   ⚠️  Error analyzing {path}: {e}")
        
        # Aggregate statistics
        if stats_list:
            means = np.array([s['mean'] for s in stats_list])
            stds = np.array([s['std'] for s in stats_list])
            
            dataset_stats = {
                'num_images': len(stats_list),
                'mean_per_channel': means.mean(axis=0),
                'std_per_channel': stds.mean(axis=0),
                'sizes': [s['size'] for s in stats_list]
            }
        else:
            dataset_stats = None
        
        return dataset_stats, stats_list
    
    @staticmethod
    def visualize_augmentation(image_path, num_augmentations=8, figsize=(14, 10)):
        """
        Visualize original image and augmented versions side-by-side
        
        Args:
            image_path: Path to image
            num_augmentations: Number of augmented versions to show
            figsize: Figure size
        """
        # Load original image
        original_image = Image.open(image_path).convert('RGB')
        
        # Get transforms
        basic_transform = RetinalImagePreprocessor.get_basic_transforms(img_size=224)
        aug_transform = RetinalImagePreprocessor.get_augmentation_transforms(img_size=224)
        
        # Create figure with 3 rows and 3 columns
        cols = 3
        rows = 3
        fig, axes = plt.subplots(rows, cols, figsize=figsize)
        axes = axes.flatten()
        
        # Original image
        axes[0].imshow(original_image)
        axes[0].set_title("Original Image", fontweight='bold', fontsize=12)
        axes[0].axis('off')
        
        # Basic preprocessing (no augmentation)
        axes[1].imshow(original_image)
        axes[1].set_title("Original (will be resized in pipeline)", fontweight='bold', fontsize=10)
        axes[1].axis('off')
        
        # Augmented versions (remaining 7 slots)
        for idx in range(min(num_augmentations, 7)):
            ax = axes[idx + 2]
            
            # Apply augmentation multiple times
            augmented = aug_transform(original_image)
            augmented_vis = RetinalImagePreprocessor.denormalize(augmented)
            
            ax.imshow(augmented_vis)
            ax.set_title(f"Augmented v{idx+1}", fontweight='bold', fontsize=11)
            ax.axis('off')
        
        plt.suptitle("Data Augmentation Visualization - Training Transforms Applied", 
                     fontsize=14, fontweight='bold', y=0.995)
        
        plt.tight_layout()
        plt.savefig("augmentation_visualization.png", dpi=100, bbox_inches='tight')
        print("✅ Augmentation visualization saved as 'augmentation_visualization.png'")
        plt.show()
    
    @staticmethod
    def denormalize(image_tensor):
        """
        Denormalize tensor back to [0, 1] range for visualization
        
        Args:
            image_tensor: Normalized torch tensor (C, H, W)
        
        Returns:
            Numpy array (H, W, C) in [0, 1] range
        """
        mean = torch.tensor(RetinalImagePreprocessor.IMAGENET_MEAN).reshape(3, 1, 1)
        std = torch.tensor(RetinalImagePreprocessor.IMAGENET_STD).reshape(3, 1, 1)
        
        image_denorm = image_tensor * std + mean
        image_denorm = torch.clamp(image_denorm, 0, 1)
        image_np = image_denorm.permute(1, 2, 0).numpy()
        
        return image_np
    
    @staticmethod
    def compare_transforms(image_path, figsize=(16, 6)):
        """
        Compare different augmentation strategies
        
        Args:
            image_path: Path to image
            figsize: Figure size
        """
        image = Image.open(image_path).convert('RGB')
        
        # Different augmentation strategies
        transforms_dict = {
            'Original': transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor()
            ]),
            'Basic (No Aug)': RetinalImagePreprocessor.get_basic_transforms(224),
            'With Flips': transforms.Compose([
                transforms.Lambda(lambda x: RetinalImagePreprocessor.resize_with_padding(x, 224)),
                transforms.RandomHorizontalFlip(p=1.0),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(
                    RetinalImagePreprocessor.IMAGENET_MEAN,
                    RetinalImagePreprocessor.IMAGENET_STD
                )
            ]),
            'With Rotation': transforms.Compose([
                transforms.Lambda(lambda x: RetinalImagePreprocessor.resize_with_padding(x, 224)),
                transforms.RandomRotation(degrees=20),
                transforms.ToTensor(),
                transforms.Normalize(
                    RetinalImagePreprocessor.IMAGENET_MEAN,
                    RetinalImagePreprocessor.IMAGENET_STD
                )
            ]),
            'With ColorJitter': transforms.Compose([
                transforms.Lambda(lambda x: RetinalImagePreprocessor.resize_with_padding(x, 224)),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.ToTensor(),
                transforms.Normalize(
                    RetinalImagePreprocessor.IMAGENET_MEAN,
                    RetinalImagePreprocessor.IMAGENET_STD
                )
            ]),
            'Full Augmentation': RetinalImagePreprocessor.get_augmentation_transforms(224)
        }
        
        # Create figure
        fig, axes = plt.subplots(1, len(transforms_dict), figsize=figsize)
        
        for idx, (title, transform) in enumerate(transforms_dict.items()):
            ax = axes[idx]
            
            # Apply transform
            if title == 'Original':
                img_vis = np.array(image)
            else:
                transformed = transform(image)
                if 'No Aug' in title or ('With' in title and 'ColorJitter' not in title):
                    if transformed.shape[0] == 3:  # Already denormalized
                        img_vis = transformed.permute(1, 2, 0).numpy()
                    else:
                        img_vis = np.array(image)
                else:
                    img_vis = RetinalImagePreprocessor.denormalize(transformed)
            
            ax.imshow(img_vis if isinstance(img_vis, np.ndarray) else np.array(image))
            ax.set_title(title, fontweight='bold', fontsize=11)
            ax.axis('off')
        
        plt.suptitle("Comparison of Different Preprocessing Strategies", 
                     fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig("preprocessing_comparison.png", dpi=100, bbox_inches='tight')
        print("✅ Preprocessing comparison saved as 'preprocessing_comparison.png'")
        plt.show()


def main():
    """Main execution for STEP 3"""
    
    print("\n" + "="*80)
    print("🔧 STEP 3: DATA PREPROCESSING - DIABETIC RETINOPATHY DETECTION")
    print("="*80)
    
    preprocessor = RetinalImagePreprocessor(img_size=224)
    
    # Step 1: Load sample images
    print("\n1️⃣  Loading sample images from dataset...")
    data_dir = Path("./data/synthetic_dr")
    image_paths = list(data_dir.glob("class_*/retinal_*.png"))
    
    if not image_paths:
        print("❌ No images found. Please generate dataset first.")
        return
    
    print(f"✅ Found {len(image_paths)} images")
    
    # Step 2: Compute dataset statistics
    print("\n2️⃣  Computing dataset statistics...")
    dataset_stats, image_stats = preprocessor.get_dataset_statistics(image_paths[:50])
    
    if dataset_stats:
        print(f"\n📊 Dataset Statistics (first 50 images):")
        print(f"   Total images: {dataset_stats['num_images']}")
        print(f"   Mean per channel (RGB): {dataset_stats['mean_per_channel']}")
        print(f"   Std per channel (RGB): {dataset_stats['std_per_channel']}")
        print(f"   Common sizes: {set(dataset_stats['sizes'])}")
    
    # Step 3: Show preprocessing pipeline
    print("\n3️⃣  Preprocessing Transforms Overview:")
    print("\n   📋 VALIDATION/TEST TRANSFORMS (No Augmentation):")
    print("      - Resize with padding to 224x224")
    print("      - Convert to tensor")
    print("      - Normalize (ImageNet: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])")
    
    print("\n   📋 TRAINING TRANSFORMS (With Augmentation):")
    print("      - Resize with padding to 224x224")
    print("      - Random horizontal flip (50%)")
    print("      - Random vertical flip (50%)")
    print("      - Random rotation (±20°)")
    print("      - Random color jitter (brightness, contrast, saturation, hue)")
    print("      - Random affine transform (±10% translation)")
    print("      - Random Gaussian blur")
    print("      - Convert to tensor")
    print("      - Normalize (ImageNet)")
    
    # Step 4: Visualize augmentation for a sample image
    print("\n4️⃣  Visualizing augmentation effects...")
    sample_image = image_paths[0]
    print(f"   Using image: {sample_image}")
    RetinalImagePreprocessor.visualize_augmentation(sample_image, num_augmentations=8)
    
    # Step 5: Compare different augmentation strategies
    print("\n5️⃣  Comparing preprocessing strategies...")
    RetinalImagePreprocessor.compare_transforms(sample_image)
    
    # Step 6: Show preprocessing info
    print("\n6️⃣  Preprocessing Configuration:")
    print(f"   Target size: 224x224 (ResNet50/EfficientNet standard)")
    print(f"   Aspect ratio: Maintained with padding")
    print(f"   Normalization: ImageNet statistics")
    print(f"   Augmentation probability: 50-100% (context-dependent)")
    print(f"   Training mode: Full augmentation pipeline")
    print(f"   Validation/Test mode: No augmentation")
    
    print("\n" + "="*80)
    print("✅ STEP 3 COMPLETED - Data Preprocessing Ready!")
    print("="*80)
    print("\n📊 Next: STEP 4 will use these preprocessing pipelines for model training")
    print("   - Transforms integrated into DataLoader")
    print("   - Training set gets augmentation for better generalization")
    print("   - Validation/test sets get only normalization")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
