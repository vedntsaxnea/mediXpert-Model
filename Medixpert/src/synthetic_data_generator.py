"""
Synthetic Diabetic Retinopathy Dataset Generator

This creates a synthetic dataset with generated retinal images
for demonstration and training purposes.
"""

import os
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter
import json
import random
from collections import Counter


class SyntheticRetinalImageGenerator:
    """Generate synthetic retinal images for each class"""
    
    CLASS_LABELS = {
        0: "No DR (No Diabetic Retinopathy)",
        1: "Mild DR",
        2: "Moderate DR",
        3: "Severe DR",
        4: "Proliferative DR"
    }
    
    CLASS_COLORS = {
        0: {"bg": (200, 220, 240), "vessels": (40, 80, 120)},          # Light blue background
        1: {"bg": (220, 230, 210), "vessels": (100, 120, 80), "spots": [(220, 200, 100)]},
        2: {"bg": (240, 220, 200), "vessels": (150, 80, 60), "spots": [(220, 100, 80), (180, 140, 100)]},
        3: {"bg": (220, 180, 180), "vessels": (150, 40, 40), "spots": [(200, 50, 50), (150, 100, 100), (180, 60, 80)]},
        4: {"bg": (200, 150, 150), "vessels": (100, 20, 20), "spots": [(180, 30, 30), (120, 80, 100), (150, 40, 60)], "complex": True}
    }
    
    def __init__(self, img_size=224):
        """Initialize generator"""
        self.img_size = img_size
    
    def generate_vessel_network(self, img, vessels_color, density=0.7):
        """Draw blood vessel network"""
        draw = ImageDraw.Draw(img, 'RGBA')
        
        # Create branching vessel pattern
        num_vessels = int(15 * density)
        for _ in range(num_vessels):
            x_start = random.randint(0, self.img_size)
            y_start = random.randint(0, self.img_size)
            
            # Branch multiple times
            for branch in range(random.randint(3, 6)):
                points = [(x_start, y_start)]
                x, y = x_start, y_start
                
                for step in range(random.randint(20, 50)):
                    angle = random.gauss(0, 0.3)
                    x += int(random.randint(2, 5) * np.cos(angle))
                    y += int(random.randint(2, 5) * np.sin(angle))
                    
                    if 0 <= x < self.img_size and 0 <= y < self.img_size:
                        points.append((int(x), int(y)))
                
                # Draw with varying thickness
                for i in range(len(points)-1):
                    width = random.randint(1, 3)
                    draw.line([points[i], points[i+1]], fill=vessels_color + (180,), width=width)
        
        return img
    
    def generate_damage_spots(self, img, spot_colors, severity=1):
        """Draw hemorrhages and microaneurysms"""
        draw = ImageDraw.Draw(img, 'RGBA')
        
        num_spots = int(10 * severity)
        for _ in range(num_spots):
            x = random.randint(50, self.img_size - 50)
            y = random.randint(50, self.img_size - 50)
            
            color = random.choice(spot_colors)
            size = random.randint(3, int(15 * severity))
            
            # Draw dot
            draw.ellipse([x-size, y-size, x+size, y+size], fill=color + (200,))
    
    def generate_retinal_image(self, class_id):
        """Generate a synthetic retinal image for given class"""
        
        # Create base image with background color
        colors = self.CLASS_COLORS[class_id]
        img = Image.new('RGB', (self.img_size, self.img_size), colors["bg"])
        
        # Draw optical disc (yellow circular structure)
        draw = ImageDraw.Draw(img, 'RGBA')
        disc_x, disc_y = self.img_size // 3, self.img_size // 2
        disc_size = 40
        draw.ellipse(
            [disc_x - disc_size, disc_y - disc_size, disc_x + disc_size, disc_y + disc_size],
            fill=(255, 200, 100, 180)
        )
        
        # Draw macula (darker center)
        macula_x, macula_y = self.img_size // 2 + 30, self.img_size // 2
        draw.ellipse(
            [macula_x - 15, macula_y - 15, macula_x + 15, macula_y + 15],
            fill=(100, 50, 50, 150)
        )
        
        # Draw blood vessels based on severity
        vessel_density = [0.3, 0.4, 0.5, 0.6, 0.7][class_id]
        self.generate_vessel_network(img, colors["vessels"], density=vessel_density)
        
        # Draw damage spots for classes > 0
        if class_id > 0:
            damage_severity = [0, 0.3, 0.6, 0.9, 1.2][class_id]
            self.generate_damage_spots(img, colors.get("spots", [(200, 60, 60)]), severity=damage_severity)
        
        # Add some noise
        img_array = np.array(img, dtype=np.float32)
        noise = np.random.normal(0, 8, img_array.shape)
        img_array = np.clip(img_array + noise, 0, 255)
        img = Image.fromarray(img_array.astype(np.uint8))
        
        # Apply slight blur to simulate real images
        img = img.filter(ImageFilter.GaussianBlur(radius=0.5))
        
        return img


def create_synthetic_dataset(output_dir="./data/synthetic_dr", num_samples_per_class=100, img_size=224):
    """
    Create a complete synthetic dataset
    
    Args:
        output_dir: Directory to save dataset
        num_samples_per_class: Samples per class
        img_size: Image size
    """
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    generator = SyntheticRetinalImageGenerator(img_size=img_size)
    
    print(f"🔧 Creating Synthetic Diabetic Retinopathy Dataset")
    print("=" * 70)
    print(f"Output: {output_path}")
    print(f"Samples per class: {num_samples_per_class}")
    print(f"Image size: {img_size}x{img_size}")
    print("=" * 70)
    
    dataset_metadata = []
    
    # Generate samples for each class
    for class_id in range(5):
        class_dir = output_path / f"class_{class_id}"
        class_dir.mkdir(exist_ok=True)
        
        class_name = SyntheticRetinalImageGenerator.CLASS_LABELS[class_id]
        print(f"\n📸 Generating Class {class_id}: {class_name}")
        print(f"   Output: {class_dir}")
        
        for sample_id in range(num_samples_per_class):
            # Generate image
            img = generator.generate_retinal_image(class_id)
            
            # Save image
            filename = f"retinal_{class_id}_{sample_id:04d}.png"
            filepath = class_dir / filename
            img.save(filepath)
            
            # Add to metadata
            dataset_metadata.append({
                "image_path": str(filepath),
                "image_name": filename,
                "label": class_id,
                "class_name": class_name
            })
            
            if (sample_id + 1) % 20 == 0:
                print(f"   ✓ Generated {sample_id + 1}/{num_samples_per_class} samples")
    
    # Save metadata
    metadata_path = output_path / "metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(dataset_metadata, f, indent=2)
    
    # Save split info
    split_path = output_path / "split_info.json"
    split_info = {
        "train": int(len(dataset_metadata) * 0.7),
        "val": int(len(dataset_metadata) * 0.15),
        "test": len(dataset_metadata) - int(len(dataset_metadata) * 0.7) - int(len(dataset_metadata) * 0.15),
        "total": len(dataset_metadata)
    }
    with open(split_path, 'w') as f:
        json.dump(split_info, f, indent=2)
    
    print("\n" + "=" * 70)
    print("📊 DATASET SUMMARY")
    print("=" * 70)
    print(f"✅ Total samples: {len(dataset_metadata)}")
    print(f"   Train: {split_info['train']} samples")
    print(f"   Val:   {split_info['val']} samples")
    print(f"   Test:  {split_info['test']} samples")
    print(f"\n✅ Class distribution:")
    
    class_dist = Counter([m["label"] for m in dataset_metadata])
    for class_id in range(5):
        count = class_dist[class_id]
        percentage = (count / len(dataset_metadata)) * 100
        class_name = SyntheticRetinalImageGenerator.CLASS_LABELS[class_id]
        print(f"   Class {class_id} ({class_name:30}): {count:4} samples ({percentage:5.1f}%)")
    
    print(f"\n✅ Metadata saved to: {metadata_path}")
    print(f"✅ Split info saved to: {split_path}")
    print("\n" + "=" * 70)
    
    return output_path, dataset_metadata


if __name__ == "__main__":
    create_synthetic_dataset(num_samples_per_class=30)
    print("\n✅ SYNTHETIC DATASET CREATED SUCCESSFULLY!")
