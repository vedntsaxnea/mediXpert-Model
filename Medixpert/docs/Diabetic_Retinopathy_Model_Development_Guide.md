# Diabetic Retinopathy Model Development Guide (End-to-End)

## 1) Project Goal

This project builds a deep learning system that classifies retinal images into five diabetic retinopathy (DR) severity classes:

1. No DR
2. Mild DR
3. Moderate DR
4. Severe DR
5. Proliferative DR

The complete lifecycle includes:
- data preparation (synthetic retinal image generation)
- model training with transfer learning
- hybrid fine-tuning improvements (Step 8)
- model evaluation and comparison (Step 9)
- model export for deployment
- backend API integration for prediction

---

## 2) What Was Built in This Repository

Core pipeline files:
- src/synthetic_data_generator.py
- src/data_loader_local.py
- src/model.py
- src/training_setup.py
- src/train.py
- src/evaluate.py
- src/export_model.py
- notebooks/step8_improvements.ipynb
- notebooks/step9_model_comparison.ipynb

Deployment integration files:
- MediXpert-main/backend/src/routes/predictRetinopathy.py
- MediXpert-main/backend/src/routes/retinopathyRoutes.js

Produced artifacts:
- checkpoints/best_model.pth
- checkpoints/best_model_step8.pth
- exports/dr_model_step8_weights.pth
- exports/dr_model_step8_scripted.pt
- exports/model_metadata.json
- exports/step9_model_comparison_metrics.json
- exports/step9_model_comparison_results.csv

---

## 3) Step-by-Step Development Process

## Step 0: Environment Preparation

1. A Python virtual environment is used in project root.
2. Dependencies are installed from requirements.txt.
3. GPU is automatically used if available; otherwise CPU is used.

Important design detail:
- Device selection follows: cuda if available else cpu.

---

## Step 1: Data Strategy and Dataset Preparation

This project primarily trains on a synthetic dataset located at:
- data/synthetic_dr

### 1.1 Synthetic Data Generator Design

Implemented in src/synthetic_data_generator.py.

The generator creates class-conditioned retinal images with controllable pathology intensity:

1. Creates a retinal-like background per class.
2. Draws optic disc and macula structures.
3. Draws vessel network with class-dependent density.
4. Adds pathology-like spots (microaneurysm/hemorrhage style) for classes greater than 0.
5. Adds gaussian noise and slight blur to mimic real-world image variation.

### 1.2 Class Semantics in Generator

Classes are explicitly mapped as:
- 0: No DR
- 1: Mild DR
- 2: Moderate DR
- 3: Severe DR
- 4: Proliferative DR

### 1.3 Metadata and Split Files

The generator writes:
- metadata.json containing image path, image name, label, class name
- split_info.json containing expected train/val/test counts (70/15/15)

Typical output structure:
- data/synthetic_dr/class_0 ... class_4
- data/synthetic_dr/metadata.json
- data/synthetic_dr/split_info.json

---

## Step 2: Data Loading and Preprocessing

Implemented in src/data_loader_local.py.

### 2.1 Dataset Object

DiablopeDataset:
- reads image from metadata path
- converts to RGB
- applies transform pipeline
- returns image tensor, label, image path, class name

### 2.2 Image Transform Pipelines

Two distinct transform pipelines are used:

Training transforms:
- Resize to 224x224
- RandomHorizontalFlip (p=0.5)
- RandomVerticalFlip (p=0.5)
- RandomRotation (±20 deg)
- ColorJitter (brightness, contrast, saturation, hue)
- RandomAffine translate up to 10%
- ToTensor
- Normalize with ImageNet mean/std

Validation and test transforms:
- Resize to 224x224
- ToTensor
- Normalize with ImageNet mean/std

Normalization constants:
- mean = [0.485, 0.456, 0.406]
- std = [0.229, 0.224, 0.225]

### 2.3 Data Split and DataLoaders

create_dataloaders uses:
- 70% train
- 15% validation
- 15% test

It uses a custom collate function to keep both tensor fields and metadata fields in each batch.

Batch dictionary keys:
- image
- label
- image_path
- class_name

---

## Step 3: Model Architecture and Transfer Learning Design

Implemented in src/model.py.

Supported backbones:
1. ResNet50
2. EfficientNet-B0

### 3.1 Classification Head Replacement

For transfer learning, final classifier layers are replaced to output 5 classes.

ResNet50:
- model.fc replaced with Linear(in_features, 5)

EfficientNet-B0:
- model.classifier[1] replaced with Linear(in_features, 5)

### 3.2 Freeze/Unfreeze Utilities

Training is controlled via:
- freeze_backbone(model, model_name)
- unfreeze_all(model)

This allows staged transfer learning:
- phase 1: train only classifier head
- phase 2: train full network

---

## Step 4: Training Setup

Implemented in src/training_setup.py.

### 4.1 Configuration Object

TrainingConfig encapsulates:
- model_name
- num_classes
- pretrained flag
- freeze_feature_extractor flag
- batch_size
- img_size
- learning_rate
- weight_decay
- scheduler_step_size
- scheduler_gamma
- device

### 4.2 Core Training Components

create_training_components builds:
- model
- criterion = CrossEntropyLoss
- optimizer = Adam(trainable_params, lr, weight_decay)
- scheduler = StepLR(step_size, gamma)

Robust behavior:
- if pretrained-weight download fails, it falls back to pretrained=False.

### 4.3 Metrics Tracking

MetricsTracker computes per epoch:
- loss
- accuracy (weighted overall)
- precision (weighted)
- recall (weighted)

---

## Step 5: Baseline Training Pipeline

Implemented in src/train.py.

### 5.1 ModelTrainer Responsibilities

ModelTrainer provides:
- train_epoch
- validate_epoch
- checkpoint saving
- early stopping
- history tracking
- training curve plotting

### 5.2 Baseline Hyperparameters Used in Script

Default script settings include:
- model: resnet50
- batch_size: 8
- image_size: 224
- initial learning rate: 1e-3
- scheduler: StepLR(step_size=5, gamma=0.1)
- epochs: 15
- early_stopping_patience: 5

### 5.3 Checkpointing Logic

Best checkpoint condition:
- save when validation accuracy improves.

Saved file:
- checkpoints/best_model.pth

---

## Step 6: Step 8 Hybrid Fine-Tuning Improvements

Implemented in notebooks/step8_improvements.ipynb.

This is the advanced training strategy and is central to your final model quality.

### 6.1 Why Step 8 Exists

Goal:
- improve convergence stability
- improve severe-class handling
- keep test accuracy above 90%

### 6.2 Reproducibility Controls

The notebook sets random seeds for:
- Python random
- NumPy
- Torch

### 6.3 Loss Function Improvement

Criterion used in Step 8:
- CrossEntropyLoss with class weights and label smoothing

Class weights in notebook:
- [1.0, 1.0, 1.0, 1.6, 1.0]

Interpretation:
- class index 3 (Severe DR) is emphasized.

Label smoothing:
- 0.03

### 6.4 Two-Phase Hybrid Training Strategy

Phase 1 (feature extractor frozen):
- freeze backbone
- train classifier head only
- optimizer: Adam over trainable parameters
- lr: 1e-3
- weight_decay: 1e-4
- scheduler: StepLR(step_size=4, gamma=0.4)
- epochs: 8

Phase 2 (full fine-tuning):
- unfreeze all layers
- optimizer: Adam over all parameters
- lr: 1.2e-4
- weight_decay: 1e-4
- scheduler: StepLR(step_size=5, gamma=0.5)
- epochs: 12

Total planned epochs:
- 20

### 6.5 Best-Model Selection

During both phases:
- if current val_acc > best_val_acc, store full model state as best state.

After training:
- best state is restored
- saved as checkpoints/best_model_step8.pth

Saved checkpoint payload includes:
- model_state
- best_val_acc
- best_epoch

### 6.6 Training Monitoring in Notebook

Tracked each epoch:
- train_loss
- val_loss
- train_acc
- val_acc
- train_f1
- val_f1

Visualization generated:
- accuracy curve with 90% target line
- loss curve

---

## Step 7: Evaluation Pipeline

Implemented in src/evaluate.py and notebook evaluation cells.

### 7.1 Evaluation Outputs

Evaluation computes:
- accuracy
- weighted precision
- weighted recall
- weighted F1
- confusion matrix (raw + normalized)
- per-class metrics via classification report
- confidence distribution

### 7.2 Severe DR Focus Check

Notebook also performs explicit Severe DR accuracy check by filtering class index 3 samples.

This is important because clinically severe cases are high-priority predictions.

---

## Step 8: Step 9 Model Comparison

Result artifacts:
- exports/step9_model_comparison_metrics.json
- exports/step9_model_comparison_results.csv

Compared models:
1. efficientnet_b0
2. resnet50

Recorded results in your artifacts:
- best_val_acc: 1.0 for both
- test_acc: 1.0 for both
- weighted precision/recall/F1: 1.0 for both

Technical interpretation:
- on this synthetic dataset, both backbones reached perfect metrics.
- this can happen when data is clean and synthetic.

Practical caution:
- real-world retinal datasets usually have domain shift and noise.
- external validation is still necessary before clinical claims.

---

## Step 9: Model Export for Deployment

Implemented in src/export_model.py.

### 9.1 Export Inputs

Input checkpoint:
- checkpoints/best_model_step8.pth

### 9.2 Exported Files

The export process creates:
- exports/dr_model_step8_weights.pth (PyTorch state_dict)
- exports/dr_model_step8_scripted.pt (TorchScript traced model)
- exports/model_metadata.json
- exports/dr_model_step8_bundle.zip

### 9.3 Metadata Captured

Metadata includes:
- model name
- class names
- input shape [1, 3, 224, 224]
- normalization statistics
- source checkpoint path
- exported filenames

This is critical for consistent inference across environments.

---

## Step 10: Backend Inference Integration

Implemented in:
- MediXpert-main/backend/src/routes/retinopathyRoutes.js
- MediXpert-main/backend/src/routes/predictRetinopathy.py

### 10.1 Inference Request Flow

1. Client sends imageDataUrl (base64).
2. Backend route decodes and writes temporary image file.
3. Backend calls Python predictor process with:
   - --image path
   - --model exports/dr_model_step8_scripted.pt
4. Python predictor:
   - loads TorchScript model on CPU
   - applies resize-with-padding to 224x224
   - normalizes with ImageNet mean/std
   - runs softmax
   - returns JSON prediction and class probabilities
5. Node route returns prediction payload to client and deletes temp files.

### 10.2 Predictor Output Schema

predictRetinopathy.py returns:
- predictedIndex
- predictedClass
- confidence (percentage)
- probabilities (per class percentage)
- classNames
- inputShape

---

## 4) Reproducibility and Engineering Choices

Positive practices implemented:
- transfer learning instead of scratch training
- staged freeze/unfreeze training
- class-weighted loss for severe-class emphasis
- label smoothing to reduce overconfidence
- explicit checkpointing of best validation model
- exported TorchScript for portable runtime
- separated train/val/test transform pipelines

Known limitations in current workflow:
- data split is random at loader-time unless seed is controlled before split
- synthetic data can overestimate real-world performance
- no external clinical dataset validation shown in current repository artifacts

---

## 5) Full Re-Execution Recipe

From project root, the end-to-end execution order is:

1. Generate synthetic dataset (if needed)
   - run src/synthetic_data_generator.py

2. Validate data loading and transforms
   - run src/data_loader_local.py

3. Baseline training
   - run src/train.py

4. Improved hybrid fine-tuning
   - run notebooks/step8_improvements.ipynb end-to-end

5. Evaluate model quality
   - run src/evaluate.py and notebook evaluation cells

6. Compare model backbones
   - run notebooks/step9_model_comparison.ipynb

7. Export deployment model
   - run src/export_model.py

8. Start backend and call prediction route
   - use MediXpert-main/backend with retinopathy route enabled

---

## 6) Why This Development Plan Works

The model development process is structured to progressively reduce risk:

1. Synthetic data generation ensures controlled, balanced five-class training data.
2. Pretrained CNN backbones reduce data demand and training instability.
3. Head-first training protects pretrained visual features in early epochs.
4. Full-network fine-tuning then adapts deeper features to retinal patterns.
5. Class weighting directly addresses clinically important severe-class behavior.
6. Continuous validation and best-checkpoint restore avoid overfitting drift.
7. Export + metadata keep inference preprocessing consistent with training.
8. Python predictor plus Node route creates production-friendly integration.

---

## 7) Suggested Next Technical Improvements

1. Add stratified deterministic splitting using saved index files.
2. Add external test set evaluation on real retinal images.
3. Add calibration checks (ECE, reliability plots) for confidence trust.
4. Add Grad-CAM explainability for lesion-focused inspection.
5. Add test-time augmentation and model ensembling for robustness.
6. Add CI checks for inference contract and metadata consistency.

---

## 8) Final Summary

Your diabetic retinopathy model was prepared and developed through a clear staged pipeline:
- synthetic retinal dataset generation
- robust preprocessing and augmentation
- transfer learning with ResNet50/EfficientNet-B0
- baseline training plus advanced Step 8 hybrid fine-tuning
- targeted severe-class weighting and label smoothing
- detailed evaluation and model comparison
- TorchScript export with metadata
- backend API integration for practical inference

This creates a complete ML-to-deployment workflow that is technically strong for a project setting and ready to be extended toward real-world validation.
