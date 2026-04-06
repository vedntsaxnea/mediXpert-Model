# Diabetic Retinopathy Detection Using Machine Learning

A deep learning project to detect diabetic retinopathy from retinal images using transfer learning.

## Project Structure

```
Medixpert/
├── .venv/              # Virtual environment
├── data/               # Dataset storage
├── src/                # Source code
│   ├── data_loader.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── utils.py
├── models/             # Trained models (.pth files)
├── notebooks/          # Jupyter notebooks for exploration
├── requirements.txt    # Python dependencies
└── README.md          # This file
```

## Setup Instructions

### 1. Create Virtual Environment
```bash
python -m venv .venv
.venv\Scripts\Activate.ps1  # Windows
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Authenticate with Hugging Face
```bash
huggingface-cli login
# Paste your token when prompted
```

## Project Steps

1. ✅ **Environment Setup** - Install dependencies
2. **Dataset Loading** - Load retinal images from Hugging Face
3. **Data Preprocessing** - Resize, normalize, augment images
4. **Model Selection** - Use transfer learning (ResNet50/EfficientNet)
5. **Training Setup** - Define loss, optimizer, scheduler
6. **Model Training** - Train and validate the model
7. **Evaluation** - Generate metrics and visualizations
8. **Improvements** - Fine-tuning and early stopping
9. **Deployment** - Save model and create UI (Flask/Streamlit)

## Technologies Used

- **Framework**: PyTorch
- **Transfer Learning**: Transformers
- **Data**: Hugging Face Datasets
- **Visualization**: Matplotlib, OpenCV
- **Evaluation**: Scikit-learn

## Dataset

Using diabetic retinopathy detection dataset from Hugging Face.

## Model Architecture

Transfer Learning with:
- **Backbone**: ResNet50 or EfficientNet (pretrained on ImageNet)
- **Head**: Classification layer (5 classes: No DR, Mild, Moderate, Severe, Proliferative)
