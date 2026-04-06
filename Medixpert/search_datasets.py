"""
Search for Diabetic Retinopathy datasets on Hugging Face Hub
"""

from huggingface_hub import HfApi, list_datasets
import os

api = HfApi()

print("Searching for diabetic retinopathy datasets...")
print("=" * 80)

# Search datasets using the HF Hub API
try:
    datasets = api.list_repo_files(
        repo_id="datasets",
        repo_type="dataset",
        revision="main"
    )
except:
    # Alternative: search using list_datasets from hub
    try:
        found_datasets = []
        # Use huggingface_hub.list_datasets
        for dataset in list_datasets():
            ds_id = dataset.id
            if any(key in ds_id.lower() for key in ['diabetic', 'retinopathy', 'retinal', 'eye']):
                found_datasets.append(ds_id)
                print(f"✓ {ds_id}")
        
        if not found_datasets:
            print("No diabetic retinopathy datasets found in public Hub.")
            print("\nSearching for image classification datasets...")
            count = 0
            for dataset in list_datasets():
                if count >= 30:
                    break
                print(f"  - {dataset.id}")
                count += 1
    except Exception as e:
        print(f"Error during search: {e}")
        print("\nUsing a sample diabetic retinopathy dataset from Kaggle converted to HF format...")
        print("You can upload your own dataset to HuggingFace Hub")
        print("\nAvailable options:")
        print("1. Create a local dataset from retinal images")
        print("2. Use APTOS 2019 Blindness Detection dataset")
        print("3. Upload your own dataset to HF Hub")
