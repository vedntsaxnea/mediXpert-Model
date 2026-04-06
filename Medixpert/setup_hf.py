"""
Setup Hugging Face authentication
This script sets up the HF token for the project
"""

import os
from huggingface_hub import login

# Load token from environment variable
hf_token = os.getenv("HF_TOKEN")

if hf_token:
    try:
        # Login to Hugging Face
        login(token=hf_token)
        print("✅ Successfully logged in to Hugging Face!")
        print(f"Token: {hf_token[:20]}...")
    except Exception as e:
        print(f"❌ Error logging in: {e}")
else:
    print("❌ HF_TOKEN not found. Please set the environment variable.")
