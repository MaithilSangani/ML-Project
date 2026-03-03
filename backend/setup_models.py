#!/usr/bin/env python3
"""
Model Setup Script for Insurance Fraud Detection API
Run this script to train and save models for the API
"""

import os
import sys
from pathlib import Path

# Add the current directory to Python path
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

from utils.model_trainer import InsuranceFraudTrainer

def setup_models():
    """Setup models for the API"""
    print("=== Insurance Fraud Detection API - Model Setup ===")
    
    # Try to find the dataset
    possible_paths = [
        "../insurance_fraud_data_cleaned.csv",
        "../insurance_fraud_data.csv",
        "insurance_fraud_data_cleaned.csv",
        "insurance_fraud_data.csv"
    ]
    
    data_path = None
    for path in possible_paths:
        if os.path.exists(path):
            data_path = path
            print(f"Found dataset at: {path}")
            break
    
    if not data_path:
        print("Dataset not found. Using demo data for model training.")
        data_path = "demo_data.csv"  # Will trigger demo data creation
    
    # Initialize trainer
    trainer = InsuranceFraudTrainer(data_path)
    
    # Train models
    try:
        models = trainer.full_training_pipeline()
        print("\n✅ Model setup completed successfully!")
        print("\nAvailable models:")
        for model_name in models.keys():
            print(f"  - {model_name}")
        
        # Verify models directory
        models_dir = Path("models")
        if models_dir.exists():
            model_files = list(models_dir.glob("*.joblib"))
            print(f"\nModel files created: {len(model_files)}")
            for model_file in model_files:
                print(f"  - {model_file.name}")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Model setup failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = setup_models()
    sys.exit(0 if success else 1)
