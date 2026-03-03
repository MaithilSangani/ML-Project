#!/usr/bin/env python3
"""
Local Development Server
Run this to start the API server locally for development/testing
"""

import uvicorn
import os
import sys
from pathlib import Path

# Add current directory to path
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

def main():
    """Run the local development server"""
    print("Starting Insurance Fraud Detection API...")
    
    # Check if models exist
    models_dir = Path("models")
    if not models_dir.exists() or not any(models_dir.glob("*.joblib")):
        print("\n⚠️  No trained models found!")
        print("Run 'python setup_models.py' first to train models.")
        print("\nRunning in demo mode...\n")
    
    # Run the server
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )

if __name__ == "__main__":
    main()
