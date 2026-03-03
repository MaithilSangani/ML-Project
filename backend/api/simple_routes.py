"""
Simple API routes for demo purposes
"""

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
import time
from datetime import datetime
from typing import Dict, List, Optional, Any

from api.schemas import (
    InsuranceClaimInput,
    SinglePredictionResponse,
    MultiModelPredictionResponse,
    ModelsListResponse,
    HealthResponse,
    ModelInfo,
    ModelPerformanceMetrics
)

from utils.simple_model_loader import get_model_loader
from utils.simple_preprocessor import InsuranceDataPreprocessor

router = APIRouter()

# Initialize components
model_loader = get_model_loader()
preprocessor = InsuranceDataPreprocessor()

# Service startup time for uptime calculation
service_start_time = time.time()

@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    uptime = time.time() - service_start_time
    available_models = len(model_loader.get_available_models())
    
    return HealthResponse(
        status="healthy",
        service="insurance-fraud-detection-api",
        models_loaded=available_models,
        timestamp=datetime.now(),
        uptime_seconds=uptime
    )

@router.get("/models", response_model=ModelsListResponse)
async def get_available_models():
    """Get list of available models"""
    try:
        available_models = model_loader.get_available_models()
        
        models_info = []
        for model_name in available_models:
            performance = model_loader.get_model_performance(model_name)
            
            perf_metrics = ModelPerformanceMetrics(
                accuracy=performance.get('accuracy', 0.0),
                precision=performance.get('precision', 0.0),
                recall=performance.get('recall', 0.0),
                f1_score=performance.get('f1_score', 0.0),
                confusion_matrix=[[100, 20], [15, 85]]
            )
            
            model_info = ModelInfo(
                name=model_name,
                type="Demo Model",
                performance=perf_metrics,
                status="active"
            )
            models_info.append(model_info)
        
        return ModelsListResponse(
            models=models_info,
            default_model=available_models[0] if available_models else "demo_model",
            total_models=len(models_info)
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving models: {str(e)}")

@router.post("/predict")
async def predict_fraud(claim_data: InsuranceClaimInput):
    """Single fraud prediction"""
    start_time = time.time()
    
    try:
        # Convert to dict
        input_dict = claim_data.dict()
        
        # Basic validation
        is_valid, validation_errors = preprocessor.validate_raw_input(input_dict)
        
        if not is_valid:
            raise HTTPException(status_code=400, detail=f"Validation failed: {validation_errors}")
        
        # Get prediction
        prediction_result = model_loader.predict_single("demo_model", input_dict)
        
        # Add timing
        processing_time = (time.time() - start_time) * 1000
        prediction_result['processing_time_ms'] = processing_time
        
        return {
            "success": True,
            "message": "Prediction completed successfully",
            "data": prediction_result
        }
        
    except Exception as e:
        processing_time = (time.time() - start_time) * 1000
        return {
            "success": False,
            "message": f"Prediction failed: {str(e)}",
            "data": {"processing_time_ms": processing_time}
        }

@router.post("/predict/compare")
async def compare_models_prediction(claim_data: InsuranceClaimInput):
    """Compare predictions across all available models"""
    start_time = time.time()
    
    try:
        input_dict = claim_data.dict()
        
        # Basic validation
        is_valid, validation_errors = preprocessor.validate_raw_input(input_dict)
        
        if not is_valid:
            raise HTTPException(status_code=400, detail=f"Validation failed: {validation_errors}")
        
        # Get predictions from all models
        all_predictions = model_loader.predict_all_models(input_dict)
        
        processing_time = (time.time() - start_time) * 1000
        
        return {
            "input_data": claim_data,
            "predictions": all_predictions,
            "processing_time_ms": processing_time
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model comparison failed: {str(e)}")

@router.get("/sample")
async def get_sample_data():
    """Get sample input data for testing"""
    try:
        sample = preprocessor.create_sample_data()
        return {
            "success": True,
            "message": "Sample data generated",
            "data": {
                "sample_input": sample,
                "description": "Use this sample data to test the API endpoints"
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating sample: {str(e)}")