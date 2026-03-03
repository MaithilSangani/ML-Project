"""
Pydantic Models for API Request/Response Schemas
Defines data models for insurance fraud detection API
"""

from pydantic import BaseModel, Field, validator
from typing import List, Dict, Optional, Any
from datetime import datetime

class InsuranceClaimInput(BaseModel):
    """Input schema for single insurance claim prediction"""
    
    age_of_driver: float = Field(
        ..., 
        ge=16, 
        le=100, 
        description="Age of the driver (16-100 years)"
    )
    
    safety_rating: float = Field(
        ..., 
        ge=0, 
        le=100, 
        description="Safety rating score (0-100)"
    )
    
    annual_income: float = Field(
        ..., 
        ge=0, 
        le=1000000, 
        description="Annual income in dollars"
    )
    
    high_education: int = Field(
        ..., 
        ge=0, 
        le=1, 
        description="Has higher education (1=Yes, 0=No)"
    )
    
    address_change: int = Field(
        ..., 
        ge=0, 
        le=1, 
        description="Recently changed address (1=Yes, 0=No)"       
    )
    
    past_num_of_claims: float = Field(
        ..., 
        ge=0, 
        le=50, 
        description="Number of previous claims"
    )
    
    witness_present: int = Field(
        ..., 
        ge=0, 
        le=1, 
        description="Witness present at accident (1=Yes, 0=No)"
    )
    
    liab_prct: float = Field(
        ..., 
        ge=0, 
        le=100, 
        description="Liability percentage (0-100)"
    )
    
    police_report: int = Field(
        ..., 
        ge=0, 
        le=1, 
        description="Police report filed (1=Yes, 0=No)"
    )
    
    age_of_vehicle: float = Field(
        ..., 
        ge=0, 
        le=50, 
        description="Age of vehicle in years"
    )
    
    vehicle_price: float = Field(
        ..., 
        ge=0, 
        le=200000, 
        description="Vehicle price in dollars"
    )
    
    total_claim: float = Field(
        ..., 
        ge=0, 
        le=100000, 
        description="Total claim amount in dollars"
    )
    
    injury_claim: float = Field(
        ..., 
        ge=0, 
        le=50000, 
        description="Injury claim amount in dollars"
    )
    
    policy_deductible: float = Field(
        ..., 
        ge=0, 
        le=5000, 
        description="Policy deductible amount in dollars"
    )
    
    annual_premium: float = Field(
        ..., 
        ge=0, 
        le=10000, 
        description="Annual premium in dollars"
    )
    
    days_open: float = Field(
        ..., 
        ge=0, 
        le=365, 
        description="Number of days case has been open"
    )
    
    form_defects: float = Field(
        ..., 
        ge=0, 
        le=20, 
        description="Number of defects/issues in claim form"
    )
    
    @validator('injury_claim')
    def injury_claim_validation(cls, v, values):
        """Validate that injury claim doesn't exceed total claim"""
        if 'total_claim' in values and v > values['total_claim']:
            raise ValueError('Injury claim cannot exceed total claim amount')
        return v
    
    class Config:
        schema_extra = {
            "example": {
                "age_of_driver": 35,
                "safety_rating": 75,
                "annual_income": 55000,
                "high_education": 1,
                "address_change": 0,
                "past_num_of_claims": 1,
                "witness_present": 1,
                "liab_prct": 50,
                "police_report": 1,
                "age_of_vehicle": 5,
                "vehicle_price": 28000,
                "total_claim": 15000,
                "injury_claim": 3000,
                "policy_deductible": 1000,
                "annual_premium": 1200,
                "days_open": 8,
                "form_defects": 2
            }
        }

class PredictionProbabilities(BaseModel):
    """Prediction probabilities"""
    not_fraud: float = Field(..., description="Probability of not being fraud (0-1)")
    fraud: float = Field(..., description="Probability of being fraud (0-1)")

class SinglePredictionResponse(BaseModel):
    """Response schema for single model prediction"""
    model: str = Field(..., description="Name of the ML model used")
    prediction: int = Field(..., description="Prediction result (0=Not Fraud, 1=Fraud)")
    prediction_label: str = Field(..., description="Human-readable prediction label")
    probabilities: Optional[PredictionProbabilities] = Field(None, description="Prediction probabilities")
    confidence: Optional[float] = Field(None, description="Prediction confidence score (0-1)")
    processing_time_ms: Optional[float] = Field(None, description="Processing time in milliseconds")

class MultiModelPredictionResponse(BaseModel):
    """Response schema for multiple model predictions"""
    predictions: Dict[str, SinglePredictionResponse] = Field(..., description="Predictions from all models")
    consensus: Optional[Dict[str, Any]] = Field(None, description="Consensus prediction across models")
    input_summary: Dict[str, Any] = Field(..., description="Summary of input data")
    processing_time_ms: float = Field(..., description="Total processing time in milliseconds")

class BatchPredictionRequest(BaseModel):
    """Request schema for batch predictions"""
    claims: List[InsuranceClaimInput] = Field(
        ..., 
        min_items=1, 
        max_items=100, 
        description="List of insurance claims to process"
    )
    model_name: Optional[str] = Field(
        None, 
        description="Specific model to use (if not provided, uses best model)"
    )

class BatchPredictionResponse(BaseModel):
    """Response schema for batch predictions"""
    results: List[SinglePredictionResponse] = Field(..., description="Prediction results for each claim")
    summary: Dict[str, Any] = Field(..., description="Batch processing summary")
    processing_time_ms: float = Field(..., description="Total processing time in milliseconds")

class ModelPerformanceMetrics(BaseModel):
    """Model performance metrics"""
    accuracy: float = Field(..., description="Model accuracy score")
    precision: float = Field(..., description="Model precision score")
    recall: float = Field(..., description="Model recall score")
    f1_score: float = Field(..., description="Model F1 score")
    confusion_matrix: List[List[int]] = Field(..., description="Confusion matrix")

class ModelInfo(BaseModel):
    """Model information and metadata"""
    name: str = Field(..., description="Model name")
    type: str = Field(..., description="Model type (e.g., Random Forest, Logistic Regression)")
    performance: Optional[ModelPerformanceMetrics] = Field(None, description="Model performance metrics")
    feature_importance: Optional[Dict[str, float]] = Field(None, description="Feature importance scores")
    trained_date: Optional[str] = Field(None, description="Date when model was trained")
    status: str = Field(..., description="Model status (active, training, error)")

class ModelsListResponse(BaseModel):
    """Response schema for available models list"""
    models: List[ModelInfo] = Field(..., description="List of available models")
    default_model: str = Field(..., description="Default model name")
    total_models: int = Field(..., description="Total number of models")

class ModelComparisonResponse(BaseModel):
    """Response schema for model comparison"""
    input_data: InsuranceClaimInput = Field(..., description="Input data used for comparison")
    predictions: Dict[str, SinglePredictionResponse] = Field(..., description="Predictions from all models")
    comparison_metrics: Dict[str, Any] = Field(..., description="Model comparison analysis")
    recommendation: Dict[str, Any] = Field(..., description="Model recommendation based on consensus")
    processing_time_ms: float = Field(..., description="Total processing time")

class HealthResponse(BaseModel):
    """Health check response"""
    status: str = Field(..., description="Service health status")
    service: str = Field(..., description="Service name")
    models_loaded: int = Field(..., description="Number of models loaded")
    timestamp: datetime = Field(..., description="Health check timestamp")
    uptime_seconds: Optional[float] = Field(None, description="Service uptime in seconds")

class ValidationError(BaseModel):
    """Validation error details"""
    field: str = Field(..., description="Field name that failed validation")
    message: str = Field(..., description="Error message")
    received_value: Any = Field(..., description="Value that failed validation")

class APIResponse(BaseModel):
    """Generic API response wrapper"""
    success: bool = Field(..., description="Whether the request was successful")
    data: Optional[Any] = Field(None, description="Response data")
    message: str = Field(..., description="Response message")
    errors: Optional[List[ValidationError]] = Field(None, description="Validation errors if any")
    timestamp: datetime = Field(default_factory=datetime.now, description="Response timestamp")

class FeatureDescription(BaseModel):
    """Feature description for API documentation"""
    name: str = Field(..., description="Feature name")
    description: str = Field(..., description="Feature description")
    type: str = Field(..., description="Data type")
    range: Optional[str] = Field(None, description="Valid range or values")
    example: Any = Field(..., description="Example value")

class APIDocumentationResponse(BaseModel):
    """API documentation response"""
    api_version: str = Field(..., description="API version")
    features: List[FeatureDescription] = Field(..., description="List of input features")
    models: List[str] = Field(..., description="Available models")
    endpoints: List[Dict[str, str]] = Field(..., description="Available endpoints")
    examples: Dict[str, Any] = Field(..., description="Usage examples")