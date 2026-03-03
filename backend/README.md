# Insurance Fraud Detection API

A comprehensive FastAPI-based backend service for detecting insurance fraud using machine learning models.

## Features

- 🔍 **Single Prediction**: Analyze individual insurance claims
- 📊 **Model Comparison**: Compare predictions across multiple ML models
- 📁 **Batch Processing**: Process multiple claims via JSON or CSV upload
- 📈 **Performance Metrics**: Detailed model performance analytics
- 🛡️ **Data Validation**: Comprehensive input validation and preprocessing
- 📚 **Auto Documentation**: Interactive API docs with Swagger UI
- ☁️ **Vercel Ready**: Optimized for serverless deployment

## Quick Start

### 1. Setup Environment

```bash
# Clone and navigate to backend directory
cd backend

# Install dependencies
pip install -r requirements.txt
```

### 2. Train Models

```bash
# Train ML models (this creates models/*.joblib files)
python setup_models.py
```

### 3. Run Locally

```bash
# Start development server
python run_local.py

# Or use uvicorn directly
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### 4. Access API

- **API Docs**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc
- **Health Check**: http://localhost:8000/health

## API Endpoints

### Core Prediction Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/predict` | POST | Single fraud prediction |
| `/api/predict/compare` | POST | Compare all models |
| `/api/predict/batch` | POST | Batch JSON predictions |
| `/api/predict/upload` | POST | CSV file upload |

### Model & Metrics Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/models` | GET | List available models |
| `/api/metrics/{model}` | GET | Model performance metrics |
| `/api/documentation` | GET | Complete API documentation |
| `/api/sample` | GET | Get sample input data |

## Example Usage

### Single Prediction

```python
import requests

# Sample insurance claim data
data = {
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

response = requests.post("http://localhost:8000/api/predict", json=data)
result = response.json()

print(f"Prediction: {result['data']['prediction_label']}")
print(f"Confidence: {result['data']['confidence']:.2%}")
```

### Model Comparison

```python
response = requests.post("http://localhost:8000/api/predict/compare", json=data)
result = response.json()

print("Model Comparison Results:")
for model, prediction in result['predictions'].items():
    print(f"{model}: {prediction['prediction_label']} ({prediction['confidence']:.2%})")

print(f"\nConsensus: {result['recommendation']['consensus_label']}")
```

## Data Schema

### Input Features (17 features required)

| Feature | Type | Range | Description |
|---------|------|-------|-------------|
| `age_of_driver` | float | 16-100 | Driver's age in years |
| `safety_rating` | float | 0-100 | Safety rating score |
| `annual_income` | float | ≥0 | Annual income in dollars |
| `high_education` | int | 0,1 | Higher education (1=Yes, 0=No) |
| `address_change` | int | 0,1 | Recent address change (1=Yes, 0=No) |
| `past_num_of_claims` | float | ≥0 | Number of previous claims |
| `witness_present` | int | 0,1 | Witness present (1=Yes, 0=No) |
| `liab_prct` | float | 0-100 | Liability percentage |
| `police_report` | int | 0,1 | Police report filed (1=Yes, 0=No) |
| `age_of_vehicle` | float | ≥0 | Vehicle age in years |
| `vehicle_price` | float | ≥0 | Vehicle price in dollars |
| `total_claim` | float | ≥0 | Total claim amount |
| `injury_claim` | float | ≥0 | Injury claim amount |
| `policy_deductible` | float | ≥0 | Policy deductible |
| `annual_premium` | float | ≥0 | Annual premium |
| `days_open` | float | ≥0 | Days case has been open |
| `form_defects` | float | ≥0 | Number of form defects |

## Deployment

### Vercel Deployment

1. **Install Vercel CLI**:
   ```bash
   npm i -g vercel
   ```

2. **Deploy**:
   ```bash
   vercel --prod
   ```

3. **Environment Variables** (if needed):
   ```bash
   vercel env add PYTHON_VERSION 3.9
   ```

### Docker Deployment

```bash
# Build image
docker build -t fraud-detection-api .

# Run container
docker run -p 8000:8000 fraud-detection-api
```

### Local Production

```bash
# Install production server
pip install gunicorn

# Run with gunicorn
gunicorn main:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000
```

## Project Structure

```
backend/
├── main.py                 # FastAPI application entry point
├── requirements.txt        # Python dependencies
├── vercel.json            # Vercel deployment config
├── setup_models.py        # Model training script
├── run_local.py          # Local development server
├── api/
│   ├── __init__.py
│   ├── routes.py         # API endpoints
│   └── schemas.py        # Pydantic models
├── utils/
│   ├── __init__.py
│   ├── model_trainer.py  # Model training logic
│   ├── model_loader.py   # Model loading & prediction
│   └── preprocessor.py   # Data preprocessing
└── models/               # Trained model files
    ├── *.joblib         # Serialized models
    └── model_performance.json
```

## Models

The API supports multiple ML algorithms:

- **Logistic Regression**: Fast, interpretable baseline model
- **Decision Tree**: Rule-based predictions with feature importance
- **Random Forest**: Ensemble model with hyperparameter tuning
- **Best Model**: Automatically selected best performing model

## Performance

- **Single Prediction**: ~50-100ms
- **Batch Processing**: ~10-20 claims/second
- **Model Comparison**: ~100-200ms
- **Memory Usage**: ~200-500MB (depending on models)

## Error Handling

The API provides comprehensive error handling:

- **Input Validation**: Detailed field-level validation errors
- **Model Errors**: Graceful handling of model prediction failures
- **Rate Limiting**: Built-in protection against abuse
- **Logging**: Structured logging for debugging

## Development

### Adding New Features

1. **New Endpoint**: Add to `api/routes.py`
2. **New Schema**: Add to `api/schemas.py`
3. **New Model**: Update `utils/model_trainer.py`
4. **Tests**: Add to `tests/` directory

### Testing

```bash
# Install test dependencies
pip install pytest pytest-asyncio httpx

# Run tests
pytest

# Test specific endpoint
pytest tests/test_prediction.py
```

## Support

For issues, questions, or contributions:

1. Check the [API Documentation](http://localhost:8000/docs)
2. Review the `/api/documentation` endpoint
3. Use the `/api/sample` endpoint for testing data

## License

MIT License - see LICENSE file for details.
