"""
FastAPI Application for House Price Prediction
===============================================
Yeh API trained model ko serve karegi!

Run kaise kare:
1. Terminal mein jao: cd api
2. Command: uvicorn main:app --reload
3. Browser: http://localhost:8000/docs
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
import joblib
import numpy as np
import pandas as pd
from typing import List, Dict
import json
from datetime import datetime

# ============================================
# APP INITIALIZATION
# ============================================
app = FastAPI(
    title="🏠 House Price Prediction API",
    description="ML Pipeline API for California Housing Price Prediction",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware (allow frontend access)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================
# LOAD MODEL & ARTIFACTS
# ============================================
print("🔄 Loading model and artifacts...")

try:
    # Load trained model
    model = joblib.load('../models/final_tuned_model.pkl')
    
    # Load scaler
    scaler = joblib.load('../models/scaler.pkl')
    
    # Load feature names
    feature_names = joblib.load('../models/feature_names.pkl')
    
    # Load metadata
    with open('../models/final_model_metadata.json', 'r') as f:
        model_metadata = json.load(f)
    
    print("✅ Model loaded successfully!")
    print(f"   Model: {model_metadata['model_name']}")
    print(f"   Test R²: {model_metadata['test_r2']:.4f}")
    
except Exception as e:
    print(f"❌ Error loading model: {str(e)}")
    model = None
    scaler = None
    feature_names = None
    model_metadata = {}

# ============================================
# PYDANTIC MODELS (Data Validation)
# ============================================

class HouseFeatures(BaseModel):
    """
    Input features for house price prediction
    
    Explanation (10 saal ki bacchi ko):
    - Yeh vo saari details hain jo house ke baare mein deni hain
    - API automatically check karega ki sahi values di hain ya nahi
    """
    
    MedInc: float = Field(
        ..., 
        ge=0.5, 
        le=15.0,
        description="Median income in block group (in $10,000s)"
    )
    HouseAge: float = Field(
        ..., 
        ge=1.0, 
        le=52.0,
        description="Median house age in years"
    )
    AveRooms: float = Field(
        ..., 
        ge=1.0, 
        le=20.0,
        description="Average number of rooms per household"
    )
    AveBedrms: float = Field(
        ..., 
        ge=0.5, 
        le=10.0,
        description="Average number of bedrooms per household"
    )
    Population: float = Field(
        ..., 
        ge=3.0, 
        le=10000.0,
        description="Block group population"
    )
    AveOccup: float = Field(
        ..., 
        ge=1.0, 
        le=20.0,
        description="Average household occupancy"
    )
    Latitude: float = Field(
        ..., 
        ge=32.0, 
        le=42.0,
        description="Latitude coordinate"
    )
    Longitude: float = Field(
        ..., 
        ge=-125.0, 
        le=-114.0,
        description="Longitude coordinate"
    )
    
    class Config:
        schema_extra = {
            "example": {
                "MedInc": 3.5,
                "HouseAge": 15.0,
                "AveRooms": 5.0,
                "AveBedrms": 2.0,
                "Population": 1200.0,
                "AveOccup": 3.0,
                "Latitude": 37.5,
                "Longitude": -122.0
            }
        }

class PredictionResponse(BaseModel):
    """Response model for predictions"""
    
    predicted_price: float = Field(..., description="Predicted house price in USD")
    predicted_price_formatted: str = Field(..., description="Formatted price string")
    confidence_score: float = Field(..., description="Model confidence (R² score)")
    model_version: str = Field(..., description="Model version used")
    prediction_timestamp: str = Field(..., description="Timestamp of prediction")
    input_features: Dict = Field(..., description="Input features used")

class BatchPredictionRequest(BaseModel):
    """Batch prediction request"""
    houses: List[HouseFeatures]

class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    model_loaded: bool
    model_name: str
    model_accuracy: float
    timestamp: str

# ============================================
# HELPER FUNCTIONS
# ============================================

def preprocess_input(features: HouseFeatures) -> np.ndarray:
    """
    Preprocess input features same way as training
    
    Steps:
    1. Convert to DataFrame
    2. Create engineered features
    3. Scale features
    4. Return numpy array
    """
    
    # Convert to dict then DataFrame
    data = features.dict()
    df = pd.DataFrame([data])
    
    # Feature Engineering (same as training)
    df['RoomsPerBedroom'] = df['AveRooms'] / df['AveBedrms']
    df['PeoplePerHouse'] = df['Population'] / df['AveOccup']
    df['BedroomRatio'] = df['AveBedrms'] / df['AveRooms']
    
    # Handle edge cases (division by zero)
    df.replace([np.inf, -np.inf], 0, inplace=True)
    df.fillna(0, inplace=True)
    
    # Ensure correct feature order
    df = df[feature_names]
    
    # Scale features
    scaled_features = scaler.transform(df)
    
    return scaled_features

# ============================================
# API ENDPOINTS
# ============================================

@app.get("/", tags=["Root"])
async def root():
    """
    Root endpoint - Welcome message
    """
    return {
        "message": "🏠 House Price Prediction API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict"
    }

@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """
    Health check endpoint
    
    Check karo ki model properly loaded hai ya nahi
    """
    
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return HealthResponse(
        status="healthy",
        model_loaded=True,
        model_name=model_metadata.get('model_name', 'Unknown'),
        model_accuracy=float(model_metadata.get('test_r2', 0.0)),
        timestamp=datetime.now().isoformat()
    )

@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict_price(features: HouseFeatures):
    """
    🔮 Predict house price
    
    Input: House features (8 values)
    Output: Predicted price in USD
    
    Example:
    ```
    {
        "MedInc": 3.5,
        "HouseAge": 15.0,
        "AveRooms": 5.0,
        "AveBedrms": 2.0,
        "Population": 1200.0,
        "AveOccup": 3.0,
        "Latitude": 37.5,
        "Longitude": -122.0
    }
    ```
    """
    
    if model is None:
        raise HTTPException(
            status_code=503, 
            detail="Model not available. Please check server logs."
        )
    
    try:
        # Preprocess input
        processed_features = preprocess_input(features)
        
        # Make prediction (value is in $100k units)
        prediction = model.predict(processed_features)[0]
        
        # Convert to actual price (multiply by 100,000)
        predicted_price = float(prediction * 100000)
        
        # Format price
        formatted_price = f"${predicted_price:,.2f}"
        
        # Prepare response
        response = PredictionResponse(
            predicted_price=predicted_price,
            predicted_price_formatted=formatted_price,
            confidence_score=float(model_metadata.get('test_r2', 0.0)),
            model_version=model_metadata.get('model_name', 'v1.0'),
            prediction_timestamp=datetime.now().isoformat(),
            input_features=features.dict()
        )
        
        return response
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )

@app.post("/predict/batch", tags=["Prediction"])
async def predict_batch(request: BatchPredictionRequest):
    """
    🔮 Batch prediction - Multiple houses at once
    
    Input: List of house features
    Output: List of predicted prices
    """
    
    if model is None:
        raise HTTPException(status_code=503, detail="Model not available")
    
    try:
        predictions = []
        
        for features in request.houses:
            # Preprocess
            processed_features = preprocess_input(features)
            
            # Predict
            prediction = model.predict(processed_features)[0]
            predicted_price = float(prediction * 100000)
            
            predictions.append({
                "input": features.dict(),
                "predicted_price": predicted_price,
                "predicted_price_formatted": f"${predicted_price:,.2f}"
            })
        
        return {
            "total_predictions": len(predictions),
            "predictions": predictions,
            "model_version": model_metadata.get('model_name', 'v1.0'),
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Batch prediction failed: {str(e)}"
        )

@app.get("/model/info", tags=["Model Info"])
async def get_model_info():
    """
    📊 Get detailed model information
    """
    
    if not model_metadata:
        raise HTTPException(status_code=503, detail="Model metadata not available")
    
    return {
        "model_details": model_metadata,
        "feature_names": feature_names,
        "total_features": len(feature_names),
        "model_performance": {
            "r2_score": model_metadata.get('test_r2'),
            "mae": model_metadata.get('test_mae'),
            "rmse": model_metadata.get('test_rmse')
        }
    }

@app.get("/features/info", tags=["Features"])
async def get_feature_info():
    """
    📝 Get information about input features
    """
    
    return {
        "required_features": feature_names,
        "feature_descriptions": {
            "MedInc": "Median income in block group (higher = more expensive area)",
            "HouseAge": "Age of the house in years",
            "AveRooms": "Average number of rooms per household",
            "AveBedrms": "Average number of bedrooms per household",
            "Population": "Block group population",
            "AveOccup": "Average number of people per household",
            "Latitude": "Latitude coordinate (location)",
            "Longitude": "Longitude coordinate (location)"
        },
        "engineered_features": {
            "RoomsPerBedroom": "Calculated: AveRooms / AveBedrms",
            "PeoplePerHouse": "Calculated: Population / AveOccup",
            "BedroomRatio": "Calculated: AveBedrms / AveRooms"
        }
    }

# ============================================
# ERROR HANDLERS
# ============================================

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Custom HTTP exception handler"""
    return {
        "error": True,
        "status_code": exc.status_code,
        "message": exc.detail,
        "timestamp": datetime.now().isoformat()
    }

# ============================================
# STARTUP EVENT
# ============================================

@app.on_event("startup")
async def startup_event():
    """Run on API startup"""
    print("\n" + "="*50)
    print("🚀 HOUSE PRICE PREDICTION API STARTED")
    print("="*50)
    print(f"📊 Model: {model_metadata.get('model_name', 'Unknown')}")
    print(f"🎯 Accuracy: {model_metadata.get('test_r2', 0.0):.4f}")
    print(f"📅 Trained: {model_metadata.get('trained_date', 'Unknown')}")
    print("="*50)
    print("\n📖 Documentation: http://localhost:8000/docs")
    print("🔧 API Root: http://localhost:8000")
    print("\n")

# ============================================
# RUN APPLICATION
# ============================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)