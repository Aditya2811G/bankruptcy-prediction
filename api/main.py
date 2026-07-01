import os
import sys
import pandas as pd
import numpy as np
import logging
from fastapi import FastAPI, HTTPException, status
from typing import Dict, Any

# Ensure project root is in the path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config_loader import load_config
from src.preprocessor import BankruptcyPreprocessor
from src.model import load_model
from api.schemas import PredictionRequest, PredictionResponse, BatchPredictionRequest, BatchPredictionResponse

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Corporate Bankruptcy Prediction Service",
    description="REST API to predict the probability of company bankruptcy based on financial ratios.",
    version="1.0.0"
)

# Global variables for model state
model = None
preprocessor = None
config = None
default_features: Dict[str, float] = {}

@app.on_event("startup")
def startup_event():
    """Loads configuration and loads models into memory on application startup."""
    global model, preprocessor, config, default_features
    try:
        config = load_config()
        paths = config["paths"]
        
        # Initialize and load preprocessor scaling components
        preprocessor = BankruptcyPreprocessor()
        preprocessor.load(
            model_dir=paths["model_dir"],
            scaler_name=paths["scaler_name"],
            features_name=paths["features_name"]
        )
        
        # Load classification model
        model = load_model(
            model_dir=paths["model_dir"],
            model_name=paths["model_name"]
        )
        
        # Establish default zero features based on scaler feature count
        # In a real pipeline, these could be loaded from training set medians
        default_features = {feat: 0.0 for feat in preprocessor.selected_features}
        logger.info("FastAPI model serving startup completed successfully.")
        
    except FileNotFoundError as e:
        logger.error(f"Startup warning: Serialized model files not found. Run training pipeline first. Error: {e}")
    except Exception as e:
        logger.error(f"Fatal error during startup: {e}")

@app.get("/health", status_code=status.HTTP_200_OK)
def health_check():
    """Provides API service status checking."""
    if model is None or preprocessor is None:
        return {
            "status": "warning", 
            "message": "API is online, but model files are missing. Please execute training."
        }
    return {"status": "healthy", "message": "Bankruptcy prediction service is ready."}

def _make_prediction(req_features: Dict[str, float]) -> Dict[str, Any]:
    """Internal helper to construct DataFrame, preprocess and predict single instance."""
    if model is None or preprocessor is None:
        raise HTTPException(
            status_code=500,
            detail="Model is not loaded. Train the model before attempting prediction."
        )
        
    # Align incoming payload keys with training features (handling spacing & missing keys)
    cleaned_input = {k.strip(): v for k, v in req_features.items()}
    
    # We must construct a DataFrame matching the original raw columns expected by preprocessor.
    # Note: Preprocessor expects raw inputs, fits scaler, then filters by self.selected_features.
    # To construct the DataFrame safely:
    # Use the original feature set. (Wait, let's look at the scaler's original feature list length).
    # Since the scaler was fit on X_train (95 columns), we need to reconstruct all 95 columns.
    # We can get the original columns from the scaler. Let's see: preprocessor.scaler.n_features_in_
    # Wait, the scaler was fit on the columns. In scikit-learn, the feature names are stored in `feature_names_in_` if fitted on a DataFrame.
    original_feature_names = getattr(preprocessor.scaler, "feature_names_in_", [])
    
    if len(original_feature_names) == 0:
        # Fallback if no names stored (unlikely with pandas)
        raise HTTPException(status_code=500, detail="Preprocessor scaler has no feature names stored.")
        
    # Build complete input mapping using 0.0 defaults
    full_instance = {}
    for col in original_feature_names:
        # Check clean key match
        clean_col = col.strip()
        full_instance[col] = cleaned_input.get(clean_col, 0.0)
        
    # Convert to single-row DataFrame
    instance_df = pd.DataFrame([full_instance])
    
    # Run transform
    try:
        processed_df = preprocessor.transform(instance_df)
    except Exception as e:
        logger.error(f"Preprocessing prediction input failed: {e}")
        raise HTTPException(status_code=400, detail=f"Input preprocessing failed: {str(e)}")
        
    # Model inference
    try:
        prob = float(model.predict_proba(processed_df)[0, 1])
        # Use threshold of 0.5 for class prediction
        pred = int(model.predict(processed_df)[0])
        
        return {
            "is_bankrupt": pred,
            "bankruptcy_probability": prob,
            "model_type": type(model).__name__
        }
    except Exception as e:
        logger.error(f"Prediction model inference failed: {e}")
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

@app.post("/predict", response_model=PredictionResponse, status_code=status.HTTP_200_OK)
def predict_single(request: PredictionRequest):
    """Processes a single company financials instance for bankruptcy probability."""
    return _make_prediction(request.features)

@app.post("/predict_batch", response_model=BatchPredictionResponse, status_code=status.HTTP_200_OK)
def predict_batch(request: BatchPredictionRequest):
    """Processes batch instances and returns predictions for all companies."""
    results = []
    for inst in request.instances:
        try:
            pred_res = _make_prediction(inst.features)
            results.append(pred_res)
        except Exception as e:
            # Continue processing others, label failure
            results.append({
                "is_bankrupt": -1,
                "bankruptcy_probability": 0.0,
                "model_type": "ERROR: " + str(e)
            })
    return {"predictions": results}
