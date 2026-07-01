import os
import joblib
import logging
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from typing import Dict, Any

logger = logging.getLogger(__name__)

def train_model(
    X_train: Any, 
    y_train: Any, 
    model_config: dict, 
    class_weight: str = None
) -> Any:
    """Trains a classifier based on config settings."""
    model_type = model_config.get("type", "random_forest")
    
    if model_type == "random_forest":
        params = model_config.get("random_forest", {})
        # If balancing method was 'weights', use 'balanced' class weights
        if class_weight == "balanced":
            params["class_weight"] = "balanced"
            
        logger.info(f"Initializing Random Forest with parameters: {params}")
        model = RandomForestClassifier(random_state=42, **params)
        
    elif model_type == "logistic_regression":
        params = model_config.get("logistic_regression", {})
        c_val = params.get("c_val", 1.0)
        max_iter = params.get("max_iter", 1000)
        
        c_weight = "balanced" if class_weight == "balanced" else None
        logger.info(f"Initializing Logistic Regression with C={c_val}, max_iter={max_iter}, class_weight={c_weight}")
        model = LogisticRegression(C=c_val, max_iter=max_iter, class_weight=c_weight, random_state=42)
        
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
        
    model.fit(X_train, y_train)
    logger.info("Model fitting completed.")
    return model

def save_model(model: Any, model_dir: str, model_name: str) -> None:
    """Saves the trained model to disk."""
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, model_name)
    joblib.dump(model, model_path)
    logger.info(f"Model saved to {model_path}")

def load_model(model_dir: str, model_name: str) -> Any:
    """Loads a trained model from disk."""
    model_path = os.path.join(model_dir, model_name)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at: {model_path}")
    model = joblib.load(model_path)
    logger.info(f"Model loaded successfully from {model_path}")
    return model
