import pandas as pd
import numpy as np
import joblib
import os
import logging
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.feature_selection import VarianceThreshold
from typing import Tuple, List, Union

logger = logging.getLogger(__name__)

class BankruptcyPreprocessor:
    def __init__(self, scaler_type: str = "robust", variance_threshold: float = 0.01):
        self.scaler_type = scaler_type
        self.variance_threshold = variance_threshold
        
        # Select scaler
        if scaler_type == "robust":
            self.scaler = RobustScaler()
        else:
            self.scaler = StandardScaler()
            
        self.selector = VarianceThreshold(threshold=variance_threshold)
        self.selected_features: List[str] = []
        self.is_fitted = False

    def fit(self, X: pd.DataFrame) -> "BankruptcyPreprocessor":
        """Fits the scaler and feature selector on the training features."""
        # Clean column names (strip whitespace)
        X_clean = X.rename(columns=lambda x: x.strip())
        
        # Fit scaler
        self.scaler.fit(X_clean)
        X_scaled = self.scaler.transform(X_clean)
        
        # Fit variance threshold
        self.selector.fit(X_scaled)
        
        # Capture features that are kept
        support = self.selector.get_support()
        self.selected_features = [col for col, keep in zip(X_clean.columns, support) if keep]
        
        logger.info(f"Preprocessor fitted. Out of {X.shape[1]} original features, {len(self.selected_features)} were selected.")
        self.is_fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transforms features using the fitted scaler and feature selector."""
        if not self.is_fitted:
            raise ValueError("Preprocessor has not been fitted yet.")
            
        X_clean = X.rename(columns=lambda x: x.strip())
        
        # Scale
        X_scaled = self.scaler.transform(X_clean)
        X_scaled_df = pd.DataFrame(X_scaled, columns=X_clean.columns, index=X_clean.index)
        
        # Select features
        X_selected = X_scaled_df[self.selected_features]
        return X_selected

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X).transform(X)

    def save(self, model_dir: str, scaler_name: str, features_name: str) -> None:
        """Serializes the preprocessor components to disk."""
        os.makedirs(model_dir, exist_ok=True)
        scaler_path = os.path.join(model_dir, scaler_name)
        features_path = os.path.join(model_dir, features_name)
        
        joblib.dump(self.scaler, scaler_path)
        joblib.dump(self.selected_features, features_path)
        logger.info(f"Saved scaler to {scaler_path} and selected features list to {features_path}")

    def load(self, model_dir: str, scaler_name: str, features_name: str) -> "BankruptcyPreprocessor":
        """Loads serialized preprocessor components from disk."""
        scaler_path = os.path.join(model_dir, scaler_name)
        features_path = os.path.join(model_dir, features_name)
        
        if not os.path.exists(scaler_path) or not os.path.exists(features_path):
            raise FileNotFoundError("Scaler or selected features file not found. Preprocessor cannot be loaded.")
            
        self.scaler = joblib.load(scaler_path)
        self.selected_features = joblib.load(features_path)
        self.is_fitted = True
        logger.info(f"Loaded scaler and selected features from {model_dir}")
        return self

def balance_training_data(
    X_train: pd.DataFrame, 
    y_train: pd.Series, 
    method: str = "weights"
) -> Tuple[Union[pd.DataFrame, np.ndarray], Union[pd.Series, np.ndarray], Union[str, None]]:
    """
    Handles training data balancing.
    For method='weights', we don't resample the data, but pass a flag indicating
    that the classifier should use class_weight='balanced'.
    For method='smote', we apply SMOTE resampling to output balanced datasets.
    """
    if method == "none" or method == "weights":
        logger.info(f"Data balancing method is set to '{method}'. Training distribution left as-is.")
        return X_train, y_train, "balanced" if method == "weights" else None
        
    elif method == "smote":
        try:
            from imblearn.over_sampling import SMOTE
            smote = SMOTE(random_state=42)
            X_res, y_res = smote.fit_resample(X_train, y_train)
            logger.info(f"Applied SMOTE. Expanded positive class. Resampled shape: {X_res.shape}")
            return X_res, y_res, None
        except ImportError:
            logger.warning("imblearn is not installed. Falling back to class weights.")
            return X_train, y_train, "balanced"
            
    else:
        logger.warning(f"Unknown balancing method '{method}'. Defaulting to no balancing.")
        return X_train, y_train, None
