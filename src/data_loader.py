import pandas as pd
import logging
from sklearn.model_selection import train_test_split
from typing import Tuple, Dict

logger = logging.getLogger(__name__)

def load_data(file_path: str) -> pd.DataFrame:
    """Loads the CSV data and returns a pandas DataFrame."""
    try:
        df = pd.read_csv(file_path)
        logger.info(f"Successfully loaded dataset of shape {df.shape} from {file_path}")
        return df
    except Exception as e:
        logger.error(f"Failed to load dataset from {file_path}: {e}")
        raise e

def validate_schema(df: pd.DataFrame, target_col: str) -> None:
    """Performs basic validation on the dataset schema."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset columns.")
    if df.shape[0] == 0:
        raise ValueError("The loaded dataset is empty.")
    logger.info("Dataset schema validation passed.")

def prepare_train_test_splits(
    df: pd.DataFrame, 
    target_col: str, 
    test_size: float = 0.2, 
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Splits data into train and test splits, stratified by target."""
    validate_schema(df, target_col)
    
    # Strip any leading/trailing spaces from column names to prevent key mismatches
    df = df.rename(columns=lambda x: x.strip())
    cleaned_target_col = target_col.strip()
    
    X = df.drop(cleaned_target_col, axis=1)
    y = df[cleaned_target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state, 
        stratify=y
    )
    
    logger.info(f"Split data into train (shape: {X_train.shape}) and test (shape: {X_test.shape}) sets.")
    return X_train, X_test, y_train, y_test
