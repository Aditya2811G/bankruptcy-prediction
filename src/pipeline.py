import os
import json
import logging
from src.config_loader import load_config
from src.data_loader import load_data, prepare_train_test_splits
from src.preprocessor import BankruptcyPreprocessor, balance_training_data
from src.model import train_model, save_model
from src.evaluation import evaluate_predictions, generate_evaluation_plots, generate_shap_plots

# Setup logging configuration
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join("logs", "pipeline.log"), mode="w")
    ]
)
logger = logging.getLogger(__name__)

def run_training_pipeline(config_path: str = "config/config.yaml") -> dict:
    """Executes the full machine learning training and evaluation pipeline."""
    logger.info("Starting corporate bankruptcy prediction pipeline execution...")
    
    # 1. Load config
    config = load_config(config_path)
    data_config = config["data"]
    preprocess_config = config["preprocessing"]
    model_config = config["model"]
    paths_config = config["paths"]
    
    # 2. Load dataset
    df = load_data(data_config["raw_path"])
    
    # 3. Train-test split
    X_train_raw, X_test_raw, y_train, y_test = prepare_train_test_splits(
        df=df,
        target_col=data_config["target_col"],
        test_size=data_config["test_size"],
        random_state=data_config["random_state"]
    )
    
    # 4. Fit & transform preprocessor
    preprocessor = BankruptcyPreprocessor(
        scaler_type=preprocess_config.get("scaler", "robust"),
        variance_threshold=preprocess_config.get("variance_threshold", 0.01)
    )
    X_train_scaled = preprocessor.fit_transform(X_train_raw)
    X_test_scaled = preprocessor.transform(X_test_raw)
    
    # Save preprocessor artifacts
    preprocessor.save(
        model_dir=paths_config["model_dir"],
        scaler_name=paths_config["scaler_name"],
        features_name=paths_config["features_name"]
    )
    
    # 5. Handle class imbalance
    X_train_bal, y_train_bal, class_weight = balance_training_data(
        X_train=X_train_scaled,
        y_train=y_train,
        method=preprocess_config.get("balance_method", "weights")
    )
    
    # 6. Train model
    model = train_model(
        X_train=X_train_bal,
        y_train=y_train_bal,
        model_config=model_config,
        class_weight=class_weight
    )
    
    # Save model artifact
    save_model(
        model=model,
        model_dir=paths_config["model_dir"],
        model_name=paths_config["model_name"]
    )
    
    # 7. Evaluate model
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    
    metrics = evaluate_predictions(y_test, y_pred, y_prob)
    
    # Generate charts
    report_dir = paths_config.get("report_dir", "reports")
    generate_evaluation_plots(y_test, y_prob, report_dir)
    generate_shap_plots(model, X_train_scaled, X_test_scaled, report_dir)
    
    # Save metrics JSON
    metrics_path = os.path.join(report_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)
        
    logger.info(f"Pipeline executed successfully. Performance summary saved to {metrics_path}")
    return metrics

if __name__ == "__main__":
    run_training_pipeline()
