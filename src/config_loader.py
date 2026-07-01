import os
import yaml
import logging

logger = logging.getLogger(__name__)

def load_config(config_path: str = "config/config.yaml") -> dict:
    """Loads configuration settings from a YAML file."""
    if not os.path.exists(config_path):
        # Check relative to project root or current working dir
        fallback_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), config_path)
        if os.path.exists(fallback_path):
            config_path = fallback_path
        else:
            raise FileNotFoundError(f"Configuration file not found at: {config_path}")
            
    try:
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        logger.info(f"Successfully loaded configuration from {config_path}")
        return config
    except Exception as e:
        logger.error(f"Error loading configuration from {config_path}: {e}")
        raise e
