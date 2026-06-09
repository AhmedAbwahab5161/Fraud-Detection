import joblib
from dotenv import load_dotenv
import os
from pathlib import Path 
from logger_setup import get_logger 

logger = get_logger(__name__)

load_dotenv()

models_dir = Path(os.getenv('OUTPUTS_PATH')) / os.getenv('MODEL_NAME')
feature_engineering_dir = Path(os.getenv('OUTPUTS_PATH')) / os.getenv('FEATURE_ENGINEERING_MODEL')

def load_models(): 
    if not os.path.exists(models_dir) or not os.path.exists(feature_engineering_dir) : 
        logger.error(f"File not found: {models_dir} or {feature_engineering_dir}")
        raise FileNotFoundError(f"File not found: {models_dir} or {feature_engineering_dir}")
    
    model = joblib.load(models_dir)
    fe = joblib.load(feature_engineering_dir)
    logger.info(f"Models loaded from {models_dir} and {feature_engineering_dir} successfully") 

    return model , fe 