import logging
from dotenv import load_dotenv
import os
from pathlib import Path 

load_dotenv()

log_dir = Path(os.getenv('LOGS_PATH')) 
log_dir.mkdir(parents=True, exist_ok=True)
log_file = log_dir / os.getenv('LOG_FILE_NAME')

def get_logger(name):
    
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    if not logger.handlers:
    
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)        
        logger.addHandler(file_handler)

    return logger