import pandas as pd
import os

from logger_setup import get_logger
logger = get_logger(__name__)

def merge_data(transaction_path , identity_path):
    if not os.path.exists(transaction_path) or not os.path.exists(identity_path):
        logger.error(f"File not found: {transaction_path} or {identity_path}")
        raise FileNotFoundError(f"File not found: {transaction_path} or {identity_path}") 
    
    
    transaction_df = pd.read_csv(transaction_path)
    identity_df = pd.read_csv(identity_path)
    logger.info(f"data loaded from {transaction_path} and {identity_path}") 
    df = pd.merge(transaction_df, identity_df, how='left', on='TransactionID') 
    logger.info(f"data merged successfully : Shape -> {df.shape}" )

    return df
def convert_dtype(df): 
    for col in df.columns:
        if df[col].dtype == 'float64':
            df[col] = df[col].astype('float32')
        elif df[col].dtype == 'int64':
            df[col] = df[col].astype('int32')
        elif df[col].dtype == 'str':
            df[col] = df[col].astype('category')
        elif df[col].dtype == 'object':
            df[col] = df[col].astype('category') 
    logger.info("Enhancing data types to reduce memory usage successfully")
    return df 

def data_load(transaction_path , identity_path): 
    df = merge_data(transaction_path , identity_path)
    df = convert_dtype(df)
    return df