import pandas as pd
import os 
from pathlib import Path
from dotenv import load_dotenv
from data_loader import data_load
from features_engineering import FeatureEngineering 
import joblib
import warnings
warnings.filterwarnings('ignore')
import argparse


load_dotenv() 

TRANSACTION_FILE = Path(os.getenv('ORIGINAL_DATA_PATH')) / os.getenv('TRANSACTION_FILE') 
IDENTITY_FILE = Path(os.getenv('ORIGINAL_DATA_PATH')) / os.getenv('IDENTITY_FILE')

PROCEES_DATA_PATH = Path(os.getenv('PROCEED_DATA_PATH'))  
PROCEES_DATA_PATH.mkdir(parents=True, exist_ok=True)

FILE_TRAIN = os.getenv('DATA_TRAIN') 
FILE_TEST = os.getenv('DATA_TEST') 

train_file_path = PROCEES_DATA_PATH / FILE_TRAIN  
test_file_path = PROCEES_DATA_PATH / FILE_TEST  

OUTPUTS_PATH = Path(os.getenv('OUTPUTS_PATH'))  
OUTPUTS_PATH.mkdir(parents=True, exist_ok=True) 

feature_engineering_file_path = OUTPUTS_PATH / os.getenv('FEATURE_ENGINEERING_MODEL')

argparser = argparse.ArgumentParser()
argparser.add_argument('--config_path' , type=str , default='./src/config.yaml' , help='path to config file for feature engineering')
args = argparser.parse_args()   

if __name__ == "__main__": 
    data = data_load(TRANSACTION_FILE , IDENTITY_FILE) 
    data.sort_values(by='TransactionID' , inplace=True) 
    
    split_time = data['TransactionDT'].quantile(0.8) 

    train_data = data[data['TransactionDT'] <= split_time]
    test_data = data[data['TransactionDT'] > split_time]

    fe = FeatureEngineering(config_path = args.config_path) 

    train_data = fe.fit_transform(train_data)

    test_data = fe.transform(test_data) 
    test_data.reset_index(drop=True, inplace=True)  

    train_data.to_csv(train_file_path , index=False)
    test_data.to_csv(test_file_path , index=False)    

    joblib.dump(fe , feature_engineering_file_path) 