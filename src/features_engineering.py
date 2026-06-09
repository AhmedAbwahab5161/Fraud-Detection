import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
import yaml
from pathlib import Path
from logger_setup import get_logger 

logger = get_logger(__name__)   

def load_config(config_path="config.yaml"):
    with open(config_path, 'r') as file:
        return yaml.safe_load(file) 
    
class FeatureEngineering(BaseEstimator, TransformerMixin):
    def __init__(self , config_path="config.yaml"):
        self.config_path = config_path 
        self.card_means = None
        self.global_mean = None
        self.rare_addr1 = None  

        config = load_config(self.config_path) 
        logger.info(f"Config loaded from {config_path}")

        self.vendor_map = {}
        for vendor, domains in config['features_engineering']['email_vendors'].items():
            for domain in domains:
                self.vendor_map[domain] = vendor
        logger.info(f"Email vendors loaded from config")
        self.columns = config['features_engineering']['selected_columns'] 
        logger.info(f"Columns will be use for model loaded from config")
    def fit(self, df , y=None):
        
        df = self._create_cardID(df)
        logger.info(f"CardID created from cards columns")

        self.card_means = df.groupby('cardID')['TransactionAmt'].median().to_dict()
        self.global_mean = df['TransactionAmt'].median() 
        logger.info(f"Transaction Amount median calculated for each cardID and global median calculated")

        addr1_counts = df['addr1'].value_counts()
        self.rare_addr1 = addr1_counts[addr1_counts < 500].index  
        logger.info(f"rare values of address 1 calculated") 
        
        return self

    def transform(self, df):
        df = self._create_cardID(df) 
        df['TransactionAmt_to_mean_card'] = df['TransactionAmt'] / \
            df['cardID'].map(self.card_means).fillna(self.global_mean)


        df['Transaction_hour'] = ((df['TransactionDT'] // 3600) % 24).astype('int8')
        df['Transaction_day'] = ((df['TransactionDT'] // (3600 * 24)) % 7).astype('int8') 
        df['IsWeekend'] = (df['Transaction_day'] >= 5).astype(int)
        df['IsNight'] = ((df['Transaction_hour'] >= 22 ) | (df['Transaction_hour'] < 6)).astype(int)  

        df['is_dist1_missing'] = df['dist1'].isna().astype(int)
        df['P_email_vendor'] = df['P_emaildomain'].map(self.vendor_map).fillna('other_provider').astype('category') 
        df['is_emails_match'] = (df['P_emaildomain'].astype(str) == df['R_emaildomain'].astype(str)).astype(int)
        df['is_R_email_missing'] = df['R_emaildomain'].isna().astype(int)

        logger.info(f"Features created successfully")

        df['card6'] = df['card6'].replace({'charge card': 'credit','debit or credit': 'debit'}) 
        df["addr2"] = np.where(df['addr2'] == 87, '87', 'Other') 
        df['addr1'] = df['addr1'].replace(self.rare_addr1, 'Other').astype('category') 

        logger.info(f"rare values replaced successfully")

        cols_to_use = [c for c in self.columns if c in df.columns]
        
        missing_cols = [col for col in self.columns if col not in df.columns and col != 'isFraud']
        if missing_cols:
            logger.error(f"Missing columns: {missing_cols}")
            raise KeyError(f"The following required columns are missing: {missing_cols}")
        
        df = df[cols_to_use]
        logger.info(f"Required columns selected successfully data shape: {df.shape}")
        return df

    def _create_cardID(self, df):
        df["cardID"] = df["card1"].astype(str).fillna("unknown") + "_" +\
               df["card2"].astype(str).fillna("unknown") + "_" +\
               df["card3"].astype(str).fillna("unknown") + "_" +\
               df["card5"].astype(str).fillna("unknown")

        return df