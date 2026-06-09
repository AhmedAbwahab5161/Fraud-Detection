import pandas as pd
import numpy as np
import mlflow 
from mlflow.tracking import MlflowClient 

from dotenv import load_dotenv
import os
from pathlib import Path 
import joblib 

import yaml
from create_pipeline import full_pipeline

from sklearn.metrics import roc_auc_score , recall_score , precision_score , f1_score 
import argparse
from logger_setup import get_logger 

logger = get_logger("train_model")    


data_train_path = Path(os.getenv('PROCEED_DATA_PATH')) / os.getenv('DATA_TRAIN')
data_test_path = Path(os.getenv('PROCEED_DATA_PATH')) / os.getenv('DATA_TEST')

def train(config_file): 
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)  
    
    logger.info("Start Training Model")
    logger.info("Load Configuration File Successfully")

    mlflow.set_tracking_uri("http://127.0.0.1:5000") 
    final_experiment = mlflow.set_experiment(f"{config['model']['name']}")

    logger.info("loading training data... ")
    df = pd.read_csv(data_train_path) 

    x_train = df.drop('isFraud', axis=1)
    y_train = df['isFraud']     
    logger.info(f"training data loaded successfully with shape : {df.shape}") 

    logger.info("loading testing data... ")
    df_test = pd.read_csv(data_test_path) 

    x_test = df_test.drop('isFraud', axis=1) 
    y_test = df_test['isFraud']     
    logger.info(f"testing data loaded successfully with shape : {df_test.shape}")  

    final_pipeline = full_pipeline(config) 
    with mlflow.start_run(experiment_id= final_experiment.experiment_id, run_name=f"model_{config['model']['best_model']}") :
        final_pipeline.fit(x_train, y_train)
        logger.info("Model Training Successfully") 

        y_pred_probability = final_pipeline.predict_proba(x_test)[:, 1]
        roc = roc_auc_score(y_test, y_pred_probability)  
        
        y_pred_custom = (y_pred_probability >= 0.4).astype(int)

        recall = recall_score(y_test, y_pred_custom)
        precision = precision_score(y_test, y_pred_custom)
        f1 = f1_score(y_test, y_pred_custom)

        scores = {"ROC-Score" : roc , "Recall-Score" : recall , "Precision-Score" : precision , "F1-Score":f1} 
        logger.info(f"Performance of model on test data {scores}") 

        mlflow.log_params(config['model']['parameters'])
        mlflow.log_metrics(scores) 

        input_sample = x_train.head(5) 
        mlflow.sklearn.log_model(sk_model= final_pipeline, 
                                input_example= input_sample , 
                                artifact_path="final_model" , )
        
        client = MlflowClient() 
        try:
            client.create_registered_model(config['model']['name'])
        except mlflow.exceptions.RestException:
            pass

        model_version = client.create_model_version(
            name=config['model']['name'],
            source= f"runs:/{mlflow.active_run().info.run_id}/final_model",
            run_id=mlflow.active_run().info.run_id 
        )

        client.set_registered_model_alias(
            name=config['model']['name'],
            version= str(model_version.version) ,
            alias = "Challenger"
        )
       
        description = (
            f"Model for predicting the fraudulent transactions.\n"
            f"Use model : {config['model']['best_model']}\n"
            )
        client.update_registered_model(name=config['model']['name'], description=description)  

        logger.info("Model Register to Mlflow Successfully")

        model_dir = Path(os.getenv("OUTPUTS_PATH"))
        model_dir.mkdir(exist_ok=True)
        model_file_path = model_dir / os.getenv("MODEL_NAME")
        joblib.dump(final_pipeline, model_file_path)

        logger.info(f"Model Save locally Successfully in path : {model_file_path}") 


if __name__ == "__main__": 
    args = argparse.ArgumentParser(description='Train Model')
    args.add_argument('--config_file', type=str, default='config_model.yaml', help='Path to the configuration file for model')
    args = args.parse_args()
    train(config_file=args.config_file)