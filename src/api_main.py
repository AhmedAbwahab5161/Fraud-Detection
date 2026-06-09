from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import numpy as np
from models_loader import load_models 


app = FastAPI(title="Fraud Detection API") 

prediction_model , fe_transformer = load_models() 
class PredictionInput(BaseModel):
    inputs: dict

@app.post("/predict")
def predict_fraud(payload: PredictionInput):
    df = pd.DataFrame(payload.inputs)
    df = df.replace({None: np.nan})

    X_transformed = fe_transformer.transform(df)
    probabilities = prediction_model.predict_proba(X_transformed)[:, 1]
    predictions = (probabilities > 0.4).astype(int).tolist()

    return {"predictions": predictions}