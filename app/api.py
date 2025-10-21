from fastapi import FastAPI, UploadFile, File, HTTPException
import pandas as pd
import joblib
from src.inference import predict
from typing import List
import os

app = FastAPI(title="Smart Churn Detection API", version="1.0.0")

MODEL_PATH = "model/best_model.pkl"
TRANSFORMER_PATH = "model/transformer.pkl"

@app.get("/")
def home():
    return {"message": "Smart Churn Detection API is running"}

@app.post("/predict_csv")
async def predict_csv(file: UploadFile = File(...)):
    try:
        df = pd.read_csv(file.file)
        if df.empty:
            raise HTTPException(status_code=400, detail="Uploaded CSV is empty")
        preds = predict(df, model_path=MODEL_PATH, transformer_path=TRANSFORMER_PATH)
        df["prediction"] = preds
        return {"predictions": df.to_dict(orient="records")}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict_row")
def predict_row(data: dict):
    try:
        df = pd.DataFrame([data])
        preds = predict(df, model_path=MODEL_PATH, transformer_path=TRANSFORMER_PATH)
        return {"prediction": int(preds[0])}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
