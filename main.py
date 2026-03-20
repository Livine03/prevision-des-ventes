from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI()

sarima_fit = joblib.load("model_sarima.pkl")

@app.get("/")
def home():
    return {"message": "API Prévision de Ventes opérationnelle"}

@app.get("/predict")
def predict(n_weeks: int = 13):
    forecast = sarima_fit.forecast(steps=n_weeks)
    
    result = pd.DataFrame({
        "semaine": forecast.index.astype(str),
        "ventes_prevues": forecast.values.round(2)
    })
    
    return result.to_dict(orient="records")