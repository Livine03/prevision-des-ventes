from fastapi import FastAPI
import joblib
import pandas as pd
import requests
import os

app = FastAPI()

# Télécharger le modèle depuis Hugging Face si absent
MODEL_PATH = "model_sarima.pkl"
MODEL_URL = "https://huggingface.co/livdema/prevision-ventes/resolve/main/model_sarima.pkl"

if not os.path.exists(MODEL_PATH):
    print("Téléchargement du modèle...")
    r = requests.get(MODEL_URL)
    with open(MODEL_PATH, "wb") as f:
        f.write(r.content)
    print("Modèle téléchargé !")

sarima_fit = joblib.load(MODEL_PATH)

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