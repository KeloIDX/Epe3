from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI()

# Cargar modelo
modelo = joblib.load("modelo.pkl")

@app.get("/")
def home():
    return {"mensaje": "API de predicción funcionando"}

@app.post("/predict")
def predict(data: dict):
    df = pd.DataFrame([data])
    
    # Convertir tipo_disco manualmente
    if df["tipo_disco"][0] == "SSD":
        df["tipo_disco"] = 1
    else:
        df["tipo_disco"] = 0

    pred = modelo.predict(df)

    resultado = "Alto riesgo de falla" if pred[0] == 1 else "Bajo riesgo de falla"

    return {"resultado": resultado}