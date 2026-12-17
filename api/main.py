# ============================================================
# PROYECTO: Clasificador de tumores mamarios mediante
# Random Forest
# ETAPA 7: Desarrollo de API REST con FastAPI
# ============================================================

from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sklearn.datasets import load_breast_cancer


# 1. Obtener las características del conjunto de datos
dataset = load_breast_cancer()
feature_names = list(dataset.feature_names)
target_names = list(dataset.target_names)


# 2. Cargar el modelo entrenado
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "modelo_random_forest.joblib"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"No se encontró el modelo en: {MODEL_PATH}"
    )

modelo = joblib.load(MODEL_PATH)


# 3. Crear la aplicación FastAPI
app = FastAPI(
    title="API - Clasificador de Tumores Mamarios",
    description=(
        "API académica para clasificar características "
        "numéricas de tumores mamarios mediante Random Forest. "
        "No es una herramienta de diagnóstico médico."
    ),
    version="1.0.0"
)


# 4. Definir la estructura de los datos de entrada
class PredictionRequest(BaseModel):
    features: list[float] = Field(
        ...,
        min_length=30,
        max_length=30,
        description=(
            "Lista de 30 características numéricas "
            "en el orden establecido por el conjunto de datos."
        )
    )


# 5. Endpoint principal
@app.get("/")
def home():
    return {
        "mensaje": "API del Clasificador de Tumores Mamarios",
        "estado": "Activa",
        "documentacion": "/docs"
    }


# 6. Endpoint para verificar el estado de la API
@app.get("/health")
def health():
    return {
        "estado": "Funcionando",
        "modelo_cargado": True
    }


# 7. Endpoint para realizar predicciones
@app.post("/predict")
def predict(request: PredictionRequest):

    try:
        # Convertir los datos recibidos en un DataFrame
        datos = pd.DataFrame(
            [request.features],
            columns=feature_names
        )

        # Obtener la predicción
        prediccion = int(modelo.predict(datos)[0])

        # Obtener las probabilidades
        probabilidades = modelo.predict_proba(datos)[0]

        # Preparar las probabilidades por clase
        probabilidades_resultado = {
            target_names[i]: round(float(probabilidades[i]), 4)
            for i in range(len(target_names))
        }

        # Preparar la respuesta
        return {
            "prediccion": target_names[prediccion],
            "codigo_clase": prediccion,
            "probabilidades": probabilidades_resultado,
            "advertencia": (
                "Resultado generado por un prototipo académico. "
                "No constituye un diagnóstico médico."
            )
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Error al realizar la predicción: {str(error)}"
        )
