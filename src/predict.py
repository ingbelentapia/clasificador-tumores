
# ============================================================
# PROYECTO: Clasificador de tumores mamarios mediante
# Random Forest
# ETAPA 6: Verificación del modelo guardado
# ============================================================

import joblib
import pandas as pd

from pathlib import Path
from sklearn.datasets import load_breast_cancer


# 1. Cargar el modelo entrenado
ruta_modelo = Path("models/modelo_random_forest.joblib")

modelo = joblib.load(ruta_modelo)

print("\nModelo cargado correctamente.")


# 2. Obtener un registro de prueba
dataset = load_breast_cancer()

X = pd.DataFrame(
    dataset.data,
    columns=dataset.feature_names
)

# Seleccionar una observación de ejemplo
muestra = X.iloc[[0]]


# 3. Realizar una predicción
prediccion = modelo.predict(muestra)[0]

probabilidades = modelo.predict_proba(muestra)[0]


# 4. Interpretar el resultado
nombre_clase = dataset.target_names[prediccion]

print("\n========== RESULTADO DE PREDICCIÓN ==========")

print(f"Diagnóstico predicho: {nombre_clase}")

print("\nProbabilidades estimadas:")

for clase, probabilidad in zip(
    dataset.target_names,
    probabilidades
):
    print(f"{clase}: {probabilidad:.4f}")


print("\nVerificación del modelo completada.")
