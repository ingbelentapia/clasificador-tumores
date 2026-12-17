# ============================================================
# PROYECTO: Clasificador de tumores mamarios mediante
# Random Forest
# ETAPA 9: Pruebas de rendimiento y escalabilidad
# ============================================================

import time
import json
import joblib
import requests
import numpy as np

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from sklearn.datasets import load_breast_cancer


# ------------------------------------------------------------
# CONFIGURACIÓN
# ------------------------------------------------------------

API_URL = "http://127.0.0.1:8000/predict"

NUM_INFERENCIAS = 1000
NUM_SOLICITUDES = 100
NUM_CONCURRENTES = 5

RUTA_MODELO = Path("models/modelo_random_forest.joblib")
RUTA_RESULTADOS = Path("results/metrics/performance_metrics.json")


# ------------------------------------------------------------
# 1. CARGAR LOS DATOS DE PRUEBA
# ------------------------------------------------------------

dataset = load_breast_cancer()

muestra = dataset.data[[0]]
caracteristicas = muestra[0].tolist()

datos_api = {
    "features": caracteristicas
}


# ------------------------------------------------------------
# 2. MEDIR EL TIEMPO DE CARGA DEL MODELO
# ------------------------------------------------------------

inicio_carga = time.perf_counter()

modelo = joblib.load(RUTA_MODELO)

tiempo_carga = time.perf_counter() - inicio_carga

print("\n========== TIEMPO DE CARGA ==========")
print(f"Tiempo de carga: {tiempo_carga:.6f} segundos")


# ------------------------------------------------------------
# 3. MEDIR EL TIEMPO DE INFERENCIA LOCAL
# ------------------------------------------------------------

# Calentamiento inicial: no se incluye en la medición
for _ in range(10):
    modelo.predict(muestra)

tiempos_inferencia = []

for _ in range(NUM_INFERENCIAS):

    inicio = time.perf_counter()

    modelo.predict(muestra)

    fin = time.perf_counter()

    tiempos_inferencia.append(fin - inicio)

promedio_inferencia = float(
    np.mean(tiempos_inferencia)
)

print("\n========== INFERENCIA LOCAL ==========")
print(f"Repeticiones: {NUM_INFERENCIAS}")
print(f"Tiempo promedio: {promedio_inferencia:.6f} segundos")
print(
    f"Tiempo promedio: "
    f"{promedio_inferencia * 1000:.4f} milisegundos"
)


# ------------------------------------------------------------
# 4. VERIFICAR QUE LA API ESTÉ DISPONIBLE
# ------------------------------------------------------------

print("\n========== VERIFICACIÓN DE API ==========")

respuesta_health = requests.get(
    "http://127.0.0.1:8000/health",
    timeout=10
)

respuesta_health.raise_for_status()

print("API disponible correctamente.")


# ------------------------------------------------------------
# 5. MEDIR SOLICITUDES SECUENCIALES
# ------------------------------------------------------------

def enviar_solicitud():

    inicio = time.perf_counter()

    respuesta = requests.post(
        API_URL,
        json=datos_api,
        timeout=15
    )

    respuesta.raise_for_status()

    fin = time.perf_counter()

    return fin - inicio


# Calentamiento de la API
for _ in range(5):
    enviar_solicitud()

tiempos_secuenciales = []

inicio_secuencial = time.perf_counter()

for _ in range(NUM_SOLICITUDES):
    tiempos_secuenciales.append(enviar_solicitud())

fin_secuencial = time.perf_counter()

duracion_secuencial = fin_secuencial - inicio_secuencial

latencia_promedio = float(
    np.mean(tiempos_secuenciales)
)

latencia_p95 = float(
    np.percentile(tiempos_secuenciales, 95)
)

throughput_secuencial = (
    NUM_SOLICITUDES / duracion_secuencial
)

print("\n========== SOLICITUDES SECUENCIALES ==========")
print(f"Solicitudes completadas: {NUM_SOLICITUDES}")
print(f"Tiempo total: {duracion_secuencial:.4f} segundos")
print(f"Latencia promedio: {latencia_promedio * 1000:.4f} ms")
print(f"Latencia P95: {latencia_p95 * 1000:.4f} ms")
print(f"Throughput: {throughput_secuencial:.2f} solicitudes/segundo")


# ------------------------------------------------------------
# 6. MEDIR SOLICITUDES CONCURRENTES
# ------------------------------------------------------------

tiempos_concurrentes = []

inicio_concurrente = time.perf_counter()

with ThreadPoolExecutor(
    max_workers=NUM_CONCURRENTES
) as executor:

    resultados = list(
        executor.map(
            lambda _: enviar_solicitud(),
            range(NUM_SOLICITUDES)
        )
    )

    tiempos_concurrentes.extend(resultados)

fin_concurrente = time.perf_counter()

duracion_concurrente = fin_concurrente - inicio_concurrente

latencia_concurrente = float(
    np.mean(tiempos_concurrentes)
)

latencia_p95_concurrente = float(
    np.percentile(tiempos_concurrentes, 95)
)

throughput_concurrente = (
    NUM_SOLICITUDES / duracion_concurrente
)

print("\n========== SOLICITUDES CONCURRENTES ==========")
print(f"Solicitudes completadas: {NUM_SOLICITUDES}")
print(f"Usuarios concurrentes: {NUM_CONCURRENTES}")
print(f"Tiempo total: {duracion_concurrente:.4f} segundos")
print(f"Latencia promedio: {latencia_concurrente * 1000:.4f} ms")
print(f"Latencia P95: {latencia_p95_concurrente * 1000:.4f} ms")
print(f"Throughput: {throughput_concurrente:.2f} solicitudes/segundo")


# ------------------------------------------------------------
# 7. GUARDAR LOS RESULTADOS
# ------------------------------------------------------------

resultados_finales = {
    "modelo": {
        "tiempo_carga_segundos": tiempo_carga,
        "inferencias_locales": NUM_INFERENCIAS,
        "tiempo_promedio_inferencia_segundos": promedio_inferencia,
        "tiempo_promedio_inferencia_ms": promedio_inferencia * 1000
    },
    "api_secuencial": {
        "solicitudes": NUM_SOLICITUDES,
        "tiempo_total_segundos": duracion_secuencial,
        "latencia_promedio_ms": latencia_promedio * 1000,
        "latencia_p95_ms": latencia_p95 * 1000,
        "throughput_solicitudes_segundo": throughput_secuencial
    },
    "api_concurrente": {
        "solicitudes": NUM_SOLICITUDES,
        "usuarios_concurrentes": NUM_CONCURRENTES,
        "tiempo_total_segundos": duracion_concurrente,
        "latencia_promedio_ms": latencia_concurrente * 1000,
        "latencia_p95_ms": latencia_p95_concurrente * 1000,
        "throughput_solicitudes_segundo": throughput_concurrente
    }
}

RUTA_RESULTADOS.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(
    RUTA_RESULTADOS,
    "w",
    encoding="utf-8"
) as archivo:

    json.dump(
        resultados_finales,
        archivo,
        indent=4,
        ensure_ascii=False
    )

print("\n========== PRUEBAS COMPLETADAS ==========")
print(f"Resultados guardados en: {RUTA_RESULTADOS}")
