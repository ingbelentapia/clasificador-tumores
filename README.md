# Sistema inteligente de clasificación de tumores mamarios mediante Random Forest

## 1. Descripción del proyecto

Este proyecto desarrolla un prototipo académico de clasificación de tumores mamarios mediante un modelo de aprendizaje automático Random Forest.

Utiliza el conjunto de datos Breast Cancer Wisconsin Diagnostic, disponible en Scikit-learn, compuesto por 569 registros y 30 características numéricas.

El sistema clasifica las características recibidas en dos categorías:
- Malignant (maligno).
- Benign (benigno).

El modelo se integra mediante una API REST desarrollada con FastAPI y una interfaz web construida con Streamlit.

**Aviso:** Este proyecto tiene fines exclusivamente académicos. No constituye una herramienta de diagnóstico médico ni sustituye la valoración de profesionales de la salud.

## 2. Objetivo

Diseñar, entrenar, evaluar e integrar un modelo inteligente mediante un pipeline de aprendizaje automático, una API REST y una interfaz web, considerando su rendimiento y posibilidades de despliegue.

## 3. Tecnologías utilizadas

- Python 3.15.2
- NumPy
- pandas
- Scikit-learn
- Random Forest
- Joblib
- FastAPI
- Uvicorn
- Streamlit
- Matplotlib
- Requests

## 4. Arquitectura del sistema

El sistema está integrado por los siguientes componentes:

1. Preparación y exploración del conjunto de datos.
2. Pipeline de procesamiento y clasificación.
3. Entrenamiento y ajuste de hiperparámetros.
4. Evaluación del modelo.
5. Serialización del modelo mediante Joblib.
6. API REST con FastAPI.
7. Interfaz web con Streamlit.
8. Pruebas de rendimiento y escalabilidad.

## 5. Estructura del proyecto

```text
clasificador_tumores/
│
├── api/
│   └── main.py
│
├── data/
│   └── README.md
│
├── frontend/
│   └── app.py
│
├── models/
│   └── modelo_random_forest.joblib
│
├── results/
│   ├── evidencias/
│   ├── figures/
│   └── metrics/
│
├── src/
│   ├── train.py
│   ├── pipeline.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── performance_test.py
│   └── explore_data.py
│
├── .gitignore
├── .python-version
├── README.md
└── requirements.txt
```

## 6. Instalación y ejecución local

### Requisitos

- Python 3.15.2
- pip

### Instalar dependencias

```bash
python -m pip install -r requirements.txt
```

### Ejecutar la API

```bash
python -m uvicorn api.main:app --reload
```

Documentación interactiva:

http://127.0.0.1:8000/docs

### Ejecutar la interfaz web

En otra terminal:

```bash
python -m streamlit run frontend/app.py
```

Interfaz local:

http://localhost:8501

## 7. Resultados de evaluación

El modelo obtuvo los siguientes resultados sobre el conjunto de prueba:

| Métrica | Resultado |
|---|---:|
| Accuracy | 95.61 % |
| Precision (maligno) | 95.12 % |
| Recall (maligno) | 92.86 % |
| F1-score (maligno) | 93.98 % |

Matriz de confusión:

```text
[[39  3]
 [ 2 70]]
```

Se identificaron tres falsos negativos en la clase maligna, aspecto relevante para el análisis de riesgos y limitaciones del prototipo.

## 8. Pruebas de rendimiento

Se realizaron pruebas locales de inferencia y solicitudes HTTP:

- 1,000 inferencias locales.
- 100 solicitudes secuenciales.
- 100 solicitudes concurrentes con cinco trabajadores.

Los resultados detallados se encuentran en:

`results/metrics/performance_metrics.json`

## 9. Consideraciones éticas y limitaciones

- El sistema utiliza características numéricas, no imágenes médicas.
- Las predicciones dependen de los datos y del modelo entrenado.
- Las probabilidades generadas no representan certeza clínica.
- El modelo presentó falsos negativos durante la evaluación.
- El prototipo no debe utilizarse para diagnóstico ni decisiones médicas.
- Los resultados corresponden al conjunto de datos empleado y no garantizan el mismo desempeño en otras poblaciones.

## 10. Autores y contexto académico

Proyecto desarrollado como parte de la asignatura Aprendizaje Automático Avanzado, correspondiente a la Maestría en Inteligencia Artificial.
