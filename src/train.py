# ============================================================
# PROYECTO: Clasificador de tumores mamarios mediante
# Random Forest
# ETAPA 4: Entrenamiento y ajuste de hiperparámetros
# ============================================================

import pandas as pd
import joblib
from pathlib import Path

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)
from sklearn.metrics import (
    make_scorer,
    recall_score,
    f1_score
)

from pipeline import create_pipeline


# 1. Cargar los datos
dataset = load_breast_cancer()

X = pd.DataFrame(
    dataset.data,
    columns=dataset.feature_names
)

y = pd.Series(dataset.target, name="diagnostico")


# 2. Separar entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# 3. Crear el pipeline
pipeline = create_pipeline()


# 4. Definir los hiperparámetros que vamos a probar
param_grid = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [None, 10],
    "classifier__min_samples_split": [2, 5],
    "classifier__min_samples_leaf": [1, 2],
    "classifier__max_features": ["sqrt"]
}


# 5. Definir las métricas de selección
scoring = {
    "recall_malignant": make_scorer(
        recall_score,
        pos_label=0
    ),
    "f1_malignant": make_scorer(
        f1_score,
        pos_label=0
    )
}


# 6. Configurar la validación cruzada
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# 7. Configurar la búsqueda de hiperparámetros
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring=scoring,
    refit="recall_malignant",
    cv=cv,
    n_jobs=-1,
    verbose=1
)


# 8. Entrenar y buscar la mejor configuración
print("\n========== INICIO DEL ENTRENAMIENTO ==========")

grid_search.fit(X_train, y_train)


# 9. Mostrar los resultados
print("\n========== RESULTADOS DEL ENTRENAMIENTO ==========")

print("\nMejores hiperparámetros:")
print(grid_search.best_params_)

print(
    "\nMejor recall de la clase maligna "
    "en validación cruzada:"
)
print(f"{grid_search.best_score_:.4f}")


# 10. Obtener el mejor modelo
mejor_modelo = grid_search.best_estimator_

print("\nModelo seleccionado:")
print(mejor_modelo)

# 11. Guardar el mejor pipeline entrenado
ruta_modelo = Path("models/modelo_random_forest.joblib")

joblib.dump(mejor_modelo, ruta_modelo)

print(f"\nModelo guardado en: {ruta_modelo}")

print("\nEntrenamiento y ajuste completados correctamente.")
