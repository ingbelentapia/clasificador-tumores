# ============================================================
# PROYECTO: Clasificador de tumores mamarios mediante
# Random Forest
# ETAPA 5: Evaluación del modelo
# ============================================================

import joblib
import json
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# 1. Cargar el conjunto de datos
dataset = load_breast_cancer()

X = pd.DataFrame(
    dataset.data,
    columns=dataset.feature_names
)

y = pd.Series(dataset.target, name="diagnostico")


# 2. Reproducir exactamente la división original
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# 3. Cargar el pipeline entrenado
ruta_modelo = Path("models/modelo_random_forest.joblib")

modelo = joblib.load(ruta_modelo)


# 4. Realizar predicciones sobre los datos de prueba
y_pred = modelo.predict(X_test)


# 5. Calcular las métricas generales
accuracy = accuracy_score(y_test, y_pred)

precision_malignant = precision_score(
    y_test, y_pred, pos_label=0
)

recall_malignant = recall_score(
    y_test, y_pred, pos_label=0
)

f1_malignant = f1_score(
    y_test, y_pred, pos_label=0
)


# 6. Mostrar resultados
print("\n========== EVALUACIÓN DEL MODELO ==========")

print(f"Accuracy: {accuracy:.4f}")
print(f"Precision (maligno): {precision_malignant:.4f}")
print(f"Recall (maligno): {recall_malignant:.4f}")
print(f"F1-score (maligno): {f1_malignant:.4f}")


# 7. Mostrar el reporte de clasificación
print("\n========== REPORTE DE CLASIFICACIÓN ==========")

print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Maligno", "Benigno"],
        zero_division=0
    )
)


# 8. Calcular la matriz de confusión
matriz = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

print("\n========== MATRIZ DE CONFUSIÓN ==========")
print(matriz)

# La clase 0 (maligno) es nuestra clase positiva de interés.
# La clase 1 (benigno) es nuestra clase negativa.

tp_malignant = matriz[0, 0]
fn_malignant = matriz[0, 1]
fp_malignant = matriz[1, 0]
tn_malignant = matriz[1, 1]

print("\n========== INTERPRETACIÓN DE LA MATRIZ ==========")
print(f"Verdaderos positivos (malignos): {tp_malignant}")
print(f"Falsos negativos (malignos): {fn_malignant}")
print(f"Falsos positivos (benignos): {fp_malignant}")
print(f"Verdaderos negativos (benignos): {tn_malignant}")


# 9. Guardar la matriz de confusión como imagen
ruta_figuras = Path("results/figures")
ruta_figuras.mkdir(parents=True, exist_ok=True)

disp = ConfusionMatrixDisplay(
    confusion_matrix=matriz,
    display_labels=["Maligno", "Benigno"]
)

disp.plot(cmap="Blues", values_format="d")

plt.title("Matriz de confusión - Random Forest")
plt.tight_layout()

plt.savefig(
    ruta_figuras / "matriz_confusion.png",
    dpi=300
)

plt.close()


# 10. Guardar las métricas en un archivo JSON
ruta_metricas = Path("results/metrics")
ruta_metricas.mkdir(parents=True, exist_ok=True)

resultados = {
    "accuracy": float(accuracy),
    "precision_malignant": float(precision_malignant),
    "recall_malignant": float(recall_malignant),
    "f1_malignant": float(f1_malignant),
    "true_positives_malignant": int(tp_malignant),
    "false_negatives_malignant": int(fn_malignant),
    "false_positives_benign": int(fp_malignant),
    "true_negatives_benign": int(tn_malignant)
}

with open(
    ruta_metricas / "evaluation_metrics.json",
    "w",
    encoding="utf-8"
) as archivo:
    json.dump(resultados, archivo, indent=4, ensure_ascii=False)


print("\nResultados guardados correctamente.")
print("Imagen: results/figures/matriz_confusion.png")
print("Métricas: results/metrics/evaluation_metrics.json")
