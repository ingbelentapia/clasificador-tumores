# ============================================================
# PROYECTO: Clasificador de tumores mamarios mediante
# Random Forest
# ETAPA 2: Exploración del conjunto de datos
# ============================================================

import pandas as pd
from sklearn.datasets import load_breast_cancer

# 1. Cargar el conjunto de datos
dataset = load_breast_cancer()

# 2. Convertir los datos en un DataFrame
df = pd.DataFrame(
    dataset.data,
    columns=dataset.feature_names
)

# 3. Incorporar la variable objetivo
df["diagnostico"] = dataset.target

print("\n========== INFORMACIÓN GENERAL ==========")
print(f"Número de registros: {df.shape[0]}")
print(f"Número de características: {len(dataset.feature_names)}")
print(f"Número total de columnas: {df.shape[1]}")

# 4. Mostrar los nombres de las características
print("\n========== CARACTERÍSTICAS ==========")
for i, nombre in enumerate(dataset.feature_names, start=1):
    print(f"{i}. {nombre}")

# 5. Revisar la distribución de las clases
print("\n========== DISTRIBUCIÓN DE CLASES ==========")

conteo = df["diagnostico"].value_counts().sort_index()

for clase, cantidad in conteo.items():
    nombre = dataset.target_names[clase]
    porcentaje = cantidad / len(df) * 100
    print(
        f"{nombre}: {cantidad} registros "
        f"({porcentaje:.2f}%)"
    )

# 6. Revisar valores faltantes
print("\n========== VALORES FALTANTES ==========")
print(f"Total de valores faltantes: {df.isnull().sum().sum()}")

# 7. Revisar registros duplicados
print("\n========== REGISTROS DUPLICADOS ==========")
print(f"Registros duplicados: {df.duplicated().sum()}")

# 8. Consultar estadísticas descriptivas
print("\n========== ESTADÍSTICAS DESCRIPTIVAS ==========")
print(df.describe().round(2).T)

# 9. Mostrar una muestra de los datos
print("\n========== PRIMEROS CINCO REGISTROS ==========")
print(df.head())
