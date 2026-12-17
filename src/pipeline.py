# ============================================================
# PROYECTO: Clasificador de tumores mamarios mediante
# Random Forest
# ETAPA 3: Construcción del pipeline
# ============================================================

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier


def create_pipeline():

    pipeline = Pipeline(steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "classifier",
            RandomForestClassifier(
                random_state=42,
                n_jobs=-1
            )
        )
    ])

    return pipeline


# Crear el pipeline
modelo_pipeline = create_pipeline()

# Mostrar su estructura
print("\n========== ESTRUCTURA DEL PIPELINE ==========")
print(modelo_pipeline)

print("\nPipeline construido correctamente.")
