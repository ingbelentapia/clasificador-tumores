# ============================================================
# PROYECTO: Clasificador de tumores mamarios mediante
# Random Forest
# ETAPA 8: Interfaz web con Streamlit
# ============================================================

import os
import streamlit as st
import requests

from sklearn.datasets import load_breast_cancer


# 1. Configuración de la página
st.set_page_config(
    page_title="Clasificador de Tumores Mamarios",
    page_icon="🔬",
    layout="wide"
)

# Dirección de nuestra API
API_URL = os.getenv(
    "API_URL",
    "https://clasificador-tumores-api.onrender.com/predict"
)


# 2. Cargar los nombres de las características
dataset = load_breast_cancer()
feature_names = dataset.feature_names

# Registro de ejemplo para facilitar la demostración
example_values = dataset.data[0]


# 3. Encabezado de la aplicación
st.title("Sistema de Clasificación de Tumores Mamarios")

st.write(
    "Prototipo académico que utiliza un modelo "
    "Random Forest para clasificar características "
    "numéricas asociadas a tumores mamarios."
)

st.warning(
    "Esta aplicación tiene fines exclusivamente académicos. "
    "No constituye una herramienta de diagnóstico médico "
    "ni sustituye la valoración de profesionales de la salud."
)

st.divider()


# 4. Formulario de entrada
st.subheader("Características de entrada")

st.write(
    "Introduce las 30 características numéricas. "
    "Los campos comienzan con valores de una observación "
    "de demostración del conjunto de datos. Puedes modificarlos."
)

input_values = []

with st.form("formulario_prediccion"):

    # Agrupar las características por tipo
    groups = {
        "Características promedio (mean)": [
            i for i, name in enumerate(feature_names)
            if name.startswith("mean ")
        ],
        "Características de error (error)": [
            i for i, name in enumerate(feature_names)
            if name.endswith("error")
        ],
        "Características de peor valor (worst)": [
            i for i, name in enumerate(feature_names)
            if name.startswith("worst ")
        ]
    }

    # Crear los campos numéricos
    for group_name, indices in groups.items():

        st.markdown(f"#### {group_name}")

        columns = st.columns(2)

        for position, index in enumerate(indices):

            with columns[position % 2]:

                value = st.number_input(
                    label=feature_names[index],
                    value=float(example_values[index]),
                    format="%.5f",
                    key=f"feature_{index}"
                )

                input_values.append((index, value))

    # Ordenar los valores para respetar
    # el orden original de las 30 características
    input_values = [
        value for index, value in sorted(input_values)
    ]

    submitted = st.form_submit_button(
        "Clasificar características",
        type="primary",
        use_container_width=True
    )


# 5. Enviar los datos a la API
if submitted:

    try:

        with st.spinner("Procesando la solicitud..."):

            response = requests.post(
                API_URL,
                json={"features": input_values},
                timeout=120
            )

            response.raise_for_status()

            resultado = response.json()

        # 6. Mostrar la predicción
        st.divider()
        st.subheader("Resultado de la clasificación")

        prediccion = resultado["prediccion"]

        if prediccion == "malignant":

            st.warning(
                "Clasificación del modelo: MALIGNO"
            )

        else:

            st.success(
                "Clasificación del modelo: BENIGNO"
            )

        st.write("**Probabilidades estimadas por el modelo:**")

        probabilidades = resultado["probabilidades"]

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Maligno",
                f"{probabilidades['malignant'] * 100:.2f}%"
            )

            st.progress(
                probabilidades["malignant"]
            )

        with col2:
            st.metric(
                "Benigno",
                f"{probabilidades['benign'] * 100:.2f}%"
            )

            st.progress(
                probabilidades["benign"]
            )

        st.caption(resultado["advertencia"])

    except requests.exceptions.RequestException as error:

        st.error(
            "No fue posible comunicarse con la API. "
            "Verifica que FastAPI esté funcionando."
        )

        st.code(str(error))

    except (KeyError, ValueError) as error:

        st.error(
            f"No fue posible interpretar la respuesta: {error}"
        )


# 7. Información técnica
st.divider()

st.caption(
    "Modelo: Random Forest | "
    "Datos: Breast Cancer Wisconsin Diagnostic | "
    "API: FastAPI"
)
