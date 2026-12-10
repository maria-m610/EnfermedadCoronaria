import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ------------------------------------------------------------------ configuración de la página
st.set_page_config(page_title="Riesgo de enfermedad coronaria", page_icon="🫀", layout="centered")

NUMERICAS_ORDEN = ["age", "cigsPerDay", "totChol", "sysBP", "diaBP", "BMI", "heartRate", "glucose"]


# ------------------------------------------------------------------ 1. cargar el modelo serializado (con caché)
@st.cache_resource
def cargar_recursos():
    pipeline = joblib.load("modelo_final_pipeline.joblib")       # imputación KNN + estandarización + regresión logística
    with open("metadata_modelo.json", encoding="utf-8") as f:
        meta = json.load(f)
    return pipeline, meta


try:
    pipeline, meta = cargar_recursos()
except Exception as e:
    st.error(f"No se pudo cargar el modelo. Revisa que los archivos .joblib y .json estén en el repositorio y que las versiones "
             f"de requirements.txt sean las del entrenamiento. Detalle: {e}")
    st.stop()

VARIABLES = meta["variables_entrada"]                                        # orden de columnas del modelo
RANGOS = {k: (int(v[0]), int(v[1])) for k, v in meta["rangos_validos"].items()}
NUM_MODELO = [v for v in NUMERICAS_ORDEN if v in VARIABLES]
COLS_MODELO = NUM_MODELO + [v for v in VARIABLES if v not in NUM_MODELO]     # orden con el que sale del preprocesador
modelo = pipeline.named_steps["modelo"]
prep = pipeline.named_steps["preprocesamiento"]


def nivel_de_riesgo(p):
    if p < 0.35:
        return "Bajo"
    if p < 0.50:
        return "Moderado"
    if p < 0.65:
        return "Alto"
    return "Muy alto"


# ------------------------------------------------------------------ encabezado
st.title("🫀 Predicción del riesgo de enfermedad coronaria a 10 años")
st.write("Aplicación basada en el **Estudio del Corazón de Framingham**. Un modelo de **regresión logística** estima la probabilidad de que un "
         "paciente desarrolle enfermedad coronaria (EC) en los próximos 10 años a partir de los datos de su examen inicial.")
st.caption("Proyecto académico de Análisis de Datos con IA · No reemplaza una evaluación médica.")

tab_pred, tab_modelo = st.tabs(["🩺 Predicción", "📊 Sobre el modelo"])

# ------------------------------------------------------------------ 2. formulario
with tab_pred:
    st.header("Datos del paciente")
    with st.form("form_paciente"):
        col1, col2 = st.columns(2)
        with col1:
            sexo = st.selectbox("Sexo", ["Mujer", "Hombre"])
            edad = st.number_input("Edad (años)", min_value=RANGOS["age"][0], max_value=RANGOS["age"][1], value=55, step=1)
            colesterol = st.number_input("Colesterol total (mg/dL)", min_value=RANGOS["totChol"][0], max_value=RANGOS["totChol"][1], value=230, step=1)
            presion = st.number_input("Presión arterial sistólica (mmHg)", min_value=RANGOS["sysBP"][0], max_value=RANGOS["sysBP"][1], value=130, step=1)
        with col2:
            hipertension = st.selectbox("Antecedente de hipertensión", ["No", "Sí"])
            diabetes = st.selectbox("Diabetes", ["No", "Sí"])
            glucosa = st.number_input("Glucosa (mg/dL)", min_value=RANGOS["glucose"][0], max_value=RANGOS["glucose"][1], value=85, step=1)
            sin_glucosa = st.checkbox("No tengo el dato de glucosa (se estimará con pacientes similares)")
        enviar = st.form_submit_button("Realizar predicción")

    # -------------------------------------------------------------- 3. procesamiento y predicción
    if enviar:
        try:
            paciente = pd.DataFrame([{
                "male": 1 if sexo == "Hombre" else 0,
                "age": edad,
                "prevalentHyp": 1 if hipertension == "Sí" else 0,
                "diabetes": 1 if diabetes == "Sí" else 0,
                "totChol": colesterol,
                "sysBP": presion,
                "glucose": np.nan if sin_glucosa else glucosa,
            }])[VARIABLES]

            probabilidad = float(pipeline.predict_proba(paciente)[0, 1])
            clase = int(pipeline.predict(paciente)[0])
            nivel = nivel_de_riesgo(probabilidad)

            st.markdown("---")
            st.subheader("🎯 Resultado del análisis")
            r1, r2 = st.columns(2)
            with r1:
                if clase == 1:
                    st.warning("**Resultado sugerido: CON riesgo de enfermedad coronaria (1)**")
                else:
                    st.success("**Resultado sugerido: SIN riesgo de enfermedad coronaria (0)**")
                st.write(f"Nivel de riesgo: **{nivel}**")
            with r2:
                st.metric(label="Probabilidad estimada de EC a 10 años", value=f"{probabilidad * 100:.1f}%")
            st.progress(float(probabilidad))
            st.caption("El modelo se entrenó con las clases balanceadas: la probabilidad sirve para ordenar pacientes por riesgo, "
                       "no es la frecuencia real de la enfermedad (en el estudio, 15,2 % la desarrolla).")

            # factores que más pesan en este paciente: coeficiente x valor estandarizado
            z = prep.transform(paciente)[0]
            aporte = pd.Series(z * modelo.coef_[0], index=COLS_MODELO).sort_values()
            st.subheader("¿Qué pesa más en este paciente?")
            st.write("Aporte de cada variable a la puntuación del modelo (positivo = aumenta el riesgo, negativo = lo reduce).")
            st.bar_chart(aporte)
            if sin_glucosa:
                st.info("La glucosa no se ingresó: el modelo la estimó con pacientes similares (imputación KNN).")
        except Exception as e:
            st.error(f"Ocurrió un error al procesar los datos para la predicción: {e}")

# ------------------------------------------------------------------ 4. información del modelo
with tab_modelo:
    st.header("Sobre el modelo")
    st.write(f"**Modelo seleccionado:** {meta['modelo']}  ·  **Métrica de selección:** {meta['metrica_principal']}")
    met = meta["metricas_prueba"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("F1 (prueba)", f"{met['F1 prueba']:.3f}")
    m2.metric("Sensibilidad", f"{met['Sensibilidad']:.3f}")
    m3.metric("Precisión", f"{met['Precisión']:.3f}")
    m4.metric("ROC-AUC", f"{met['ROC-AUC']:.3f}")
    st.write("**Variables de entrada:** " + ", ".join(VARIABLES))
    tabla = pd.DataFrame({"Coeficiente (β)": modelo.coef_[0], "Odds ratio (e^β)": np.exp(modelo.coef_[0])}, index=COLS_MODELO)
    st.write("**Ecuación:** z = β0 + Σ βi · xi  y  p = 1 / (1 + e^(−z)), con β0 = " + f"{float(modelo.intercept_[0]):.4f}")
    st.dataframe(tabla.sort_values("Coeficiente (β)", ascending=False).round(4), use_container_width=True)
    st.write("**Limitaciones.** Con un F1 cercano a 0,35 el modelo genera muchas falsas alarmas; sirve para **priorizar el seguimiento**, no para diagnosticar.")
    st.caption("Versiones con las que se entrenó: " + ", ".join(f"{k} {v}" for k, v in meta["versiones"].items()))
