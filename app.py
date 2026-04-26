import streamlit as st
import requests

st.title("Predicción de Fallas en Servidores")

horas_uso = st.number_input("Horas de uso", min_value=0)
temperatura_cpu = st.number_input("Temperatura CPU", min_value=0)
tipo_disco = st.selectbox("Tipo de disco", ["SSD", "HDD"])
ram_gb = st.number_input("RAM (GB)", min_value=0)
edad_equipo = st.number_input("Edad del equipo", min_value=0)

if st.button("Predecir"):
    data = {
        "horas_uso": horas_uso,
        "temperatura_cpu": temperatura_cpu,
        "tipo_disco": tipo_disco,
        "ram_gb": ram_gb,
        "edad_equipo": edad_equipo
    }

    response = requests.post("http://127.0.0.1:8000/predict", json=data)

    if response.status_code == 200:
        resultado = response.json()["resultado"]
        st.success(f"Resultado: {resultado}")
    else:
        st.error("Error al conectar con la API")