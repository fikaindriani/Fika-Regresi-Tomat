import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Prediksi Penjualan Tomat")

model = joblib.load("model.joblib")
df = pd.read_csv("dataset_tomat (1).csv")

st.title("Prediksi Penjualan Tomat")

st.sidebar.title("Informasi")
st.sidebar.write("Aplikasi sederhana untuk memprediksi total penjualan tomat.")

harga = st.slider("Harga", 0, 50000, 8000, 500)
hari = st.selectbox("Hari", df["Hari"].unique())
cuaca = st.selectbox("Cuaca", df["Cuaca"].unique())
promo = st.selectbox("Promo", df["Promo"].unique())

if st.button("Prediksi"):
    data_baru = pd.DataFrame(
        [[harga, hari, cuaca, promo]],
        columns=["Harga", "Hari", "Cuaca", "Promo"]
    )

    hasil = model.predict(data_baru)[0]
    hasil = np.clip(hasil, 0, None)

    st.write(f"Hasil Prediksi: {hasil:.0f}")
