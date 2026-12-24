import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf

# Konfigurasi halaman
st.set_page_config(
    page_title="Prediksi Kepuasan Penumpang Maskapai",
    page_icon="✈️",
    layout="wide"
)

# Cache loading model & scaler agar aplikasi cepat
@st.cache_resource
def load_assets():
    fnn = tf.keras.models.load_model("models/fnn_model.keras")
    xgb = joblib.load("models/xgb_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    feature_cols = joblib.load("models/feature_columns.pkl")
    return fnn, xgb, scaler, feature_cols

fnn_model, xgb_model, scaler, feature_columns = load_assets()

# Header Aplikasi
st.title("✈️ Prediksi Kepuasan Penumpang Maskapai Penerbangan")
st.markdown(
    "Aplikasi berbasis AI untuk memprediksi tingkat kepuasan penumpang menggunakan "
    "**Feedforward Neural Network (FNN)** dan **XGBoost**."
)

# Sidebar untuk memilih model & navigasi
with st.sidebar:
    st.header("⚙️ Pengaturan Model")
    selected_model = st.radio(
        "Pilih Model Prediksi:",
        ["Feedforward Neural Network (FNN)", "XGBoost"]
    )
    st.divider()
    st.subheader("Performa Model (Data Uji)")
    st.metric("Akurasi FNN", "96.39%", "F1: 95.82%")
    st.metric("Akurasi XGBoost", "96.30%", "F1: 95.72%")

# Tab Utama
tab_pred, tab_eval = st.tabs(["🔮 Prediksi Penumpang", "📊 Perbandingan Model"])

with tab_pred:
    st.subheader("Masukkan Data & Penilaian Layanan Penumpang")

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Profil Penumpang**")
            gender = st.selectbox("Jenis Kelamin", ["Male", "Female"])
            customer_type = st.selectbox("Tipe Pelanggan", ["Loyal Customer", "disloyal Customer"])
            age = st.number_input("Usia", min_value=7, max_value=100, value=30)
            travel_type = st.selectbox("Tujuan Perjalanan", ["Business travel", "Personal Travel"])
            flight_class = st.selectbox("Kelas Penerbangan", ["Business", "Eco", "Eco Plus"])
            flight_distance = st.number_input("Jarak Penerbangan (mil)", min_value=30, max_value=5000, value=1000)
            dep_delay = st.number_input("Keterlambatan Berangkat (menit)", min_value=0, max_value=1500, value=0)
            arr_delay = st.number_input("Keterlambatan Tiba (menit)", min_value=0, max_value=1500, value=0)

        with col2:
            st.markdown("**Penilaian Layanan (Skala 0–5)**")
            wifi = st.slider("Inflight wifi service", 0, 5, 3)
            time_conv = st.slider("Departure/Arrival time convenient", 0, 5, 3)
            online_book = st.slider("Ease of Online booking", 0, 5, 3)
            gate_loc = st.slider("Gate location", 0, 5, 3)
            food = st.slider("Food and drink", 0, 5, 3)
            online_board = st.slider("Online boarding", 0, 5, 4)
            seat_comfort = st.slider("Seat comfort", 0, 5, 4)

        with col3:
            st.markdown("**Penilaian Layanan Lanjutan (Skala 0–5)**")
            entertainment = st.slider("Inflight entertainment", 0, 5, 4)
            onboard_service = st.slider("On-board service", 0, 5, 4)
            leg_room = st.slider("Leg room service", 0, 5, 4)
            baggage = st.slider("Baggage handling", 1, 5, 4)
            checkin = st.slider("Checkin service", 0, 5, 4)
            inflight_service = st.slider("Inflight service", 0, 5, 4)
            cleanliness = st.slider("Cleanliness", 0, 5, 4)

        submitted = st.form_submit_button("Prediksi Kepuasan", type="primary", use_container_width=True)

    if submitted:
        # Susun input menjadi DataFrame sesuai nama kolom asli dataset
        input_dict = {
            "Age": age,
            "Flight Distance": flight_distance,
            "Inflight wifi service": wifi,
            "Departure/Arrival time convenient": time_conv,
            "Ease of Online booking": online_book,
            "Gate location": gate_loc,
            "Food and drink": food,
            "Online boarding": online_board,
            "Seat comfort": seat_comfort,
            "Inflight entertainment": entertainment,
            "On-board service": onboard_service,
            "Leg room service": leg_room,
            "Baggage handling": baggage,
            "Checkin service": checkin,
            "Inflight service": inflight_service,
            "Cleanliness": cleanliness,
            "Departure Delay in Minutes": dep_delay,
            "Arrival Delay in Minutes": arr_delay,
            "Gender_Male": 1 if gender == "Male" else 0,
            "Customer Type_disloyal Customer": 1 if customer_type == "disloyal Customer" else 0,
            "Type of Travel_Personal Travel": 1 if travel_type == "Personal Travel" else 0,
            "Class_Eco": 1 if flight_class == "Eco" else 0,
            "Class_Eco Plus": 1 if flight_class == "Eco Plus" else 0,
        }

        input_df = pd.DataFrame([input_dict])
        # Samakan urutan kolom dengan data training
        input_df = input_df.reindex(columns=feature_columns, fill_value=0)
        input_scaled = scaler.transform(input_df)

        # Proses prediksi sesuai model yang dipilih
        if selected_model == "Feedforward Neural Network (FNN)":
            prob_satisfied = float(fnn_model.predict(input_scaled, verbose=0)[0][0])
        else:
            prob_satisfied = float(xgb_model.predict_proba(input_scaled)[0][1])

        st.divider()
        if prob_satisfied >= 0.5:
            st.success(f"### Hasil Prediksi: **PUAS (Satisfied)** 😊")
            st.progress(prob_satisfied, text=f"Probabilitas Kepuasan: {prob_satisfied*100:.2f}%")
        else:
            st.error(f"### Hasil Prediksi: **NETRAL / TIDAK PUAS (Neutral or Dissatisfied)** 😐")
            st.progress(1 - prob_satisfied, text=f"Probabilitas Tidak Puas / Netral: {(1 - prob_satisfied)*100:.2f}%")

with tab_eval:
    st.subheader("Perbandingan Kinerja FNN vs XGBoost")
    eval_df = pd.DataFrame({
        "Model": ["Feedforward Neural Network (FNN)", "XGBoost"],
        "Accuracy": [0.9639, 0.9630],
        "Precision": [0.9753, 0.9716],
        "Recall": [0.9417, 0.9433],
        "F1-Score": [0.9582, 0.9572]
    })
    st.dataframe(eval_df, use_container_width=True, hide_index=True)

    st.bar_chart(eval_df.set_index("Model"))

    st.info(
        "**Kesimpulan Analisis:** Feedforward Neural Network (FNN) sedikit lebih unggul secara keseluruhan "
        "dengan akurasi 96,39% dan F1-Score 95,82% serta memiliki *False Positive* yang lebih rendah (272 vs 314). "
        "Sementara itu, XGBoost unggul tipis pada metrik *Recall* (94,33%) dalam mendeteksi penumpang yang puas."
    )