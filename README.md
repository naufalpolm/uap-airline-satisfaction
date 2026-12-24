# Prediksi Kepuasan Penumpang Maskapai Penerbangan Menggunakan Feedforward Neural Network dan XGBoost

## a. Deskripsi Proyek
Proyek ini merupakan aplikasi AI berbasis web yang dibuat untuk memprediksi tingkat kepuasan penumpang maskapai penerbangan (*Satisfied* atau *Neutral/Dissatisfied*) berdasarkan profil penumpang, karakteristik penerbangan, serta penilaian kualitas layanan.

- **Tujuan:** Membandingkan performa *Feedforward Neural Network (FNN)* dan *XGBoost* pada data tabular berskala besar dan menyajikannya dalam antarmuka web interaktif berbasis Streamlit.
- **Sumber Dataset:** [Airline Passenger Satisfaction - Kaggle (TJ Klein)](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction)
  - Data latih (`train.csv`): ~103.904 baris
  - Data uji (`test.csv`): 25.976 baris

## b. Langkah-langkah Instalasi
1. Clone repositori ini:
   ```bash
   git clone https://github.com/naufalpolm/uap-airline-satisfaction
   cd uap-airline-satisfaction
   ```
2. Install semua dependensi:
   ```bash
   pip install -r requirements.txt
   ```
3. Jalankan aplikasi web Streamlit:
   ```bash
   streamlit run app.py
   ```

## c. Deskripsi Model
Proyek ini membandingkan dua model pada data tabular setelah melalui proses *preprocessing* (penghapusan kolom ID, imputasi nilai kosong pada `Arrival Delay in Minutes` menggunakan median, *one-hot encoding* fitur kategorikal, dan *scaling* dengan `StandardScaler`):

1. **Feedforward Neural Network (FNN):** Jaringan saraf tiruan dengan arsitektur *Dense* (128 -> 64 -> 32 -> 1 *sigmoid*), lapisan *Dropout* (0.3 dan 0.2), *optimizer* Adam, *loss* `binary_crossentropy`, dan *EarlyStopping*.
2. **XGBoost Classifier:** Model *gradient boosting* berbasis *decision tree* dengan `n_estimators=200`, `max_depth=6`, dan `learning_rate=0.1`.

## d. Hasil dan Analisis
Evaluasi dilakukan pada **25.976 data uji**:

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Feedforward Neural Network (FNN)** | **0.9639** | **0.9753** | 0.9417 | **0.9582** |
| **XGBoost** | 0.9630 | 0.9716 | **0.9433** | 0.9572 |

**Analisis Singkat:**
- **FNN** unggul tipis secara keseluruhan dengan akurasi **96,39%** dan F1-Score **95,82%**, serta menghasilkan *False Positive* yang lebih sedikit (272 vs 314 pada XGBoost).
- **XGBoost** sedikit lebih baik dalam mendeteksi penumpang yang benar-benar puas dengan *Recall* **94,33%** (10.756 *True Positive* vs 10.738 pada FNN).
- Perbedaan distribusi kelas pada data latih (kelas `neutral or dissatisfied` lebih banyak dibandingkan `satisfied`) membuat nilai *Recall* pada kelas `Neutral/Dissatisfied` lebih tinggi (0,98) dibanding kelas `Satisfied` (0,94) di kedua model.

## e. Tautan Demo Langsung
- Aplikasi Web Streamlit: *(isi tautan Streamlit Community Cloud kamu setelah deploy)*