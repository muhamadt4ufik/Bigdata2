---
title: Dashboard Prediksi Curah Hujan DTA Toba (LSTM)
emoji: 🌧️
colorFrom: blue
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
---

# Dashboard Prediksi Curah Hujan DTA Danau Toba (PyTorch LSTM + Flask)

Aplikasi web interaktif untuk analisis eksploratif, evaluasi overfitting & preprocessing, simulasi skenario cuaca, serta proyeksi curah hujan bulanan menggunakan **PyTorch LSTM**.

## Fitur Utama
- **Browse & Proses Excel (`.xlsx`)**: Unggah file `.xlsx` langsung dari browser, pilih nama sheet, dan latih ulang model PyTorch LSTM secara live.
- **Ringkasan & Proyeksi**: Grafik deret waktu 2000–2027 (isolasi gap tahun 2001), proyeksi multi-bulan dengan 95% Confidence Interval (*Monte Carlo Dropout*), dan ekspor CSV.
- **EDA & Pola Musiman**: Profil musiman Jan–Des, korelasi meteorologi, scatter plot interaktif, uji stasioneritas Dickey-Fuller, dan ACF.
- **Evaluasi, Overfitting, & Preprocessing**: Komparasi 4 model (`Seasonal Naive`, `Ridge`, `Multivariate LSTM`, `Seasonal LSTM`), kurva *Train vs Validation Loss*, grafik *Train/Val/Test RMSE*, dan tabel `StandardScaler`.
- **Simulasi Cuaca & Retraining**: Simulasi skenario *What-If* dan tuning hyperparameter LSTM langsung dari dashboard.

