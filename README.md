# UTS Intelegensi Buatan - Kasus 1 (Klasifikasi Kultivar Anggur)

- **Nama:** Rayhan Khadafi
- **NIM:** 23552011002 (Jumlah digit = 21, 21 mod 10 = 1 -> Kasus 1)
- **Kelas:** TIF RP 23D
- **Dosen:** Muhammad Ikhwan Fathulloh, S.Kom.

## Struktur Berkas
- `dataset/kasus01_wine.csv`: Dataset kimia anggur (178 sampel, 13 fitur, target `kultivar`).
- `fitur.py`: Modul audit data dan custom transformer `WineFeatureEngineer`.
- `latih.py`: Skrip pelatihan, 5-fold cross-validation, evaluasi 1x data uji, dan penyimpanan model.
- `models/model_wine.joblib`: Artifact pipeline model terlatih beserta metrik dan metadata.
- `app.py`: Aplikasi web interaktif berbasis Streamlit untuk prediksi dan tampilan metrik evaluasi.
- `notebook/kasus01_colab.ipynb`: Notebook Google Colab lengkap untuk training dan menjalankan Streamlit.
- `Laporan_Singkat_UTS_AI_Kasus01.pdf` & `.docx`: Laporan singkat hasil analisis (2 halaman).
- `.gitignore`: Konfigurasi Git agar file cache terabaikan namun `models/model_wine.joblib` tetap ikut terunggah ke GitHub.

## Cara Menjalankan di Lokal
1. Instal dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. Latih ulang model (opsional, artifact `models/model_wine.joblib` sudah tersedia):
   ```bash
   python latih.py
   ```
3. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```
