# Klasifikasi Tingkat Kematangan Buah Sawit dengan CNN & Transfer Learning

Model computer vision untuk mengklasifikasikan tingkat kematangan tandan buah segar (TBS)
sawit ke dalam 5 kelas, sebagai alat bantu grading yang objektif antara petani dan pabrik.

🔗 **Coba aplikasinya:** [prediksi-sawit.streamlit.app](https://prediksi-sawit-7rrhafbxcijkcafi7pdksh.streamlit.app/)

![Sampel gambar per kelas](gambar.eda.jpeg)

## Latar Belakang
Penentuan tingkat kematangan buah sawit masih dilakukan dengan sortir manual oleh petani.
Hasilnya subjektif dan sering menimbulkan perbedaan persepsi antara petani dan pabrik,
sehingga buah bisa ditolak atau dihargai lebih rendah. Model ini dibuat untuk menyamakan
standar penilaian tingkat kematangan.

## Dataset
- **Sumber:** [An Ordinal Dataset for Ripeness Level Classification in Oil Palm Fruit Quality Grading](https://data.mendeley.com/datasets/424y96m6sw/1) (Mendeley Data)
- **Kelas:** Immature, Partially Ripe, Fully Ripe, Over Ripe, Decayed
- **Data asli:** 4.728 gambar. Diseimbangkan dengan undersampling menjadi **2.055 gambar (411 per kelas)**, mengikuti kelas terkecil (Decayed)
- **Pembagian data:** train 1.438, validation 308, test 309

## Pendekatan
1. **EDA visual per kelas**: mengamati warna buah, kondisi tandan, sudut pengambilan foto, dan latar belakang
2. **Augmentasi** (hanya pada data train): flip, rotasi, geser, zoom, dan brightness
3. **Model 1, CNN baseline**: dibangun dari nol (Conv2D + MaxPooling + Dropout)
4. **Model 2, transfer learning MobileNetV2**: base model pretrained ImageNet dibekukan, ditambah head klasifikasi dan early stopping

## Hasil

| Model | Test Accuracy | Test Loss | Parameter |
|---|---|---|---|
| CNN baseline | 0,65 | 0,98 | 110 ribu |
| **MobileNetV2 (transfer learning)** | **0,85** | **0,39** | 2,26 juta (yang dilatih hanya head) |

F1-score per kelas (test set):

| Kelas | CNN baseline | MobileNetV2 |
|---|---|---|
| Immature | 0,88 | **0,98** |
| Partially Ripe | 0,42 | **0,70** |
| Fully Ripe | 0,66 | **0,77** |
| Over Ripe | 0,50 | **0,84** |
| Decayed | 0,69 | **0,93** |

**Temuan utama:**
- Kelas **Immature** dan **Decayed**, dua kelas paling krusial saat jual-beli, dikenali dengan sangat baik (F1 0,98 dan 0,93).
- Kelemahan terbesar ada pada **Partially Ripe**: 22 gambar diprediksi sebagai Fully Ripe, karena kedua kelas sama-sama memiliki buah merah-oranye dan berlatar tanah.
- Kesalahan Over Ripe yang diprediksi Decayed turun dari 37 menjadi 7 setelah memakai transfer learning.

## Keterbatasan & Pengembangan
- Menambah data untuk kelas Partially Ripe dan Fully Ripe agar batas keduanya lebih jelas
- Mencoba fine-tuning sebagian layer akhir MobileNetV2
- Beberapa gambar pada dataset ditemukan salah label/folder

## Menjalankan Aplikasi Secara Lokal
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

> Notebook training dijalankan di Google Colab. Dataset tidak disertakan di repository ini
> dan dapat diunduh dari link Mendeley di atas.

## Tools
Python, TensorFlow/Keras, MobileNetV2, Pandas, Matplotlib, Streamlit

---
**Josua Simanjuntak** . [LinkedIn](https://www.linkedin.com/in/josua-simanjuntak1)