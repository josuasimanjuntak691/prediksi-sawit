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

Model yang dipakai di aplikasi: **EfficientNetV2-B0** dengan transfer learning dan fine-tuning
30 layer terakhir (5,9 juta parameter), diuji pada **718 gambar** test dari split resmi dataset.

| Metrik | Nilai |
|---|---|
| Test accuracy | **0,82** |
| Macro F1 | **0,83** |
| Tepat atau meleset 1 tingkat | **95%** |

| Kelas | Precision | Recall | F1-score | Jumlah test |
|---|---|---|---|---|
| Immature | 0,86 | 0,91 | 0,89 | 115 |
| Partially Ripe | 0,82 | 0,78 | 0,80 | 213 |
| Fully Ripe | 0,81 | 0,81 | 0,81 | 225 |
| Over Ripe | 0,79 | 0,73 | 0,76 | 102 |
| Decayed | 0,82 | 0,95 | 0,88 | 63 |

**Temuan utama:**
- **Decayed** (95%) dan **Immature** (91%) paling sering dikenali dengan benar.
- Kesalahan terbanyak terjadi antara **Partially Ripe dan Fully Ripe** (53 dari 131 kesalahan), dua tingkat yang berdekatan.
- **Over Ripe** paling sulit (73%) dan tertukar dengan Decayed, Fully Ripe, serta Partially Ripe.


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