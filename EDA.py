import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

kelas = ['Immature', 'Partially Ripe', 'Fully Ripe', 'Over Ripe', 'Decayed']
warna = ['#6d597a', '#e56b6f', '#f4a261', '#b08968', '#6c584c']
ikon = ['🟣', '🔴', '🟠', '🟤', '⚫']
ciri = ['Buah gelap keunguan sampai hitam dan masih rapat.',
        'Mulai muncul warna merah-oranye di sebagian buah.',
        'Dominan merah-oranye dan tandan tampak penuh.',
        'Banyak buah lepas, duri tandan mulai terlihat.',
        'Dominan cokelat kering, duri menonjol, hampir tanpa buah.']

# hasil evaluasi di test set (718 gambar): baris = kelas asli, kolom = prediksi
matriks = np.array([[105, 2, 8, 0, 0],
                    [11, 166, 26, 9, 1],
                    [6, 27, 182, 8, 2],
                    [0, 8, 10, 74, 10],
                    [0, 0, 0, 3, 60]])


def angka(x, desimal=2):
    return f'{x:.{desimal}f}'.replace('.', ',')


def banner():
    st.html("""
    <div style="background: linear-gradient(135deg, #1b4332 0%, #2d6a4f 50%, #f4a261 100%);
                padding: 40px 36px; border-radius: 18px; color: white;">
        <div style="font-size: 38px; font-weight: 700;">🌴 Seberapa Matang Buah Sawit Ini?</div>
        <div style="font-size: 18px; margin-top: 8px; opacity: 0.95;">
            Menilai tingkat kematangan tandan buah segar dari foto, dengan standar yang sama untuk petani dan pabrik
        </div>
        <div style="font-size: 13px; margin-top: 18px; opacity: 0.8;">
            EfficientNetV2-B0 &nbsp;•&nbsp; Transfer learning &nbsp;•&nbsp; 4.728 gambar &nbsp;•&nbsp; 5 kelas
        </div>
    </div>
    """)


def kartu(kolom, i, f1):
    kolom.html(f"""
    <div style="border-top: 6px solid {warna[i]}; background: rgba(128,128,128,0.10);
                border-radius: 12px; padding: 16px; min-height: 250px;">
        <div style="font-size: 28px;">{ikon[i]}</div>
        <div style="font-size: 17px; font-weight: 700;">{kelas[i]}</div>
        <div style="font-size: 30px; font-weight: 700; color: {warna[i]};">{angka(f1)}</div>
        <div style="font-size: 12px; opacity: 0.7;">F1-score</div>
        <div style="font-size: 13px; margin-top: 10px;">{ciri[i]}</div>
    </div>
    """)


def run():
    benar = np.diag(matriks)
    recall = benar / matriks.sum(axis=1)
    precision = benar / matriks.sum(axis=0)
    f1 = 2 * precision * recall / (precision + recall)

    jarak = np.abs(np.arange(5)[:, None] - np.arange(5)[None, :])
    akurasi = benar.sum() / matriks.sum()
    dekat = matriks[jarak <= 1].sum() / matriks.sum()
    jauh = matriks[jarak >= 2].sum()
    salah = matriks.sum() - benar.sum()

    banner()

    # ringkasan
    kolom1, kolom2, kolom3, kolom4 = st.columns(4)
    kolom1.metric('🖼️ Jumlah gambar', '4,728', border=True)
    kolom2.metric('🎯 Akurasi test', f'{akurasi:.1%}'.replace('.', ','), border=True)
    kolom3.metric('⚖️ Macro F1', angka(f1.mean()), border=True)
    kolom4.metric('📏 Akurasi ±1 tingkat', f'{dekat:.1%}'.replace('.', ','), border=True,
                  help='Persentase prediksi yang benar atau meleset hanya satu tingkat kematangan')

    # lima kelas
    st.subheader('Lima tingkat kematangan')
    for i, kolom in enumerate(st.columns(5)):
        kartu(kolom, i, f1[i])

    st.info(f'💡 Kesalahan terbanyak terjadi antara **Partially Ripe dan Fully Ripe** '
            f'({matriks[1, 2] + matriks[2, 1]} dari {salah} kesalahan), dua tingkat yang bersebelahan '
            f'dan sama-sama berwarna merah-oranye.')

    # detail
    tab1, tab2, tab3, tab4 = st.tabs(['🖼️ Contoh gambar', '📊 Performa per kelas',
                                      '🔢 Confusion matrix', '🧠 Tentang model'])

    with tab1:
        kiri, tengah, kanan = st.columns([1, 3, 1])
        tengah.image(os.path.join(BASE_DIR, 'gambar.eda.jpeg'),
                     caption='Lima contoh gambar untuk setiap kelas, dari atas ke bawah: '
                             'Immature sampai Decayed.')

    with tab2:
        fig, ax = plt.subplots(figsize=(10, 3.8))
        sns.barplot(x=kelas, y=f1, hue=kelas, palette=dict(zip(kelas, warna)), legend=False, ax=ax)
        for batang in ax.containers:
            ax.bar_label(batang, fmt='%.2f', padding=3)
        ax.set_ylim(0, 1)
        ax.set_ylabel('F1-score')
        ax.set_xlabel('')
        ax.spines[['top', 'right']].set_visible(False)
        st.pyplot(fig)

        tabel = pd.DataFrame({'Precision': precision, 'Recall': recall, 'F1-score': f1,
                              'Jumlah gambar test': matriks.sum(axis=1)}, index=kelas)
        st.dataframe(tabel.round(2), width='stretch')
        st.caption('Over Ripe paling sulit dikenali. Decayed hampir selalu terdeteksi (recall 0,95).')

    with tab3:
        fig, ax = plt.subplots(figsize=(7, 5.5))
        sns.heatmap(matriks, annot=True, fmt='d', cmap='Blues', cbar=False,
                    xticklabels=kelas, yticklabels=kelas, ax=ax)
        ax.set_xlabel('Prediksi model')
        ax.set_ylabel('Kelas sebenarnya')
        plt.xticks(rotation=20)
        plt.yticks(rotation=0)
        kiri, tengah, kanan = st.columns([1, 3, 1])
        tengah.pyplot(fig)
        st.caption(f'Dari {salah} gambar yang salah, {salah - jauh} meleset satu tingkat '
                   f'dan {jauh} meleset dua tingkat atau lebih.')

    with tab4:
        st.markdown("""
        - **Model:** EfficientNetV2-B0 pretrained ImageNet, ditambah *global average pooling*, dropout 0,3, dan lapisan softmax 5 kelas
        - **Pelatihan dua tahap:** kepala klasifikasi dilatih lebih dulu, lalu 30 lapisan terakhir di-*fine-tune*
        - **Data:** 4.728 gambar asli tanpa undersampling, dibagi mengikuti split resmi dataset: 3.306 train, 704 validation, 718 test
        - **Ketidakseimbangan kelas:** ditangani dengan *class weight*
        - **Metrik utama:** macro F1, karena jumlah gambar tiap kelas tidak sama
        - **Ukuran masukan:** 224 × 224 piksel
        """)
        st.caption('Sumber data: An Ordinal Dataset for Ripeness Level Classification in Oil Palm Fruit '
                   'Quality Grading (Mendeley Data).')


if __name__ == '__main__':
    run()