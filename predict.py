import os

import numpy as np
import streamlit as st
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONTOH_DIR = os.path.join(BASE_DIR, 'contoh')

kelas = ['Immature', 'Partially Ripe', 'Fully Ripe', 'Over Ripe', 'Decayed']

info = {
    'Immature': {'ikon': '🟣', 'warna': '#6d597a',
                 'ket': 'Buah masih mentah dan belum waktunya dipanen.'},
    'Partially Ripe': {'ikon': '🔴', 'warna': '#e56b6f',
                       'ket': 'Hampir matang, tetapi belum optimal untuk dipanen.'},
    'Fully Ripe': {'ikon': '🟠', 'warna': '#f4a261',
                   'ket': 'Matang optimal, tingkat yang ideal untuk dipanen.'},
    'Over Ripe': {'ikon': '🟤', 'warna': '#b08968',
                  'ket': 'Lewat matang, kualitas mulai menurun jika dibiarkan.'},
    'Decayed': {'ikon': '⚫', 'warna': '#6c584c',
                'ket': 'Sudah membusuk, kemungkinan besar ditolak pabrik atau dihargai sangat rendah.'},
}


@st.cache_resource(show_spinner='Memuat model, mohon tunggu...')
def muat_model():
    from tensorflow.keras.applications import EfficientNetV2B0
    from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, Input, Rescaling
    from tensorflow.keras.models import Sequential

    base_model = EfficientNetV2B0(weights=None, include_top=False, input_shape=(224, 224, 3))
    model = Sequential()
    model.add(Input(shape=(224, 224, 3)))
    model.add(Rescaling(scale=255.0))
    model.add(base_model)
    model.add(GlobalAveragePooling2D())
    model.add(Dropout(0.3))
    model.add(Dense(5, activation='softmax'))

    model.load_weights(os.path.join(BASE_DIR, 'model_sawit_effv2.weights.h5'))
    return model


def banner():
    st.html("""
    <div style="background: linear-gradient(135deg, #1b4332 0%, #2d6a4f 50%, #f4a261 100%);
                padding: 32px 36px; border-radius: 18px; color: white;">
        <div style="font-size: 32px; font-weight: 700;">📷 Cek Kematangan Buah Sawit</div>
        <div style="font-size: 16px; margin-top: 6px; opacity: 0.95;">
            Unggah foto tandan buah segar, lalu lihat tingkat kematangannya
        </div>
    </div>
    """)


def baris_peluang(nama, p):
    s = info[nama]
    return f"""
    <div style="display: flex; align-items: center; gap: 10px; margin: 8px 0;">
        <div style="width: 130px; font-size: 14px;">{s['ikon']} {nama}</div>
        <div style="flex: 1; background: rgba(128,128,128,0.2); border-radius: 6px; height: 12px;">
            <div style="width: {p:.0%}; background: {s['warna']}; height: 12px; border-radius: 6px;"></div>
        </div>
        <div style="width: 44px; text-align: right; font-size: 14px;">{p:.0%}</div>
    </div>
    """


def label_contoh(nama):
    return os.path.splitext(nama)[0].replace('_', ' ')


def daftar_contoh():
    """Foto contoh di folder contoh/, diurutkan dari Immature sampai Decayed.
    Tidak ada folder berarti tidak ada tombol contoh."""
    if not os.path.isdir(CONTOH_DIR):
        return []
    berkas = [f for f in os.listdir(CONTOH_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    return sorted(berkas, key=lambda f: (kelas.index(label_contoh(f)) if label_contoh(f) in kelas
                                         else len(kelas), f))


def pilih_contoh(nama):
    st.session_state['contoh'] = nama
    st.session_state['kunci_unggah'] += 1      # mengosongkan kotak unggah


def tampilkan_hasil(img):
    # preprocessing sama seperti saat training
    x = img.resize((224, 224), Image.NEAREST)
    x = np.array(x) / 255.0
    x = np.expand_dims(x, axis=0)

    prob = muat_model().predict(x, verbose=0)[0]
    urutan = int(np.argmax(prob))
    hasil = kelas[urutan]
    s = info[hasil]

    kiri, kanan = st.columns([1, 1.4])
    kiri.image(img, caption='Gambar yang dianalisis')

    with kanan:
        st.html(f"""
        <div style="border-left: 8px solid {s['warna']}; background: {s['warna']}26;
                    border-radius: 14px; padding: 22px 26px;">
            <div style="font-size: 13px; opacity: 0.7;">Tingkat kematangan</div>
            <div style="font-size: 32px; font-weight: 700;">{s['ikon']} {hasil}</div>
            <div style="font-size: 15px; margin-top: 4px;">Keyakinan model: <b>{prob[urutan]:.0%}</b></div>
            <div style="font-size: 15px; margin-top: 12px;">{s['ket']}</div>
        </div>
        """)

        if prob[urutan] < 0.6:
            st.warning('Model kurang yakin. Coba foto yang lebih jelas, dari lebih dekat, '
                       'dan dengan cahaya yang cukup.')

        st.write('**Peluang tiap kelas:**')
        st.html(''.join(baris_peluang(nama, float(p)) for nama, p in zip(kelas, prob)))

    st.caption('Akurasi model 81,8% pada 718 gambar test, dan 95,3% prediksi benar atau meleset satu tingkat. '
               'Hasil pada foto dengan kondisi yang sangat berbeda dari data latih bisa kurang akurat.')


def run():
    banner()

    st.session_state.setdefault('kunci_unggah', 0)
    st.session_state.setdefault('contoh', None)

    with st.expander('📸 Tips foto yang baik'):
        st.markdown("""
        - Satu tandan per foto, terlihat jelas dan tidak terlalu jauh
        - Cahaya cukup, hindari foto yang terlalu gelap atau buram
        - Format JPG, JPEG, atau PNG
        """)

    contoh = daftar_contoh()
    if contoh:
        st.write('**Belum punya foto? Coba contoh:**')
        for kolom, nama in zip(st.columns(len(contoh)), contoh):
            kolom.button(label_contoh(nama), key=f'contoh_{nama}', on_click=pilih_contoh, args=(nama,),
                         width='stretch')

    file = st.file_uploader('Upload gambar', type=['jpg', 'jpeg', 'png'],
                            key=f"unggah_{st.session_state['kunci_unggah']}")

    if file is not None:
        tampilkan_hasil(Image.open(file).convert('RGB'))
    elif st.session_state['contoh'] in contoh:
        tampilkan_hasil(Image.open(os.path.join(CONTOH_DIR, st.session_state['contoh'])).convert('RGB'))
    else:
        st.info('Unggah foto tandan buah sawit untuk memulai.')


if __name__ == '__main__':
    run()