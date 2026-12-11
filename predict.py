import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Rescaling, GlobalAveragePooling2D, Dropout, Dense
from tensorflow.keras.applications import EfficientNetV2B0


base_model = EfficientNetV2B0(weights=None, include_top=False, input_shape=(224, 224, 3))
model = Sequential()
model.add(Input(shape=(224, 224, 3)))
model.add(Rescaling(scale=255.0))
model.add(base_model)
model.add(GlobalAveragePooling2D())
model.add(Dropout(0.3))
model.add(Dense(5, activation='softmax'))


model.load_weights('model_sawit_effv2.weights.h5')


kelas = ['Immature', 'Partially Ripe', 'Fully Ripe', 'Over Ripe', 'Decayed']

def run():
    # membuat judul
    st.title('Prediksi Tingkat Kematangan Buah Sawit')
    st.write('upload foto tandan buah sawit untuk mengetahui tingkat kematangannya')

    # upload gambar
    file = st.file_uploader('Upload gambar', type=['jpg', 'jpeg', 'png'])

    if file is not None:
        # menampilkan gambar yang diupload
        img = Image.open(file).convert('RGB')
        st.image(img, caption='gambar yang diupload')

        # preprocessing sama seperti saat training
        x = img.resize((224, 224), Image.NEAREST)
        x = np.array(x) / 255.0
        x = np.expand_dims(x, axis=0)

        # prediksi
        prob = model.predict(x, verbose=0)[0]
        hasil = kelas[np.argmax(prob)]

        # menampilkan hasil prediksi
        st.success(f'Prediksi: {hasil}')


if __name__ == '__main__':
    run()
