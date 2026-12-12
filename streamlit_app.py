import streamlit as st

import EDA
import predict


st.set_page_config(
    page_title='Prediksi Kematangan Sawit',
    page_icon='🌴',
    layout='wide',
    initial_sidebar_state='expanded',
)

st.sidebar.title('🌴 Menu')
halaman = st.sidebar.radio('Pilih halaman', ('📊 EDA', '🔮 Prediksi'))
st.sidebar.caption('EfficientNetV2-B0 • Kematangan buah sawit')

if halaman == '📊 EDA':
    EDA.run()
else:
    predict.run()