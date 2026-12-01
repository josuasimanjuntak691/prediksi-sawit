import streamlit as st 
import EDA
import predict


st.set_page_config(
    layout='wide',
    initial_sidebar_state='expanded',
    page_title='prediksi Kematangan Buah Sawit'
)

page = st.sidebar.selectbox('pilih halaman', ('EDA','predict'))
if page == 'EDA':
    EDA.run()
else:
    predict.run()