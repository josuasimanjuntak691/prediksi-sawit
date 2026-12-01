import streamlit as st
from PIL import Image

def run():
    #membuat judul
    st.title('aplikasi prediksi tingkat kematangan buah sawit')
    # membuat sub header
    st.subheader('file ini berisi exploratory data analys')
    st.write('by *josua simanjuntak*')

    #memasukkan gambar
    img = Image.open('gambar.eda.jpeg')
    st.image(img, caption="berikut adalah sample gambar saya dari setiap kelas")
    




if __name__ == '__main__':
    run()    