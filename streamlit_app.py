import os
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow import keras

CLASSES = ['Residential', 'Industrial', 'Forest', 'River']
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'melhor_cnn_eurosat.keras')

st.set_page_config(page_title='Classificador de Imagens de Satélite', page_icon='🛰️')


@st.cache_resource
def carregar_modelo():
    return keras.models.load_model(MODEL_PATH)


def classificar(img, model):
    img = img.convert('RGB').resize((64, 64))
    arr = np.array(img, dtype='float32') / 255.0   # mesmo pré-processamento do treino
    return model.predict(arr[None, ...], verbose=0)[0]


st.title('🛰️ Monitoramento Territorial')
st.write('Envie uma imagem de satélite. A CNN classifica em **Residential**, '
         '**Industrial**, **Forest** ou **River**.')

model = carregar_modelo()

arquivo = st.file_uploader('Imagem de satélite', type=['jpg', 'jpeg', 'png'])

if arquivo is not None:
    img = Image.open(arquivo)
    col1, col2 = st.columns(2)

    with col1:
        st.subheader('Imagem enviada')
        st.image(img, use_container_width=True)

    probs = classificar(img, model)
    prevista = CLASSES[int(np.argmax(probs))]

    with col2:
        st.subheader('Resultado')
        st.success(f'Categoria prevista: **{prevista}**')
        for classe, p in zip(CLASSES, probs):
            st.write(f'{classe}: {p * 100:.1f}%')
            st.progress(float(p))
