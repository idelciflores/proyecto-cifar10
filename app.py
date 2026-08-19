import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Configuración de la interfaz 
st.set_page_config(
    page_title="Clasificador CIFAR-10",
    page_icon="",
    layout="centered"
)

# Clases del modelo CIFAR-10
LABELS = [
    'Avión', 'Automóvil', 'Pájaro', 'Gato', 'Ciervo',
    'Perro', 'Rana', 'Caballo', 'Barco', 'Camión'
]

# Carga optimizada del modelo en caché para mayor rapidez 
@st.cache_resource
def obtener_modelo():
    return tf.keras.models.load_model('modelo_cifar10.h5')

clasificador = obtener_modelo()

# Encabezado principal 
st.title("Clasificador de Imágenes - CIFAR 10")
st.caption("Desarrollado por: Idelci Flores | Proyecto UTH")

st.write("Sube una imagen desde tu dispositivo o toma una foto directa con la cámara:")

# Entradas de medios 
archivo = st.file_uploader("Seleccionar archivo", type=["jpg", "jpeg", "png"])
camara = st.camera_input("Capturar foto")

# Prioridad de entrada
entrada_imagen = archivo if archivo else camara

# Procesamiento y clasificación 
if entrada_imagen:
    # Cargar y asegurar 3 canales de color (RGB)
    imagen = Image.open(entrada_imagen).convert("RGB")
    
    st.image(imagen, caption="Imagen a analizar", use_container_width=True)
    
    # Preparación de matriz para el modelo (32x32)
    img_resized = imagen.resize((32, 32))
    img_tensor = np.array(img_resized, dtype=np.float32) / 255.0
    img_tensor = np.expand_dims(img_tensor, axis=0)
    
    # Predicción
    with st.spinner("Analizando imagen..."):
        prediccion = clasificador.predict(img_tensor)
        indice = np.argmax(prediccion[0])
        confianza = prediccion[0][indice] * 100

    # Resultados 
    st.markdown("---")
    st.subheader("Resultados del Análisis")
    st.success(f"**Predicción:** {LABELS[indice]}")
    st.info(f"**Nivel de Certeza:** {confianza:.2f}%")
