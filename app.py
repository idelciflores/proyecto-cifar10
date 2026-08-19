import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Lista de clases basada en el dataset CIFAR-10
categorias_etiquetas = [
    'avion', 'auto', 'pajaro', 'gato', 'ciervo', 
    'perro', 'rana', 'caballo', 'barco', 'camion'
]

# Carga del modelo previamente entrenado
clasificador_cifar = tf.keras.models.load_model('modelo_cifar10.h5')

# Configuración de la interfaz
st.title("Clasificador de Imagenes - Proyecto UTH")
st.write("Estudiante: Idelci Flores")

# Selección de entrada: archivo o camara
archivo_subido = st.file_uploader("Subir imagen:", type=["jpg", "png"])
foto_camara = st.camera_input("O usar la camara:")

foto_final = None

if archivo_subido is not None:
    foto_final = Image.open(archivo_subido)
elif foto_camara is not None:
    foto_final = Image.open(foto_camara)

# Procesamiento de la imagen seleccionada
if foto_final is not None:
    st.image(foto_final, caption='Imagen capturada', use_column_width=True)
    
    # Redimensionar la imagen para que coincida con el modelo (32x32)
    foto_procesada = foto_final.resize((32, 32))
    datos_imagen = np.array(foto_procesada) / 255.0
    datos_imagen = datos_imagen.reshape((1, 32, 32, 3))
    
    # Realizar prediccion
    resultado_prediccion = clasificador_cifar.predict(datos_imagen)
    indice_maximo = np.argmax(resultado_prediccion)
    
    clase_detectada = categorias_etiquetas[indice_maximo]
    nivel_confianza = np.max(resultado_prediccion)
    
    # Mostrar resultados en pantalla
    st.write(f"Objeto detectado: {clase_detectada}")
    st.write(f"Nivel de confianza: {nivel_confianza:.2f}")
