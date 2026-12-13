
import os
import requests
import streamlit as st
import tensorflow as tf
import numpy as np

from PIL import Image


# ==================================================
# KONFIGURASI APLIKASI
# ==================================================

st.set_page_config(
    page_title="Food Classification",
    page_icon="",
    layout="centered"
)

MODEL_PATH = "model_food_resnet50.keras"

# Link model akan diisi setelah GitHub Release dibuat
MODEL_URL = "MASUKKAN_LINK_DOWNLOAD_MODEL"

IMG_SIZE = (128, 128)


# ==================================================
# STYLE APLIKASI
# ==================================================

st.markdown("""
<style>
    .main-title {
        text-align: center;
        color: #D97706;
        font-size: 32px;
        font-weight: bold;
    }

    .sub-title {
        text-align: center;
        color: #64748B;
        font-size: 16px;
    }

    .result-box {
        padding: 20px;
        border-radius: 12px;
        background-color: #FFF7ED;
        color: #334155;
        text-align: center;
        margin-top: 15px;
        border: 1px solid #FED7AA;
    }

    .footer {
        text-align: center;
        color: #64748B;
        font-size: 13px;
        margin-top: 30px;
    }

    .stApp {
        background-color: #FFFBF5;
        color: #334155;
    }

    .stButton > button {
        background-color: #E67E22;
        color: white;
        border-radius: 8px;
        border: none;
        font-weight: bold;
    }

    .stButton > button:hover {
        background-color: #C96A12;
        color: white;
    }
</style>
""", unsafe_allow_html=True)


# ==================================================
# MEMUAT MODEL
# ==================================================

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):

        MODEL_PATH = "model_food_resnet50.keras"

        MODEL_URL = "https://github.com/Fadhlan09/food-klasifikasi-resnet50/releases/download/v1.0/model_food_resnet50.keras"

        IMG_SIZE = (128, 128)

        response = requests.get(
            MODEL_URL,
            stream=True,
            timeout=300
        )

        response.raise_for_status()

        with open(MODEL_PATH, "wb") as file:

            for chunk in response.iter_content(
                chunk_size=1024 * 1024
            ):

                if chunk:
                    file.write(chunk)

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    return model


# ==================================================
# PREPROCESSING GAMBAR
# ==================================================

def preprocess_image(image):

    image = image.convert("RGB")

    image = image.resize(IMG_SIZE)

    image_array = tf.keras.utils.img_to_array(
        image
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    image_array = tf.keras.applications.resnet50.preprocess_input(
        image_array
    )

    return image_array


# ==================================================
# HEADER APLIKASI
# ==================================================

st.markdown(
    '<div class="main-title"> FOOD CLASSIFICATION</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'Klasifikasi Gambar Food dan Non-Food Menggunakan CNN ResNet50'
    '</div>',
    unsafe_allow_html=True
)

st.write("")

st.info(
    "Silakan upload gambar untuk mengetahui apakah gambar "
    "termasuk kategori Food atau Non-Food."
)


# ==================================================
# UPLOAD GAMBAR
# ==================================================

st.subheader(" Upload Gambar")

uploaded_file = st.file_uploader(
    "Pilih gambar dari perangkat kamu",
    type=["jpg", "jpeg", "png"]
)


# ==================================================
# MENAMPILKAN GAMBAR DAN KLASIFIKASI
# ==================================================

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Gambar yang akan diklasifikasikan",
        use_container_width=True
    )

    if st.button(
        " Mulai Klasifikasi",
        use_container_width=True,
        type="primary"
    ):

        try:

            with st.spinner("Model sedang menganalisis gambar..."):

                model = load_model()

                processed_image = preprocess_image(
                    image
                )

                prediction = model.predict(
                    processed_image,
                    verbose=0
                )

                # Output sigmoid:
                # Food = 0
                # Non-Food = 1

                probability_non_food = float(
                    prediction[0][0]
                )

                probability_food = (
                    1.0 - probability_non_food
                )

                if probability_non_food >= 0.5:

                    result = "NON-FOOD"
                    confidence = probability_non_food

                else:

                    result = "FOOD"
                    confidence = probability_food

            # --------------------------------------
            # HASIL KLASIFIKASI
            # --------------------------------------

            st.divider()

            st.subheader("📊 Hasil Klasifikasi")

            if result == "FOOD":

                st.success("Hasil Prediksi: FOOD 🍔")

            else:

                st.warning("Hasil Prediksi: NON-FOOD 🚫")

            st.metric(
                label="Tingkat Keyakinan",
                value=f"{confidence * 100:.2f}%"
            )

            st.write("Probabilitas Food")

            st.progress(probability_food)

            st.caption(
                f"{probability_food * 100:.2f}%"
            )

            st.write("Probabilitas Non-Food")

            st.progress(probability_non_food)

            st.caption(
                f"{probability_non_food * 100:.2f}%"
            )

        except Exception as error:

            st.error(
                f"Terjadi kesalahan: {error}"
            )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.markdown(
    '<div class="footer">'
    'UAS Pengolahan Citra Digital<br>'
    'Convolutional Neural Network (CNN) - ResNet50<br>'
    'Dataset Food-5K'
    '</div>',
    unsafe_allow_html=True
)
