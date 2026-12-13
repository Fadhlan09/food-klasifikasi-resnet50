
import os
import requests
import streamlit as st
import tensorflow as tf
import numpy as np

from pathlib import Path
from PIL import Image


# ==================================================
# 1. KONFIGURASI APLIKASI
# ==================================================

st.set_page_config(
    page_title="Food Classification",
    layout="centered"
)

MODEL_PATH = Path("model_food_resnet50.keras")

MODEL_URL = (
    "https://github.com/Fadhlan09/"
    "food-klasifikasi-resnet50/releases/download/"
    "v1.0/model_food_resnet50.keras"
)

IMG_SIZE = (128, 128)


# ==================================================
# 2. STYLE APLIKASI
# ==================================================

st.markdown("""
<style>

    /* Background utama */
    .stApp {
        background: linear-gradient(
            135deg,
            #2B1D18,
            #493329,
            #634735
        );
        color: #F5E6D3;
    }

    /* Area konten */
    .main .block-container {
        max-width: 950px;
        padding-top: 3rem;
        padding-bottom: 3rem;
    }

    /* Judul utama */
    .main-title {
        text-align: center;
        color: #E8BD91;
        font-size: 36px;
        font-weight: 800;
        letter-spacing: 1px;
        margin-bottom: 10px;
    }

    /* Subjudul */
    .sub-title {
        text-align: center;
        color: #D5BDA8;
        font-size: 16px;
        margin-bottom: 30px;
    }

    /* Kotak hasil */
    .result-box {
        padding: 25px;
        border-radius: 18px;
        background: linear-gradient(
            135deg,
            #76533F,
            #8B654B
        );
        color: #FFF4E8;
        text-align: center;
        margin-top: 20px;
        border: 1px solid #A17A5E;
        box-shadow: 0 8px 25px rgba(0,0,0,0.2);
    }

    /* Tombol */
    .stButton > button {
        width: 100%;
        background: linear-gradient(
            135deg,
            #B98255,
            #D09A68
        );
        color: #2B1D18;
        border: none;
        border-radius: 12px;
        padding: 12px 20px;
        font-size: 16px;
        font-weight: 700;
        transition: 0.3s ease;
    }

    .stButton > button:hover {
        background: #E0B184;
        color: #2B1D18;
        border: none;
        transform: translateY(-2px);
        box-shadow: 0 6px 15px rgba(0,0,0,0.25);
    }

    /* Upload gambar */
    [data-testid="stFileUploader"] {
        background-color: rgba(139, 101, 75, 0.25);
        border: 1px dashed #C69A75;
        border-radius: 16px;
        padding: 18px;
    }

    /* Teks umum */
    .stMarkdown,
    .stText,
    label {
        color: #F5E6D3;
    }

    /* Footer */
    .footer {
        text-align: center;
        color: #C5AA91;
        font-size: 13px;
        margin-top: 40px;
        padding-top: 20px;
        border-top: 1px solid #765B49;
        line-height: 1.8;
    }

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. DOWNLOAD DAN MEMUAT MODEL
# ==================================================

@st.cache_resource
def load_model():

    # Periksa apakah model sudah tersedia
    if not MODEL_PATH.exists():

        if not MODEL_URL.startswith("https://"):
            raise ValueError("Link download model tidak valid.")

        temporary_path = Path(
            str(MODEL_PATH) + ".part"
        )

        try:
            with requests.get(
                MODEL_URL,
                stream=True,
                timeout=(30, 600)
            ) as response:

                response.raise_for_status()

                with open(temporary_path, "wb") as file:

                    for chunk in response.iter_content(
                        chunk_size=1024 * 1024
                    ):

                        if chunk:
                            file.write(chunk)

            # Pastikan file hasil download tidak kosong
            if not temporary_path.exists() or temporary_path.stat().st_size == 0:
                raise ValueError("File model berhasil diunduh tetapi kosong.")

            # Pindahkan file sementara ke lokasi model
            os.replace(
                temporary_path,
                MODEL_PATH
            )

        except Exception:
            if temporary_path.exists():
                temporary_path.unlink()

            raise

    # Memuat model ResNet50
    model = tf.keras.models.load_model(
        str(MODEL_PATH),
        compile=False
    )

    return model


# ==================================================
# 4. PREPROCESSING GAMBAR
# ==================================================

def preprocess_image(image):

    # Mengubah gambar menjadi RGB
    image = image.convert("RGB")

    # Mengubah ukuran gambar
    image = image.resize(IMG_SIZE)

    # Mengubah gambar menjadi array
    image_array = tf.keras.utils.img_to_array(
        image
    )

    # Menambahkan dimensi batch
    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    # Preprocessing ResNet50
    image_array = tf.keras.applications.resnet50.preprocess_input(
        image_array
    )

    return image_array


# ==================================================
# 5. HEADER APLIKASI
# ==================================================

st.markdown(
    '<div class="main-title">FOOD CLASSIFICATION</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'Klasifikasi Gambar Food dan Non-Food '
    'Menggunakan CNN ResNet50'
    '</div>',
    unsafe_allow_html=True
)

st.write("")

st.info(
    "Silakan upload gambar untuk mengetahui apakah gambar "
    "termasuk kategori Food atau Non-Food."
)


# ==================================================
# 6. UPLOAD GAMBAR
# ==================================================

st.subheader("Upload Gambar")

uploaded_file = st.file_uploader(
    "Pilih gambar dari perangkat kamu",
    type=["jpg", "jpeg", "png"]
)


# ==================================================
# 7. MENAMPILKAN GAMBAR
# ==================================================

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Gambar yang akan diklasifikasikan",
            use_container_width=True
        )

        # Tombol klasifikasi
        if st.button(
            "Mulai Klasifikasi",
            use_container_width=True,
            type="primary"
        ):

            with st.spinner(
                "Model sedang memproses dan menganalisis gambar..."
            ):

                # Memuat model
                model = load_model()

                # Preprocessing gambar
                processed_image = preprocess_image(
                    image
                )

                # Melakukan prediksi
                prediction = model.predict(
                    processed_image,
                    verbose=0
                )

                # Mengambil nilai output sigmoid
                probability_non_food = float(
                    np.asarray(prediction).reshape(-1)[0]
                )

                # Menghitung probabilitas Food
                probability_food = (
                    1.0 - probability_non_food
                )

                # Menentukan hasil klasifikasi
                if probability_non_food >= 0.5:

                    result = "NON-FOOD"
                    confidence = probability_non_food

                else:

                    result = "FOOD"
                    confidence = probability_food

            # ======================================
            # 8. MENAMPILKAN HASIL KLASIFIKASI
            # ======================================

            st.divider()

            st.subheader("Hasil Klasifikasi")

            if result == "FOOD":

                st.success(
                    "Hasil Prediksi: FOOD "
                )

            else:

                st.warning(
                    "Hasil Prediksi: NON-FOOD "
                )

            # Tingkat keyakinan
            st.metric(
                label="Tingkat Keyakinan",
                value=f"{confidence * 100:.2f}%"
            )

            st.write("Probabilitas Food")

            st.progress(
                probability_food
            )

            st.caption(
                f"{probability_food * 100:.2f}%"
            )

            st.write("Probabilitas Non-Food")

            st.progress(
                probability_non_food
            )

            st.caption(
                f"{probability_non_food * 100:.2f}%"
            )

    except Exception as error:

        st.error(
            f"Terjadi kesalahan: {error}"
        )


# ==================================================
# 9. FOOTER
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
