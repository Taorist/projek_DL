import streamlit as st
import os
import numpy as np
import cv2
from PIL import Image
import joblib
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import to_categorical
import json

# --- Konfigurasi Path ---
MODEL_PATH = "final_model_finetuned.keras"
CONFIG_PATH = "config.json"

# --- Load Model dan Config ---
@st.cache_resource
def load_trained_model():
    try:
        model = load_model(MODEL_PATH, custom_objects={
            'MeanAcrossChannels': MeanAcrossChannels,
            'MaxAcrossChannels': MaxAcrossChannels
        })
        st.success("✅ Model berhasil dimuat.")
        return model
    except Exception as e:
        st.error(f"❌ Gagal memuat model: {e}")
        return None

# --- Fungsi Preprocessing CT Scan ---
def apply_ct_window(image, window_center=-600, window_width=1500):
    image = image.astype(np.float32)
    window_min = window_center - window_width // 2
    window_max = window_center + window_width // 2
    image = np.clip(image, window_min, window_max)
    image = (image - window_min) / (window_max - window_min)
    return (image * 255).astype(np.uint8)

def apply_ct_preprocessing(img):
    img = apply_ct_window(img)
    if len(img.shape) == 2:
        img = np.stack((img,) * 3, axis=-1)
    elif img.shape[2] == 1:
        img = np.concatenate([img] * 3, axis=-1)
    try:
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl, a, b))
        return cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)
    except:
        return img

# --- Fungsi untuk Menampilkan Gambar dan Prediksi ---
def predict_image(model, image_path, class_names):
    # Baca gambar
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None, None, "Gagal membaca gambar."

    # Preprocessing
    processed_img = apply_ct_preprocessing(img)
    resized_img = cv2.resize(processed_img, (256, 256))
    normalized_img = resized_img / 255.0
    input_img = np.expand_dims(normalized_img, axis=0).astype(np.float32)

    # Prediksi
    preds = model.predict(input_img, verbose=0)
    predicted_class_idx = np.argmax(preds[0])
    confidence = float(preds[0][predicted_class_idx])

    predicted_class_name = class_names[predicted_class_idx]

    return predicted_class_name, confidence, f"Prediksi: {predicted_class_name} (Confidence: {confidence:.2f})"

# --- Main App Streamlit ---
def main():
    st.set_page_config(page_title="🔍 Klasifikasi Paru-Paru", layout="wide")
    st.title("🫁 Aplikasi Klasifikasi Penyakit Paru-Paru (CT Scan)")
    st.markdown("Unggah gambar CT scan paru-paru untuk klasifikasi otomatis.")

    # --- Load Model ---
    model = load_trained_model()
    if not model:
        st.stop()

    # --- Load Class Names dari config ---
    try:
        with open(CONFIG_PATH, 'r') as f:
            config = json.load(f)
        class_names = config.get("CLASS_NAMES", ["Normal", "COPD", "Pneumonia", "Tuberculosis"])
    except Exception as e:
        st.warning(f"Tidak bisa membaca class names dari config: {e}")
        class_names = ["Normal", "COPD", "Pneumonia", "Tuberculosis"]

    # --- Upload Gambar ---
    uploaded_files = st.file_uploader(
        "Unggah gambar CT scan (PNG/JPG)", 
        type=["png", "jpg", "jpeg"], 
        accept_multiple_files=True
    )

    if not uploaded_files:
        st.info("Silakan unggah setidaknya satu gambar untuk klasifikasi.")
        return

    # --- Tampilkan Hasil ---
    st.subheader("Hasil Klasifikasi:")
    cols = st.columns(len(uploaded_files))

    for i, file in enumerate(uploaded_files):
        with cols[i]:
            # Tampilkan gambar
            image = Image.open(file)
            st.image(image, caption=f"Gambar {i+1}", use_column_width=True)

            # Simpan ke temp
            temp_path = f"temp_{file.name}"
            image.save(temp_path)

            # Prediksi
            pred_class, conf, msg = predict_image(model, temp_path, class_names)

            if pred_class:
                st.success(msg)
                st.metric(label="Kelas", value=pred_class)
                st.metric(label="Confidence", value=f"{conf:.2%}")
            else:
                st.error(msg)

            # Hapus file sementara
            os.remove(temp_path)

    # --- Info Tambahan ---
    st.markdown("---")
    st.markdown("### 📌 Catatan")
    st.markdown("""
    - Model dilatih dengan data CT scan paru-paru (4 kelas).
    - Preprocessing: Windowing CT (-600, 1500), CLAHE, RGB conversion.
    - Confidence > 0.7 dianggap cukup yakin.
    """)

# Jalankan aplikasi
if __name__ == "__main__":
    main()