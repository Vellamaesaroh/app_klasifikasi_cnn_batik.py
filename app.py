import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image
from datetime import datetime
import os

import tensorflow as tf
from tensorflow.keras.models import load_model
from keras.applications.efficientnet import preprocess_input

# =========================================================
#                       UI THEME
# =========================================================
st.set_page_config(page_title="Klasifikasi Motif Batik Nusantara", layout="wide")

st.markdown("""
<style>
.stApp {
    background-color: #0E1117;
    color: #E6EEF8;
    font-family: "Segoe UI", sans-serif;
}

.block-container {
    padding-top: 2rem;
}

.uploadedFile {
    background: #1F2937;
    border-radius: 10px;
    padding: 10px;
}

.prediction {
    background:#124734;
    padding:12px;
    border-radius:10px;
    color:#DFFFE5;
    font-size:1.1rem;
    font-weight:bold;
}

.confidence {
    background:#1E3A8A;
    padding:12px;
    border-radius:10px;
    color:#DDEBFF;
    font-size:1.1rem;
}

h1, h2, h3, h4 {
    color: #A7C7E7;
}

.sidebar .sidebar-content {
    background:#111827;
}
</style>
""", unsafe_allow_html=True)


st.title("🟦 Klasifikasi Motif Batik Nusantara — EfficientNetB0")


# =========================================================
#                    LOAD MODEL
# =========================================================
MODEL_PATH = "model/best_model_EfficientNetB0.h5"

@st.cache_resource(show_spinner=True)
def load_effnet_model(path=MODEL_PATH):
    if not os.path.exists(path):
        return None
    model = load_model(path, compile=False)
    return model

model = load_effnet_model()

if model is None:
    st.error(f"Model tidak ditemukan di path `{MODEL_PATH}`. Pastikan file model ada di folder `model/`.")
    st.stop()


# =========================================================
#                    LABELS DATASET
# =========================================================
labels = [
    "barong","celup","cendrawasih","ceplok","dayak",
    "insang","kawung","lontara","mataketeran",
    "megamendung","ondel-ondel","parang","pring",
    "rumah-minang"
]


# =========================================================
#                  PREPARE IMAGE & PREDICTION
# =========================================================
def prepare_image(pil_img, target=(224,224)):
    img = pil_img.convert("RGB").resize(target)
    arr = np.array(img).astype(np.float32)
    arr = preprocess_input(arr)
    arr = np.expand_dims(arr, axis=0)
    return arr


def predict_image(model, pil_img):
    arr = prepare_image(pil_img)
    preds = model.predict(arr)
    idx = int(np.argmax(preds))
    conf = float(np.max(preds))
    return idx, conf, preds[0]


# =========================================================
#                IMAGE AUGMENTATION PREVIEW (tf)
# =========================================================
def get_augmentations_tf(pil_img, n=4):
    base = np.array(pil_img.convert("RGB").resize((224,224))).astype("float32") / 255.0
    aug_list = []

    for _ in range(n):
        img = tf.convert_to_tensor(base)

        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_flip_up_down(img)
        img = tf.image.random_brightness(img, 0.2)
        img = tf.image.random_contrast(img, 0.7, 1.3)
        img = tf.image.rot90(img, k=np.random.randint(4))

        img = tf.clip_by_value(img, 0.0, 1.0)
        aug_list.append(Image.fromarray((img.numpy()*255).astype("uint8")))

    return aug_list


# =========================================================
#                  SESSION HISTORY
# =========================================================
if "history" not in st.session_state:
    st.session_state.history = []


# =========================================================
#                         MAIN UI
# =========================================================
left, right = st.columns([1.2, 1])

with left:
    st.subheader("📤 Upload gambar batik")
    uploaded = st.file_uploader("Unggah file gambar", type=["jpg","jpeg","png"])

    if uploaded:
        try:
            pil = Image.open(uploaded)
        except Exception as e:
            st.error("Gagal membuka file gambar. Pastikan file gambar valid.")
            pil = None

        if pil is not None:
            st.image(pil, caption="Gambar yang diupload", width=350)

            st.markdown("### 🔄 Preview Augmentasi")
            aug_imgs = get_augmentations_tf(pil)

            cols = st.columns(4)
            for c, img_aug in zip(cols, aug_imgs):
                # ganti use_column_width -> use_container_width
                c.image(img_aug, use_container_width=True)

            st.markdown("---")

            if st.button("🔍 Prediksi Sekarang", use_container_width=True):
                with st.spinner("Melakukan prediksi..."):
                    try:
                        idx, conf, probs = predict_image(model, pil)
                        label = labels[idx]
                    except Exception as e:
                        st.error(f"Terjadi error saat prediksi: {e}")
                        idx, conf, probs = None, None, None

                if idx is not None:
                    st.markdown(f"<div class='prediction'>Motif Batik Terdeteksi: <b>{label}</b></div>", unsafe_allow_html=True)
                    st.markdown(f"<div class='confidence'>Confidence: {conf*100:.2f}%</div>", unsafe_allow_html=True)

                    # save history
                    st.session_state.history.append({
                        "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                        "file": uploaded.name,
                        "prediction": label,
                        "confidence": f"{conf*100:.2f}%"
                    })

                    st.markdown("### 📊 Probabilitas Seluruh Kelas")
                    df = pd.DataFrame({"label": labels, "prob": probs}).sort_values("prob", ascending=False)
                    st.bar_chart(df.set_index("label"))

with right:
    st.subheader("📝 Riwayat Prediksi")

    if len(st.session_state.history) == 0:
        st.info("Belum ada riwayat prediksi.")
    else:
        hist_df = pd.DataFrame(st.session_state.history).sort_values("timestamp", ascending=False)
        st.dataframe(hist_df, use_container_width=True)

        # download button
        csv = hist_df.to_csv(index=False).encode('utf-8')
        st.download_button("⬇️ Unduh riwayat (CSV)", data=csv, file_name="riwayat_prediksi.csv", mime="text/csv")

        if st.button("🗑️ Clear History", use_container_width=True):
            st.session_state.history = []
            st.success("Riwayat berhasil dihapus.")

    st.markdown("---")
    st.subheader("ℹ Informasi Model")
    st.write("Model yang digunakan:", MODEL_PATH)

# =========================================================
# End
# =========================================================
