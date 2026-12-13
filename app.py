import os
import numpy as np
import streamlit as st
from PIL import Image

MODEL_PATH = os.environ.get("MODEL_PATH", "ResNET50_model.keras")
IMG_SIZE = 150   # same size used in the notebook preprocessing

st.set_page_config(page_title="Pneumonia Detection", page_icon="🫁", layout="centered")


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    from tensorflow import keras
    return keras.models.load_model(MODEL_PATH, compile=False)


def preprocess(img: Image.Image) -> np.ndarray:
    """Exactly the notebook preprocessing: grayscale -> 150x150 -> /255 -> (1,150,150,1)."""
    img = img.convert("L").resize((IMG_SIZE, IMG_SIZE))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr.reshape(1, IMG_SIZE, IMG_SIZE, 1)


def validate_xray(img: Image.Image):
    """Basic sanity checks that the upload looks like a chest X-ray.
    Returns (is_valid, reason). Rejects colour photos, tiny images and blank/flat images."""
    w, h = img.size
    if min(w, h) < 100:
        return False, f"Image is too small ({w}x{h}px). A chest X-ray should be at least 100px on each side."

    rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
    chroma = rgb.max(axis=2) - rgb.min(axis=2)          # 0 for a pure grayscale pixel
    if chroma.mean() > 12 or (chroma > 40).mean() > 0.10:
        return False, "This looks like a colour image, not a chest X-ray. X-rays are grayscale."

    gray = np.asarray(img.convert("L"), dtype=np.float32)
    if gray.std() < 15:
        return False, "The image is almost blank / has too little contrast to be a chest X-ray."

    return True, ""


st.title("🫁 Pneumonia Detection from Chest X-ray")
st.write("Upload a chest X-ray and the ResNet50 model predicts **NORMAL** or **PNEUMONIA**.")

with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Decision threshold", 0.10, 0.90, 0.50, 0.05,
                          help="Higher = fewer false 'Pneumonia' alarms, but more missed pneumonia cases.")
    st.caption("Model: ResNet50 (transfer learning), input 150×150 grayscale.")

file = st.file_uploader("Chest X-ray image", type=["jpg", "jpeg", "png"])

if file is not None:
    try:
        img = Image.open(file)
        img.load()
    except Exception:
        st.error("❌ Could not read this file as an image. Please upload a valid chest X-ray (jpg/png).")
        st.stop()

    col1, col2 = st.columns(2)
    col1.image(img, caption="Uploaded image", use_container_width=True)

    is_valid, reason = validate_xray(img)
    if not is_valid:
        st.error(f"❌ Invalid image: {reason}\n\nPlease upload a chest X-ray image.")
        st.stop()

    try:
        model = load_model()
    except Exception as e:
        st.error(f"Could not load the model from '{MODEL_PATH}'.\n\n{e}")
        st.stop()

    with st.spinner("Predicting..."):
        p = float(model.predict(preprocess(img), verbose=0).ravel()[0])   # P(PNEUMONIA)

    with col2:
        if p >= threshold:
            st.error("### 🔴 Pneumonia detected")
        else:
            st.success("### 🟢 Normal")
        st.metric("Pneumonia probability", f"{p:.1%}")
        st.progress(min(max(p, 0.0), 1.0))
        st.write(f"NORMAL: **{1 - p:.1%}**  |  PNEUMONIA: **{p:.1%}**")
else:
    st.info("Upload an image to get a prediction.")

st.caption("⚠️ Educational project only. Not a medical device and not a substitute for a doctor.")