
import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="Aerial Object Classifier", page_icon="🛩️", layout="centered")
st.title("🛩️ Aerial Object Classification")
st.write("Upload an aerial image to classify it as **Bird** or **Drone**.")

@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model("best_model.keras")
    with open("class_names.json", "r") as f:
        class_names = json.load(f)
    return model, class_names

try:
    model, class_names = load_artifacts()
except Exception as exc:
    st.error("Model files are missing. Place best_model.keras and class_names.json beside app.py.")
    st.exception(exc)
    st.stop()

uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"])
if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)
    resized = image.resize((224, 224))
    arr = np.asarray(resized, dtype=np.float32)
    probabilities = model.predict(np.expand_dims(arr, axis=0), verbose=0)[0]
    idx = int(np.argmax(probabilities))
    label = class_names[idx]
    confidence = float(probabilities[idx])

    st.success(f"Prediction: {label.upper()}")
    st.metric("Model confidence", f"{confidence*100:.2f}%")
    st.caption("Confidence is the model's predicted probability, not a guarantee of correctness.")
    st.subheader("Class probabilities")
    for name, score in zip(class_names, probabilities):
        st.write(f"{name}: {score*100:.2f}%")
        st.progress(float(score))
