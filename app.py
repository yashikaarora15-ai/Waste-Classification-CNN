"""Streamlit interface for the trained waste classifier."""
import json
from pathlib import Path
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

MODEL_PATH = Path("artifacts/waste_classifier.keras")
CLASSES_PATH = Path("artifacts/class_names.json")

st.set_page_config(page_title="Waste Classification", page_icon="♻️", layout="centered")
st.title("♻️ Waste Classification System")
st.write("Upload a waste image. The trained CNN will predict its category.")

if not MODEL_PATH.exists() or not CLASSES_PATH.exists():
    st.error("Trained model files are missing. Run train.py first and make sure the artifacts folder is present.")
    st.stop()

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()
class_names = json.loads(CLASSES_PATH.read_text())

uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)

    resized = image.resize((128, 128))
    array = np.array(resized, dtype=np.float32)
    array = np.expand_dims(array, axis=0)

    if st.button("Classify Waste", type="primary"):
        scores = model.predict(array, verbose=0)[0]
        best = int(np.argmax(scores))
        st.success(f"Predicted category: **{class_names[best].title()}**")
        st.metric("Model confidence", f"{scores[best] * 100:.2f}%")
        st.subheader("Scores for all categories")
        st.bar_chart({name: float(score) for name, score in zip(class_names, scores)})
        st.caption("Confidence is the model's output score, not a guarantee that the prediction is correct.")
