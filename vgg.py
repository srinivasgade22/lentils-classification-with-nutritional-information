import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

# ------------------------------
# CONFIG
# ------------------------------
IMG_SIZE = 300

# FULL PATHS FOR YOUR FILES
MODEL_PATH = r"C:\Users\srinivas\vgg16_lentils_final.h5"
CLASS_JSON_PATH = r"C:\Users\srinivas\class_indices.json"

# ------------------------------
# LOAD MODEL
# ------------------------------
model = tf.keras.models.load_model(MODEL_PATH)

# Load class indices
with open(CLASS_JSON_PATH) as f:
    class_indices = json.load(f)
idx_to_class = {v: k for k, v in class_indices.items()}

# Nutritional Info for Lentils
nutritional_info = {
    "bengal gram": "Rich in protein, iron, fiber.",
    "black gram": "Good for bones, high protein.",
    "green gram": "Rich in antioxidants.",
    "green peas": "High in vitamins A, C, K.",
    "horse gram": "Excellent for weight loss.",
    "moong dal": "Low-fat, high protein.",
    "split urad dal": "Calcium-rich, good for bones.",
    "toor dal": "High folate, energy booster."
}

# ------------------------------
# PREDICTION FUNCTION
# ------------------------------
def predict_lentil(img):
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    pred = model.predict(img_array)
    confidence = float(np.max(pred)) * 100
    class_id = np.argmax(pred)
    lentil = idx_to_class[class_id]

    return lentil, confidence


# ------------------------------
# STREAMLIT UI
# ------------------------------
st.set_page_config(page_title="Lentil Classifier", layout="centered")

st.title("🌱 Lentil Classifier Web App")
st.write("Upload an image of a lentil and get prediction with nutrition info.")

uploaded_file = st.file_uploader("Upload Lentil Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display image
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image", width=300)

    # Predict button
    if st.button("Predict"):
        with st.spinner("Classifying..."):
            lentil, confidence = predict_lentil(img)
        
        st.success(f"### 🏷 Predicted: **{lentil}**")
        st.info(f"### 🔥 Confidence: **{confidence:.2f}%**")

        st.write("### 🥗 Nutritional Information:")
        st.warning(nutritional_info.get(lentil, "No data available"))