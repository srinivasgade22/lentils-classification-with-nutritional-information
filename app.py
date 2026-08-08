import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

# ------------------------------
# CONFIG
# ------------------------------
IMG_SIZE = 300

MODEL_PATH = r"C:\Users\srinivas\vgg16_lentils_final.h5"
CLASS_JSON_PATH = r"C:\Users\srinivas\class_indices.json"

# ------------------------------
# LOAD MODEL
# ------------------------------
model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_JSON_PATH) as f:
    class_indices = json.load(f)

idx_to_class = {v: k for k, v in class_indices.items()}

# ------------------------------
# NUTRITION INFO (per 100g)
# ------------------------------
nutrition_info = {
    "bengal gram": {"protein": "19g", "carbohydrates": "61g", "fiber": "17g", "fat": "6g", "energy": "364 kcal"},
    "black gram": {"protein": "25g", "carbohydrates": "59g", "fiber": "18g", "fat": "1.5g", "energy": "347 kcal"},
    "green gram": {"protein": "24g", "carbohydrates": "63g", "fiber": "16g", "fat": "1.2g", "energy": "347 kcal"},
    "green peas": {"protein": "5g", "carbohydrates": "14g", "fiber": "5g", "fat": "0.4g", "energy": "81 kcal"},
    "horse gram": {"protein": "22g", "carbohydrates": "57g", "fiber": "5g", "fat": "0.5g", "energy": "321 kcal"},
    "moong dal": {"protein": "24g", "carbohydrates": "60g", "fiber": "16g", "fat": "1.2g", "energy": "348 kcal"},
    "split urad dal": {"protein": "25g", "carbohydrates": "58g", "fiber": "18g", "fat": "1.5g", "energy": "347 kcal"},
    "toor dal": {"protein": "22g", "carbohydrates": "62g", "fiber": "15g", "fat": "1.7g", "energy": "343 kcal"}
}

# ------------------------------
# PREDICTION FUNCTION
# ------------------------------
def predict_pulse(img):
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    pred = model.predict(img_array)
    confidence = float(np.max(pred)) * 100
    class_id = np.argmax(pred)
    pulse = idx_to_class[class_id]

    return pulse, confidence


# ------------------------------
# STREAMLIT UI
# ------------------------------
st.set_page_config(page_title="Pulses Classifier", layout="centered")

st.title(" Pulses Classification Web App")
st.write("Upload an image of a pulse and get prediction with nutritional values (per 100g).")

uploaded_file = st.file_uploader("Upload Pulse Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image", width=300)

    if st.button("Predict"):
        with st.spinner("Classifying..."):
            pulse, confidence = predict_pulse(img)

        st.success(f"###  Predicted: **{pulse}**")
        st.info(f"###  Confidence: **{confidence:.2f}%**")

        # ------------------------------
        # NUTRITION DISPLAY (CLEAN)
        # ------------------------------
        st.subheader(" Nutritional Values (per 100g)")

        info = nutrition_info.get(pulse)

        if info:
            col1, col2 = st.columns(2)

            col1.metric("Protein", info["protein"])
            col1.metric("Carbohydrates", info["carbohydrates"])
            col2.metric("Fiber", info["fiber"])
            col2.metric("Fat", info["fat"])

            st.metric("Energy", info["energy"])
        else:
            st.warning("No nutritional data available")