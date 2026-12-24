
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

# --------------------------------------------------
# 1. Application configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Accident Detection System",
    page_icon="🚦",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "best_mobilenetv2_without_augmentation.keras"
)

IMAGE_SIZE = (224, 224)

# --------------------------------------------------
# 2. Load the trained model
# --------------------------------------------------

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


# --------------------------------------------------
# 3. Application heading
# --------------------------------------------------

st.title("🚦 Accident Detection Using CNN")

st.markdown(
    """
    Upload a CCTV image to classify it as **Accident**
    or **Non Accident** using a pretrained MobileNetV2 model.
    """
)

st.divider()

# --------------------------------------------------
# 4. Display model information
# --------------------------------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Model Architecture", "MobileNetV2")

with col2:
    st.metric("Test Accuracy", "76%")

with col3:
    st.metric("Test AUC", "0.8204")

st.caption(
    "Performance reported from our assignment's test set of 100 images."
)

st.divider()

# --------------------------------------------------
# 5. Image upload
# --------------------------------------------------

st.subheader("Upload CCTV Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"],
    help="Upload one CCTV image in JPG, JPEG or PNG format."
)

if uploaded_file is not None:

    try:
        # Read and display the uploaded image
        original_image = Image.open(uploaded_file).convert("RGB")

        left_col, right_col = st.columns(2)

        with left_col:
            st.image(
                original_image,
                caption="Uploaded CCTV Image",
                use_container_width=True
            )

        with right_col:
            st.markdown("### Image Details")
            st.write(f"Image size: {original_image.size}")
            st.write(f"Image format: {uploaded_file.type}")

        st.divider()

        # --------------------------------------------------
        # 6. Predict button
        # --------------------------------------------------

        if st.button(
            "🔍 Predict Accident",
            type="primary",
            use_container_width=True
        ):

            with st.spinner("Analyzing image..."):

                model = load_model()

                # Resize image to model input dimensions
                resized_image = original_image.resize(
                    IMAGE_SIZE,
                    Image.Resampling.BILINEAR
                )

                # Convert image to NumPy array
                image_array = np.asarray(
                    resized_image,
                    dtype=np.float32
                )

                # Add batch dimension
                image_array = np.expand_dims(
                    image_array,
                    axis=0
                )

                # The model already contains its Rescaling layer.
                # Therefore, pass pixel values in the 0-255 range.
                prediction = model.predict(
                    image_array,
                    verbose=0
                )

                # Sigmoid output represents class index 1:
                # Accident = 0, Non Accident = 1
                non_accident_score = float(
                    np.squeeze(prediction)
                )

             

               # Apply tuned accident detection threshold

                ACCIDENT_THRESHOLD = 0.55

                accident_score = 1 - non_accident_score

                if accident_score >= ACCIDENT_THRESHOLD:
                    predicted_class = "Accident"
                    model_score = accident_score
                else:
                    predicted_class = "Non Accident"
                    model_score = non_accident_score
            # --------------------------------------------------
            # 7. Display prediction
            # --------------------------------------------------

            st.subheader("Prediction Result")

            result_col, score_col = st.columns(2)

            with result_col:

                if predicted_class == "Accident":
                    st.error(
                        "⚠️ Accident Detected"
                    )
                else:
                    st.success(
                        "✅ Non Accident"
                    )

            with score_col:
                st.metric(
                    "Model confidence score",
                    f"{model_score * 100:.2f}%"
                )

            st.progress(
                int(model_score * 100)
            )

            st.caption(
                "Accident decision threshold: 55%. "
                "Threshold selected using the validation dataset. "
                " A higher threshold may reduce false alarms but may miss some accidents."
            )
    except Exception as error:
        st.error(
            f"Unable to process the image: {error}"
        )

# --------------------------------------------------
# 8. Footer and disclaimer
# --------------------------------------------------

st.divider()

st.markdown(
    """
    **Project:** Accident Detection Using Deep Learning

    **Model:** MobileNetV2 (Transfer Learning)

    **Dataset:** Accident Detection From CCTV Footage

    **Purpose:** Academic and demonstration use.
    
    **Disclaimer:** This is an experimental image-classification
    prototype. It is not designed for emergency response or
    real-time safety monitoring.
    """
)
