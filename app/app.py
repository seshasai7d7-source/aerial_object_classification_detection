
import streamlit as st
import tensorflow as tf
import numpy as np

from PIL import Image
from pathlib import Path

# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"

IMAGE_SIZE = (224, 224)

MODEL_PATHS = {
    "MobileNetV2": MODEL_DIR / "mobilenetv2_best.keras",
    "Custom CNN": MODEL_DIR / "custom_cnn_best.keras",
}

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Aerial AI | Bird vs Drone",
    page_icon="🛩️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>
    .main {
        background-color: #f7f9fc;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1250px;
    }

    .hero {
        padding: 28px;
        border-radius: 16px;
        background: linear-gradient(120deg, #092b45, #087e8b);
        color: white;
        margin-bottom: 25px;
    }

    .hero h1 {
        color: white;
        font-size: 2.4rem;
        margin-bottom: 8px;
    }

    .hero p {
        color: #e1f3f5;
        font-size: 1.05rem;
    }

    .result-card {
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #dce5ed;
        background: white;
        margin-bottom: 12px;
    }

    .result-label {
        font-size: 1.2rem;
        font-weight: 700;
    }

    .result-score {
        font-size: 2rem;
        font-weight: 700;
        margin-top: 8px;
    }

    .muted {
        color: #64748b;
        font-size: 0.9rem;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def load_model(model_path):
    return tf.keras.models.load_model(model_path)

# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def preprocess_image(image):
    image = image.convert("RGB")

    image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

def predict_image(model_name, image_array):

    model_path = MODEL_PATHS[model_name]

    model = load_model(str(model_path))

    prediction = float(
        model.predict(image_array, verbose=0)[0][0]
    )

    prediction = float(np.clip(prediction, 0, 1))

    bird_score = 1 - prediction
    drone_score = prediction

    predicted_class = (
        "Drone" if prediction >= 0.5 else "Bird"
    )

    predicted_score = max(bird_score, drone_score)

    return {
        "model": model_name,
        "prediction": predicted_class,
        "bird_score": bird_score,
        "drone_score": drone_score,
        "confidence": predicted_score
    }

# --------------------------------------------------
# CLEAR UPLOADED IMAGE
# --------------------------------------------------

def clear_uploaded_image():
    st.session_state.uploader_key += 1
    st.session_state.results = None

if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

if "results" not in st.session_state:
    st.session_state.results = None

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("🛩️ Aerial AI")

    st.caption("Bird vs Drone Classification")

    st.divider()

    st.subheader("About the project")

    st.write(
        "A deep learning application that identifies "
        "whether an uploaded image contains a bird or a drone."
    )

    st.divider()

    st.subheader("Classification models")

    st.write("**1. MobileNetV2**")
    st.caption("Transfer learning using ImageNet weights.")

    st.write("**2. Custom CNN**")
    st.caption("Convolutional neural network trained from scratch.")

    st.divider()

    st.subheader("Technologies")

    st.write(
        "Python · TensorFlow · Keras · Streamlit · "
        "NumPy · Pillow"
    )

    st.divider()

    st.caption(
        "Academic / portfolio demonstration project"
    )

# --------------------------------------------------
# HERO SECTION
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>🛩️ Aerial Object Classification</h1>
    <p>
        Intelligent Bird vs Drone recognition using
        Deep Learning and Computer Vision.
    </p>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# OVERVIEW METRICS
# --------------------------------------------------

st.subheader("Project Overview")

metric1, metric2, metric3 = st.columns(3)

with metric1:
    st.metric("Classification Classes", "2")

with metric2:
    st.metric("Trained Models", "2")

with metric3:
    st.metric("Image Input", "224 × 224")

st.divider()

# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

st.subheader("Upload an Image")

st.write(
    "Choose a JPG, JPEG or PNG image to classify."
)

uploaded_file = st.file_uploader(
    "Select an aerial image",
    type=["jpg", "jpeg", "png"],
    key=f"image_uploader_{st.session_state.uploader_key}"
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    image_array = preprocess_image(image)

    image_col, info_col = st.columns([1.1, 1])

    with image_col:

        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

    with info_col:

        st.subheader("Image Information")

        st.write(f"**Filename:** {uploaded_file.name}")
        st.write(f"**Dimensions:** {image.size[0]} × {image.size[1]}")
        st.write("**Format:** RGB")
        st.write("**Model input:** 224 × 224")

        st.info(
            "Both models will receive the same image "
            "with their respective built-in preprocessing."
        )

    st.divider()

    # --------------------------------------------------
    # MODEL COMPARISON
    # --------------------------------------------------

    st.subheader("Model Selection")

    selected_model = st.selectbox(
        "Choose your primary model",
        ["MobileNetV2", "Custom CNN"]
    )

    compare_models = st.checkbox(
        "Compare both models on the same image",
        value=True
    )

    button_col1, button_col2 = st.columns([1, 1])

    with button_col1:

        classify_clicked = st.button(
            "🔍 Classify Image",
            type="primary",
            use_container_width=True
        )

    with button_col2:

        st.button(
            "🗑️ Clear Image",
            on_click=clear_uploaded_image,
            use_container_width=True
        )

    # --------------------------------------------------
    # RUN PREDICTIONS
    # --------------------------------------------------

    if classify_clicked:

        try:

            with st.spinner(
                "Loading models and analyzing image..."
            ):

                if compare_models:

                    results = {
                        "MobileNetV2": predict_image(
                            "MobileNetV2",
                            image_array
                        ),
                        "Custom CNN": predict_image(
                            "Custom CNN",
                            image_array
                        )
                    }

                else:

                    results = {
                        selected_model: predict_image(
                            selected_model,
                            image_array
                        )
                    }

                st.session_state.results = {
                    "filename": uploaded_file.name,
                    "models": results,
                    "selected_model": selected_model
                }

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )

    # --------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------

    saved_results = st.session_state.results

    if (
        saved_results is not None
        and saved_results["filename"] == uploaded_file.name
    ):

        st.divider()

        st.subheader("Classification Results")

        results = saved_results["models"]

        result_columns = st.columns(len(results))

        for column, (model_name, result) in zip(
            result_columns,
            results.items()
        ):

            with column:

                st.markdown(
                    f"### {model_name}"
                )

                if result["prediction"] == "Bird":

                    st.success("🐦 Prediction: Bird")

                else:

                    st.success("🛸 Prediction: Drone")

                st.metric(
                    "Predicted-class score",
                    f"{result['confidence'] * 100:.2f}%"
                )

                st.write(
                    f"Bird score: {result['bird_score'] * 100:.2f}%"
                )

                st.progress(result["bird_score"])

                st.write(
                    f"Drone score: {result['drone_score'] * 100:.2f}%"
                )

                st.progress(result["drone_score"])

        # --------------------------------------------------
        # PRIMARY MODEL RESULT
        # --------------------------------------------------

        primary_result = results.get(
            selected_model,
            list(results.values())[0]
        )

        st.divider()

        st.subheader("Selected Model Result")

        st.write(
            f"Selected model: **{primary_result['model']}**"
        )

        if primary_result["prediction"] == "Bird":

            st.success(
                f"Predicted class: Bird "
                f"({primary_result['confidence'] * 100:.2f}%)"
            )

        else:

            st.success(
                f"Predicted class: Drone "
                f"({primary_result['confidence'] * 100:.2f}%)"
            )

        st.caption(
            "The displayed scores are model output probabilities. "
            "They are not calibrated confidence estimates or "
            "guarantees of real-world correctness."
        )

        st.info(
            "This application performs image-level classification. "
            "It does not identify object locations or draw bounding boxes."
        )

else:

    st.info(
        "Upload an image to begin Bird vs Drone classification."
    )

# --------------------------------------------------
# MODEL PERFORMANCE SECTION
# --------------------------------------------------

st.divider()

st.subheader("Model Performance")

st.write(
    "The following results were obtained during this project's "
    "evaluation on the 214-image test split."
)

performance_col1, performance_col2 = st.columns(2)

with performance_col1:

    st.markdown("### MobileNetV2")

    st.metric("Test Accuracy", "97.66%")
    st.metric("Test Loss", "0.0583")
    st.caption("Transfer learning model")

with performance_col2:

    st.markdown("### Custom CNN")

    st.metric("Test Accuracy", "78.50%")
    st.metric("Test Loss", "0.4751")
    st.caption("CNN trained from scratch")

st.caption(
    "These are results from the project's current test split, "
    "not guaranteed performance on new real-world images."
)

# --------------------------------------------------
# LIMITATIONS
# --------------------------------------------------

with st.expander("Dataset information and limitations"):

    st.write("""
    **Dataset information**

    - Training images: 2,662
    - Validation images: 442
    - Test images: 214
    - Total images: 3,318
    - Classes: Bird and Drone
    - Original image dimensions: 416 × 416

    **Limitations**

    - The project performs binary image classification.
    - It does not provide object detection or bounding boxes.
    - Some source images may contain irrelevant content or
      questionable class labels.
    - Exact duplicate file checks found no duplicates across
      the dataset splits.
    - Test performance may differ on images from other sources.
    """)

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    "<center>"
    "<p><b>Aerial Object Classification & Detection</b></p>"
    "<p>Deep Learning · Computer Vision · TensorFlow · Streamlit</p>"
    "<p>Developed as an academic and portfolio project.</p>"
    "</center>",
    unsafe_allow_html=True
)
