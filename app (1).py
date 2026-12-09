
import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import textwrap
from PIL import Image

st.set_page_config(
    page_title="AppleCare AI",
    page_icon="🍃",
    layout="wide"
)

MODEL_PATH = "apple_mobilenetv2_clean_final.keras"

CLASS_NAMES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy"
]

DISEASE_INFO = {
    "Apple___Apple_scab": (
        "Apple Scab",
        "A fungal disease that causes dark, scabby spots on apple leaves and fruit.",
        "Remove affected leaves and fruit. Keep the plant area clean and improve air circulation."
    ),
    "Apple___Black_rot": (
        "Black Rot",
        "A fungal disease that can cause dark lesions on leaves and fruit.",
        "Remove infected plant parts and keep the surrounding area clean."
    ),
    "Apple___Cedar_apple_rust": (
        "Cedar Apple Rust",
        "A fungal disease that may cause orange or yellow spots on apple leaves.",
        "Monitor affected leaves and seek local gardening advice for suitable disease management."
    ),
    "Apple___healthy": (
        "Healthy Apple Plant",
        "No disease detected in the uploaded image.",
        "Continue regular plant care and monitor your apple plant."
    )
}


@st.cache_resource
def load_models():
    model = tf.keras.models.load_model(MODEL_PATH)

    base_model = model.get_layer("mobilenetv2_1.00_224")

    feature_extractor = tf.keras.Model(
        inputs=base_model.input,
        outputs=base_model.get_layer("out_relu").output
    )

    image_input = model.input
    rescaled = model.get_layer("rescaling")(image_input)

    conv_outputs = feature_extractor(rescaled, training=False)

    x = model.get_layer("global_average_pooling2d")(conv_outputs)
    x = model.get_layer("dropout")(x, training=False)
    predictions = model.get_layer("dense")(x)

    grad_model = tf.keras.Model(
        inputs=image_input,
        outputs=[conv_outputs, predictions]
    )

    return model, grad_model


def make_gradcam_heatmap(img_array, grad_model, pred_index):

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        class_score = predictions[:, pred_index]

    grads = tape.gradient(class_score, conv_outputs)

    pooled_grads = tf.reduce_mean(
        grads,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_grads,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + 1e-8
    )

    return heatmap.numpy()


# Custom styling
st.markdown("""
<style>

.stApp {
    background: #0b1711;
    color: white;
}

[data-testid="stSidebar"] {
    background: #10291b;
}

h1, h2, h3, p, label {
    color: #f2f7f2;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #8bd69b;
}

.subtitle {
    color: #b5c9b9;
    font-size: 16px;
}

.result-card {
    background: #183525;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #315b3d;
}

.info-card {
    background: #142b1e;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #294a34;
    margin-bottom: 12px;
}

div.stButton > button {
    background: #287b43;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 22px;
    font-weight: bold;
}

div.stButton > button:hover {
    background: #369b57;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# Sidebar
with st.sidebar:

    st.markdown("## 🍃 AppleCare AI")
    st.caption("Apple Plant Disease Detection")
    st.markdown("---")

    page = st.radio(
        "Navigation",
        ["Dashboard", "Supported Categories", "About"]
    )

    st.markdown("---")
    st.success("AI Model: Ready")
    st.caption("MobileNetV2 • 4 Apple Categories")


# Dashboard
if page == "Dashboard":

    st.markdown(
        '<div class="main-title">Apple Plant Health Dashboard 🍃</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Upload an apple leaf image to detect possible plant diseases.</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    col1, col2 = st.columns([1, 1])

    with col1:

        st.markdown("### 📤 Upload Leaf Image")

        uploaded_file = st.file_uploader(
            "Choose an apple leaf image",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded_file:

            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                image,
                caption="Uploaded Apple Leaf",
                use_container_width=True
            )

            if st.button(
                "🔍 Detect Disease",
                use_container_width=True
            ):

                with st.spinner("Analyzing your image..."):

                    try:

                        model, grad_model = load_models()

                        resized_image = image.resize((224, 224))

                        image_array = np.array(
                            resized_image,
                            dtype=np.float32
                        )

                        image_array = np.expand_dims(
                            image_array,
                            axis=0
                        )

                        # Prediction
                        predictions = model.predict(
                            image_array,
                            verbose=0
                        )[0]

                        predicted_index = int(
                            np.argmax(predictions)
                        )

                        predicted_class = CLASS_NAMES[predicted_index]

                        confidence = float(
                            predictions[predicted_index]
                        ) * 100

                        name, description, care = DISEASE_INFO[
                            predicted_class
                        ]

                        # Grad-CAM
                        heatmap = make_gradcam_heatmap(
                            image_array,
                            grad_model,
                            predicted_index
                        )

                        heatmap_resized = cv2.resize(
                            heatmap,
                            (224, 224)
                        )

                        heatmap_colored = np.uint8(
                            255 * heatmap_resized
                        )

                        heatmap_colored = cv2.applyColorMap(
                            heatmap_colored,
                            cv2.COLORMAP_JET
                        )

                        heatmap_colored = cv2.cvtColor(
                            heatmap_colored,
                            cv2.COLOR_BGR2RGB
                        )

                        original_image = np.uint8(
                            resized_image
                        )

                        gradcam_image = cv2.addWeighted(
                            original_image,
                            0.6,
                            heatmap_colored,
                            0.4,
                            0
                        )

                        # Save results
                        st.session_state["prediction"] = {
                            "name": name,
                            "description": description,
                            "care": care,
                            "confidence": confidence,
                            "scores": predictions
                        }

                        st.session_state["original_image"] = original_image
                        st.session_state["gradcam_image"] = gradcam_image

                    except Exception as e:

                        st.error(f"Prediction error: {e}")

    # Prediction Result
    with col2:

        st.markdown("### 📊 Prediction Result")

        if "prediction" in st.session_state:

            result = st.session_state["prediction"]

            confidence = result["confidence"]

            # Confidence Indicator
            if confidence >= 80:
                confidence_level = "High"
                confidence_message = (
                    "The model gives a high confidence score. "
                    "This does not guarantee a correct prediction."
                )

            elif confidence >= 60:
                confidence_level = "Moderate"
                confidence_message = (
                    "Please verify the result with visible leaf symptoms."
                )

            else:
                confidence_level = "Low"
                confidence_message = (
                    "The prediction is uncertain. Upload a clearer image "
                    "or seek expert verification."
                )

            st.markdown(
                f"**Confidence Indicator: {confidence_level}**"
            )

            st.info(confidence_message)

            st.markdown(
                textwrap.dedent(f"""
                <div class="result-card">
                    <h2>🌿 {result['name']}</h2>
                    <h3>Confidence: {result['confidence']:.2f}%</h3>
                    <p>{result['description']}</p>
                    <hr>
                    <b>Care Recommendation</b>
                    <p>{result['care']}</p>
                </div>
                """),
                unsafe_allow_html=True
            )

            st.markdown("#### Class Prediction Scores")

            for i, class_name in enumerate(CLASS_NAMES):

                label = class_name.replace(
                    "Apple___", ""
                ).replace("_", " ")

                score = float(result["scores"][i])

                st.write(
                    f"**{label}** — {score * 100:.2f}%"
                )

                st.progress(score)

        else:

            st.info(
                "Upload a leaf image and click Detect Disease to see the prediction."
            )

    # AI Visual Explanation
    if "gradcam_image" in st.session_state:

        st.markdown("---")
        st.markdown("### 🧠 AI Visual Explanation")

        st.caption(
            "Grad-CAM highlights image regions that influenced the model's prediction."
        )

        image_col1, image_col2 = st.columns(2)

        with image_col1:

            st.markdown("#### Original Image")

            st.image(
                st.session_state["original_image"],
                use_container_width=True
            )

        with image_col2:

            st.markdown("#### Grad-CAM: AI Focus Area")

            st.image(
                st.session_state["gradcam_image"],
                use_container_width=True
            )

    st.markdown("---")

    st.caption(
        "Note: This AI prediction is for educational purposes. "
        "Results should be verified before making plant-care decisions."
    )


# Supported Categories
elif page == "Supported Categories":

    st.markdown(
        '<div class="main-title">Supported Apple Categories</div>',
        unsafe_allow_html=True
    )

    st.write(
        "The model can identify these four apple leaf categories."
    )

    for class_name in CLASS_NAMES:

        name, description, care = DISEASE_INFO[class_name]

        st.markdown(
            f"""
            <div class="info-card">
                <h3>🍃 {name}</h3>
                <p>{description}</p>
            </div>
            """,
            unsafe_allow_html=True
        )


# About
elif page == "About":

    st.markdown(
        '<div class="main-title">About AppleCare AI</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="info-card">
        <h3>🌱 Project Overview</h3>
        <p>
        AppleCare AI is an AI-based apple plant disease detection system.
        It analyzes uploaded apple leaf images and predicts their category.
        </p>
    </div>

    <div class="info-card">
        <h3>🧠 Deep Learning Model</h3>
        <p>MobileNetV2 with transfer learning.</p>
    </div>

    <div class="info-card">
        <h3>🔍 AI Visual Explanation</h3>
        <p>
        Grad-CAM highlights image regions that contribute
        to the model's prediction.
        </p>
    </div>
    """, unsafe_allow_html=True)
