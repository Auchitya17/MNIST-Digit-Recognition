
import streamlit as st
import numpy as np
import joblib

from PIL import Image, ImageOps
from pathlib import Path

# ---------------------------------
# 1. Page Configuration
# ---------------------------------

st.set_page_config(
    page_title="MNIST Digit Recognition",
    page_icon="🔢",
    layout="centered"
)

# ---------------------------------
# 2. Load the Trained Model
# ---------------------------------

MODEL_PATH = Path(__file__).parent / "digit_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()


# ---------------------------------
# 3. Improved Image Preprocessing
# ---------------------------------

def preprocess_image(image):

    # Step 1: Convert to grayscale
    image = image.convert("L")

    # Step 2: Convert to NumPy array
    image_array = np.array(image)

    # Step 3: Detect background colour
    border_pixels = np.concatenate([
        image_array[0, :],
        image_array[-1, :],
        image_array[:, 0],
        image_array[:, -1]
    ])

    # Step 4: Invert if background is white
    if np.mean(border_pixels) > 127:
        image_array = 255 - image_array

    # Step 5: Improve contrast
    image_array = np.clip(
        image_array.astype(np.float32) * 1.2,
        0,
        255
    ).astype(np.uint8)

    # Step 6: Find the digit area
    rows, cols = np.where(image_array > 30)

    if len(rows) == 0 or len(cols) == 0:
        raise ValueError(
            "No handwritten digit detected. Please upload another image."
        )

    # Step 7: Crop unnecessary background
    top = rows.min()
    bottom = rows.max() + 1
    left = cols.min()
    right = cols.max() + 1

    cropped_image = image_array[top:bottom, left:right]

    # Step 8: Convert cropped image into PIL format
    digit_image = Image.fromarray(cropped_image)

    # Step 9: Maintain aspect ratio and resize
    digit_image.thumbnail(
        (20, 20),
        Image.Resampling.LANCZOS
    )

    # Step 10: Create a black 28 x 28 canvas
    final_image = Image.new("L", (28, 28), 0)

    # Step 11: Center the digit
    x_position = (28 - digit_image.width) // 2
    y_position = (28 - digit_image.height) // 2

    final_image.paste(
        digit_image,
        (x_position, y_position)
    )

    # Step 12: Convert to NumPy array
    final_array = np.array(final_image)

    # Step 13: Normalize pixel values
    final_array = final_array.astype("float32") / 255.0

    # Step 14: Flatten into 784 features
    final_array = final_array.reshape(1, 784)

    return final_array

# ---------------------------------
# 4. Application Interface
# ---------------------------------

st.title("🔢 MNIST Handwritten Digit Recognition")

st.write(
    "Upload an image of a handwritten digit "
    "and let the Machine Learning model predict it."
)

st.info(
    "Upload a clear image containing one handwritten digit "
    "on a plain background."
)


# ---------------------------------
# 5. Upload Image and Prediction
# ---------------------------------

uploaded_file = st.file_uploader(
    "Upload your handwritten digit image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    # Open uploaded image
    image = Image.open(uploaded_file)

    st.subheader("Original Uploaded Image")

    st.image(
        image,
        caption="Uploaded Image",
        width=200
    )

    # ---------------------------------
    # 6. Preprocess Image
    # ---------------------------------

    processed_image = preprocess_image(image)

    # ---------------------------------
    # 7. Display Processed Image
    # ---------------------------------

    display_image = processed_image.reshape(28, 28)

    st.subheader("Processed Image (28 × 28)")

    st.image(
        display_image,
        caption="Final MNIST Format",
        width=250,
        clamp=True
    )

    # ---------------------------------
    # 8. Predict Digit
    # ---------------------------------

    if st.button("Predict Digit"):

        try:

            prediction = model.predict(processed_image)

            predicted_digit = int(prediction[0])

            st.success(
                f"Predicted Digit: {predicted_digit}"
            )

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(
                    processed_image
                )[0]

                confidence = probabilities.max() * 100

                st.metric(
                    "Highest Class Probability",
                    f"{confidence:.2f}%"
                )

                st.subheader("Prediction Probabilities")

                st.bar_chart(probabilities)

        except Exception as error:

            st.error(f"Prediction error: {error}")
