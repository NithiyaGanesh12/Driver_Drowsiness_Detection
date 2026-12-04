from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image
from .config import MODEL_DIR, IMAGE_SIZE
from .fatigue_logic import classify_from_probabilities

def _load_image(image_path):
    image = Image.open(image_path).convert("RGB").resize(IMAGE_SIZE)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return np.expand_dims(array, axis=0)

def predict_image(image_path, architecture="mobilenetv2"):
    """
    Predict from one eye-region image and one mouth-region image.
    The two images may be crops from the same driver's face.
    """
    eye_path = MODEL_DIR / f"eye_state_{architecture}.keras"
    mouth_path = MODEL_DIR / f"mouth_state_{architecture}.keras"
    if not eye_path.exists() or not mouth_path.exists():
        raise FileNotFoundError(
            f"Missing trained model(s). Expected {eye_path} and {mouth_path}"
        )

    eye_model = tf.keras.models.load_model(eye_path)
    mouth_model = tf.keras.models.load_model(mouth_path)

    # Class order is [open, closed] and [no_yawn, yawn].
    eye_closed_probability = float(eye_model.predict(_load_image(image_path["eye"]), verbose=0)[0][0])
    yawn_probability = float(mouth_model.predict(_load_image(image_path["mouth"]), verbose=0)[0][0])

    return classify_from_probabilities(eye_closed_probability, yawn_probability)
