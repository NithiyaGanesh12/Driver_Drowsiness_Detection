import tensorflow as tf

def make_augmentation():
    """Training-only augmentation: rotation, zoom, brightness and horizontal flip."""
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomRotation(0.05),
            tf.keras.layers.RandomZoom(0.10),
            tf.keras.layers.RandomBrightness(0.15, value_range=(0.0, 1.0)),
            tf.keras.layers.RandomFlip("horizontal"),
        ],
        name="data_augmentation",
    )
