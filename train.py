import json
import tensorflow as tf
from .config import MODEL_DIR, RESULTS_DIR, EPOCHS
from .data_loader import load_task_datasets
from .models import build_custom_cnn, build_mobilenetv2

def train_one(task_name, architecture, epochs=EPOCHS):
    train_ds, val_ds, test_ds, class_names = load_task_datasets(task_name)
    builders = {"cnn": build_custom_cnn, "mobilenetv2": build_mobilenetv2}
    if architecture not in builders:
        raise ValueError("architecture must be 'cnn' or 'mobilenetv2'")

    model = builders[architecture]()
    model_path = MODEL_DIR / f"{task_name}_{architecture}.keras"
    history_path = RESULTS_DIR / f"{task_name}_{architecture}_history.json"

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            model_path, monitor="val_loss", save_best_only=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6
        ),
    ]

    history = model.fit(
        train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks
    )
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump({k: [float(v) for v in values]
                   for k, values in history.history.items()}, f, indent=2)

    print(f"\nSaved best model: {model_path}")
    print(f"Classes (index order): {class_names}")
    return model_path, test_ds, class_names

def train_all(epochs=EPOCHS):
    """Train CNN and MobileNetV2 for both eye-state and mouth-state tasks."""
    outputs = {}
    for task in ("eye_state", "mouth_state"):
        for architecture in ("cnn", "mobilenetv2"):
            outputs[(task, architecture)] = train_one(task, architecture, epochs)
    return outputs
