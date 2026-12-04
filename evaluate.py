import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
from .config import MODEL_DIR, RESULTS_DIR
from .data_loader import load_task_datasets

def evaluate_one(task_name, architecture):
    model_path = MODEL_DIR / f"{task_name}_{architecture}.keras"
    if not model_path.exists():
        raise FileNotFoundError(f"Train the model first: {model_path}")

    _, _, test_ds, class_names = load_task_datasets(task_name)
    model = tf.keras.models.load_model(model_path)
    loss, accuracy, precision, recall = model.evaluate(test_ds, verbose=0)

    y_true = np.concatenate([y.numpy().ravel() for _, y in test_ds]).astype(int)
    probabilities = model.predict(test_ds, verbose=0).ravel()
    y_pred = (probabilities >= 0.5).astype(int)

    report = classification_report(
        y_true, y_pred, target_names=class_names, zero_division=0
    )
    print(f"\n{task_name} / {architecture}")
    print(f"Test loss: {loss:.4f} | Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f} | Recall: {recall:.4f}")
    print(report)

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
    disp.plot(cmap="Blues", values_format="d")
    plt.title(f"{task_name} - {architecture} confusion matrix")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"{task_name}_{architecture}_confusion_matrix.png")
    plt.close()

    metrics = {
        "task": task_name, "architecture": architecture,
        "test_loss": float(loss), "accuracy": float(accuracy),
        "precision": float(precision), "recall": float(recall),
        "class_names": class_names,
    }
    with open(RESULTS_DIR / f"{task_name}_{architecture}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics

def plot_training_history(task_name, architecture):
    path = RESULTS_DIR / f"{task_name}_{architecture}_history.json"
    with open(path, encoding="utf-8") as f:
        history = json.load(f)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history.get("accuracy", []), label="Training")
    axes[0].plot(history.get("val_accuracy", []), label="Validation")
    axes[0].set_title("Accuracy"); axes[0].set_xlabel("Epoch"); axes[0].legend()
    axes[1].plot(history.get("loss", []), label="Training")
    axes[1].plot(history.get("val_loss", []), label="Validation")
    axes[1].set_title("Loss"); axes[1].set_xlabel("Epoch"); axes[1].legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"{task_name}_{architecture}_training_curves.png")
    plt.close(fig)
