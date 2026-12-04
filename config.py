from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_DIR / "dataset"
MODEL_DIR = PROJECT_DIR / "saved_models"
RESULTS_DIR = PROJECT_DIR / "results"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15
SEED = 42
LEARNING_RATE = 1e-3

# The directory names below are the required class labels.
TASKS = {
    "eye_state": ["open", "closed"],
    "mouth_state": ["no_yawn", "yawn"],
}

for directory in (MODEL_DIR, RESULTS_DIR):
    directory.mkdir(parents=True, exist_ok=True)
