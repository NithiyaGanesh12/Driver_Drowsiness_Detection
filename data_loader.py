from pathlib import Path
import tensorflow as tf
from .config import IMAGE_SIZE, BATCH_SIZE, SEED, TASKS

def load_task_datasets(task_name, dataset_root=None):
    """
    Expected structure:
      dataset/<task_name>/{train,validation,test}/<class_name>/*.jpg

    Returns train, validation, test datasets and class names.
    Images are returned as float32 in the 0..1 range.
    """
    if task_name not in TASKS:
        raise ValueError(f"Unknown task: {task_name}. Choose from {list(TASKS)}")

    root = Path(dataset_root) if dataset_root else Path(__file__).resolve().parents[1] / "dataset"
    task_dir = root / task_name
    class_names = TASKS[task_name]
    datasets = {}

    for split in ("train", "validation", "test"):
        split_dir = task_dir / split
        if not split_dir.exists():
            raise FileNotFoundError(f"Missing dataset folder: {split_dir}")

        ds = tf.keras.utils.image_dataset_from_directory(
            split_dir,
            labels="inferred",
            label_mode="binary",
            class_names=class_names,
            image_size=IMAGE_SIZE,
            batch_size=BATCH_SIZE,
            shuffle=(split == "train"),
            seed=SEED,
        )
        ds = ds.map(
            lambda x, y: (tf.cast(x, tf.float32) / 255.0, y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        datasets[split] = ds.prefetch(tf.data.AUTOTUNE)

    return datasets["train"], datasets["validation"], datasets["test"], class_names
