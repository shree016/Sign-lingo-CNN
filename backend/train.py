# backend/train.py
#
# Trains the CNN directly on raw ASL images.
# No landmark extraction step needed — the CNN learns visual features itself.
#
# Run with: python backend/train.py
#
# Expected training time: 15-40 min per epoch on CPU (56k images).
#                         2-5 min per epoch on GPU.
# Early stopping typically fires around epoch 15-25.

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend.model import build_cnn_model, IMG_SIZE

# ── CONFIG ─────────────────────────────────────────────────────────────────────
TRAIN_DIR   = "data/raw/asl_alphabet_train/asl_alphabet_train"
MODEL_SAVE  = "model/sign_cnn_model.keras"
PLOT_SAVE   = "model/training_history.png"

CLASSES     = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["space"]  # 27 classes
EPOCHS      = 30
BATCH_SIZE  = 64
VAL_SPLIT   = 0.15
RANDOM_SEED = 42
# ──────────────────────────────────────────────────────────────────────────────


def load_datasets():
    """
    Loads train and val image datasets from the raw image directory.
    Uses a deterministic 85/15 split (same seed → same files each run).
    Images are returned as float32 in [0, 255]; the model rescales internally.
    """
    common_args = dict(
        directory        = TRAIN_DIR,
        labels           = 'inferred',
        label_mode       = 'categorical',
        class_names      = CLASSES,
        color_mode       = 'rgb',
        batch_size       = BATCH_SIZE,
        image_size       = (IMG_SIZE, IMG_SIZE),
        seed             = RANDOM_SEED,
        validation_split = VAL_SPLIT,
    )

    train_ds = keras.utils.image_dataset_from_directory(
        subset='training', shuffle=True, **common_args
    )
    val_ds = keras.utils.image_dataset_from_directory(
        subset='validation', shuffle=False, **common_args
    )

    n_train = sum(1 for _ in train_ds) * BATCH_SIZE
    n_val   = sum(1 for _ in val_ds)   * BATCH_SIZE
    print(f"  Train: ~{n_train:,} samples  |  Val: ~{n_val:,} samples")
    print(f"  Classes ({len(CLASSES)}): {CLASSES}")

    return train_ds, val_ds


def augment_dataset(train_ds: tf.data.Dataset) -> tf.data.Dataset:
    """
    Applies random spatial and colour augmentation to training images.
    Augmentation runs on the GPU/CPU in parallel during training.

    horizontal_flip is intentionally excluded — ASL letters are NOT
    left-right symmetric (e.g., flipped 'J' doesn't look like any sign).
    """
    augment = keras.Sequential([
        layers.RandomRotation(factor=0.08),
        layers.RandomTranslation(height_factor=0.10, width_factor=0.10),
        layers.RandomZoom(height_factor=0.12),
        layers.RandomBrightness(factor=0.15),
    ], name="augmentation")

    return (
        train_ds
        .map(
            lambda x, y: (augment(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE
        )
        .prefetch(tf.data.AUTOTUNE)
    )


def get_callbacks():
    os.makedirs("model", exist_ok=True)

    return [
        keras.callbacks.ModelCheckpoint(
            filepath       = MODEL_SAVE,
            monitor        = 'val_accuracy',
            save_best_only = True,
            verbose        = 1
        ),
        keras.callbacks.EarlyStopping(
            monitor              = 'val_accuracy',
            patience             = 8,
            restore_best_weights = True,
            verbose              = 1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor  = 'val_accuracy',
            factor   = 0.5,
            patience = 4,
            min_lr   = 1e-6,
            verbose  = 1
        ),
    ]


def plot_history(history):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Sign Lingo CNN — Training History", fontsize=14, fontweight='bold')

    epochs = range(1, len(history.history['accuracy']) + 1)

    ax1.plot(epochs, history.history['accuracy'],     'b-',  label='Train',      linewidth=2)
    ax1.plot(epochs, history.history['val_accuracy'], 'r--', label='Validation', linewidth=2)
    ax1.set_title('Accuracy'); ax1.set_xlabel('Epoch'); ax1.set_ylabel('Accuracy')
    ax1.legend(); ax1.grid(True, alpha=0.3); ax1.set_ylim([0, 1])

    ax2.plot(epochs, history.history['loss'],     'b-',  label='Train',      linewidth=2)
    ax2.plot(epochs, history.history['val_loss'], 'r--', label='Validation', linewidth=2)
    ax2.set_title('Loss'); ax2.set_xlabel('Epoch'); ax2.set_ylabel('Loss')
    ax2.legend(); ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOT_SAVE, dpi=100, bbox_inches='tight')
    plt.show()
    print(f"Training plot saved to {PLOT_SAVE}")


def train():
    print("=" * 55)
    print("  Sign Lingo CNN — Training")
    print("=" * 55)

    print("\nLoading datasets...")
    train_ds, val_ds = load_datasets()
    val_ds   = val_ds.prefetch(tf.data.AUTOTUNE)
    train_ds = augment_dataset(train_ds)

    # Save class order so detector/app can decode predictions
    os.makedirs("model", exist_ok=True)
    np.save("model/classes.npy", np.array(CLASSES))
    print(f"  Class order saved → model/classes.npy")

    print("\nBuilding CNN model...")
    model = build_cnn_model(num_classes=len(CLASSES))
    model.summary()

    print(f"\nTraining for up to {EPOCHS} epochs "
          f"(early stopping after 8 epochs with no improvement)...\n")

    history = model.fit(
        train_ds,
        epochs          = EPOCHS,
        validation_data = val_ds,
        callbacks       = get_callbacks(),
        verbose         = 1
    )

    best_val = max(history.history['val_accuracy'])
    print(f"\n{'='*55}")
    print(f"  Best Val Accuracy : {best_val*100:.2f}%")
    print(f"  Model saved to    : {MODEL_SAVE}")
    print(f"  Classes saved to  : model/classes.npy")
    print(f"{'='*55}")

    plot_history(history)
    return model, history


if __name__ == "__main__":
    train()
