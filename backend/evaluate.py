# backend/evaluate.py
#
# Evaluates the trained CNN thoroughly on the validation split:
#   - Overall accuracy
#   - Per-class precision, recall, F1
#   - Confusion matrix heatmap
#   - Top confused sign pairs
#   - Per-class accuracy bar chart
#
# Run with: python backend/evaluate.py

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend.model import IMG_SIZE

# ── CONFIG ─────────────────────────────────────────────────────────────────────
TRAIN_DIR    = "data/raw/asl_alphabet_train/asl_alphabet_train"
MODEL_PATH   = "model/sign_cnn_model.keras"
CLASSES_PATH = "model/classes.npy"

CLASSES     = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["space"]
BATCH_SIZE  = 64
VAL_SPLIT   = 0.15
RANDOM_SEED = 42
# ──────────────────────────────────────────────────────────────────────────────


def load_val_dataset() -> tf.data.Dataset:
    """
    Recreates the exact val split used in train.py.
    Same directory, same class_names, same seed → same file set every run.
    """
    val_ds = keras.utils.image_dataset_from_directory(
        directory        = TRAIN_DIR,
        labels           = 'inferred',
        label_mode       = 'categorical',
        class_names      = CLASSES,
        color_mode       = 'rgb',
        batch_size       = BATCH_SIZE,
        image_size       = (IMG_SIZE, IMG_SIZE),
        seed             = RANDOM_SEED,
        validation_split = VAL_SPLIT,
        subset           = 'validation',
        shuffle          = False
    )
    return val_ds.prefetch(tf.data.AUTOTUNE)


def get_predictions(model, val_ds):
    """Runs inference on the full val set; returns integer y_true and y_pred."""
    y_true_list, y_pred_list = [], []

    for images, labels in val_ds:
        preds = model(images, training=False).numpy()
        y_pred_list.append(np.argmax(preds,          axis=1))
        y_true_list.append(np.argmax(labels.numpy(), axis=1))

    return np.concatenate(y_true_list), np.concatenate(y_pred_list)


def plot_confusion_matrix(y_true, y_pred, class_names):
    cm      = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype('float') / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(22, 9))
    fig.suptitle("Sign Lingo CNN — Confusion Matrix", fontsize=15, fontweight='bold')

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                ax=axes[0], linewidths=0.5, cbar=False)
    axes[0].set_title('Raw Counts')
    axes[0].set_xlabel('Predicted Label')
    axes[0].set_ylabel('True Label')
    axes[0].tick_params(axis='both', labelsize=9)

    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                ax=axes[1], linewidths=0.5, vmin=0, vmax=1)
    axes[1].set_title('Normalized (% per true class)')
    axes[1].set_xlabel('Predicted Label')
    axes[1].set_ylabel('True Label')
    axes[1].tick_params(axis='both', labelsize=9)

    plt.tight_layout()
    plt.savefig("model/confusion_matrix.png", dpi=120, bbox_inches='tight')
    plt.show()
    print("Confusion matrix saved to model/confusion_matrix.png")
    return cm


def print_top_confusions(cm, class_names, top_n=10):
    print(f"\n{'='*65}")
    print(f"  Top {top_n} Most Confused Sign Pairs")
    print(f"{'='*65}")
    print(f"  {'True Sign':<12} {'Predicted As':<14} {'Times Wrong':>12}")
    print(f"  {'-'*40}")

    confusions = [
        (class_names[i], class_names[j], cm[i, j])
        for i in range(len(class_names))
        for j in range(len(class_names))
        if i != j and cm[i, j] > 0
    ]
    confusions.sort(key=lambda x: x[2], reverse=True)

    for true_l, pred_l, count in confusions[:top_n]:
        print(f"  {true_l:<12} → {pred_l:<14} {count:>8} times")

    if not confusions:
        print("  No confusions found — perfect classification!")


def plot_per_class_accuracy(y_true, y_pred, class_names):
    cm          = confusion_matrix(y_true, y_pred)
    per_class   = cm.diagonal() / cm.sum(axis=1)

    fig, ax = plt.subplots(figsize=(14, 5))
    colors  = ['#e74c3c' if a < 0.95 else '#2ecc71' for a in per_class]
    bars    = ax.bar(class_names, per_class * 100, color=colors, edgecolor='white')

    for bar, acc in zip(bars, per_class):
        if acc < 0.995:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                    f'{acc*100:.1f}%', ha='center', va='bottom', fontsize=8)

    ax.set_title('Per-Class Accuracy — Sign Lingo CNN', fontsize=13, fontweight='bold')
    ax.set_xlabel('Sign'); ax.set_ylabel('Accuracy (%)')
    ax.set_ylim([85, 101])
    ax.axhline(y=99, color='orange', linestyle='--', linewidth=1, label='99% threshold')
    ax.legend(); ax.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig("model/per_class_accuracy.png", dpi=100, bbox_inches='tight')
    plt.show()
    print("Per-class accuracy chart saved to model/per_class_accuracy.png")


def evaluate():
    print("=" * 55)
    print("  Sign Lingo CNN — Evaluation")
    print("=" * 55)

    print(f"\nLoading model from {MODEL_PATH}...")
    model = keras.models.load_model(MODEL_PATH)
    print("  Model loaded")

    class_names = np.load(CLASSES_PATH, allow_pickle=True)

    print("\nLoading validation set (reproducing train.py split)...")
    val_ds = load_val_dataset()

    print("Running predictions on validation set...")
    y_true, y_pred = get_predictions(model, val_ds)

    accuracy = np.mean(y_pred == y_true)
    print(f"\n  Overall Accuracy: {accuracy*100:.4f}%")

    print("\n" + "="*65)
    print("  Per-Class Classification Report")
    print("="*65)
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print(report)

    with open("model/classification_report.txt", "w") as f:
        f.write("Sign Lingo CNN — Classification Report\n")
        f.write("="*65 + "\n")
        f.write(report)
    print("Report saved to model/classification_report.txt")

    cm = plot_confusion_matrix(y_true, y_pred, class_names)
    print_top_confusions(cm, class_names)
    plot_per_class_accuracy(y_true, y_pred, class_names)

    print(f"\n{'='*55}")
    print(f"  Evaluation complete! All charts saved to model/")
    print(f"{'='*55}")


if __name__ == "__main__":
    evaluate()
