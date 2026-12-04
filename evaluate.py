#!/usr/bin/env python3
"""
evaluate.py — Smart Mask Detection: Final Evaluation
=====================================================
Evaluate the trained model on the held-out test split.
Outputs: classification report, confusion matrix, accuracy, macro F1.

Run:  python3 evaluate.py
"""

import os
import csv
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
)

BASE = "C:/Users/Azhar Anowar/Desktop/SmartMaskDetectionProject-Colab"
MODEL_DIR = os.path.join(BASE, "model")
SPLIT_DIR = os.path.join(BASE, "data", "split")
PROCESSED_DIR = os.path.join(BASE, "data", "processed")

IMG_SIZE = 224
BATCH_SIZE = 32
NUM_CLASSES = 4
CLASS_ORDER = ["proper_mask", "no_mask", "incorrect_mask", "non_mask_covering"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_ORDER)}


def load_split(filename):
    path = os.path.join(SPLIT_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Split file not found: {path}")
    df = pd.read_csv(path)
    label_col = [c for c in df.columns if c.lower() in ("class", "label")][0]
    return df.rename(columns={label_col: "class"})


def build_generators(val_df, test_df):
    val_test_gen = keras.preprocessing.image.ImageDataGenerator(rescale=1.0 / 255.0)

    val_ds = val_test_gen.flow_from_dataframe(
        val_df, directory=None, x_col="relative_path", y_col="class",
        target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE,
        class_mode="categorical", shuffle=False, classes=CLASS_ORDER,
    )
    test_ds = val_test_gen.flow_from_dataframe(
        test_df, directory=None, x_col="relative_path", y_col="class",
        target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE,
        class_mode="categorical", shuffle=False, classes=CLASS_ORDER,
    )
    return val_ds, test_ds


def main():
    print("\n" + "=" * 60)
    print("FINAL EVALUATION")
    print("=" * 60)

    # Load test split
    test_df = load_split("test_split.csv")
    print(f"  Test samples: {len(test_df)}")

    # Load model
    model_path = os.path.join(MODEL_DIR, "mask_detector_head.keras")
    if not os.path.exists(model_path):
        # Try .h5
        model_path = os.path.join(MODEL_DIR, "mask_detector_head.h5")
    if not os.path.exists(model_path):
        print("ERROR: Model not found. Run train.py first.")
        return
    model = keras.models.load_model(model_path)
    print(f"  Loaded model -> {model_path}")

    # Build test generator
    test_df = load_split("test_split.csv")
    _, test_ds = build_generators(test_df, test_df)

    # Evaluate
    y_true = test_ds.labels
    y_pred_proba = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)

    print("\n" + "=" * 60)
    print("TEST SET EVALUATION")
    print("=" * 60)
    print(classification_report(y_true, y_pred, target_names=CLASS_ORDER, digits=4))
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    print(f"Accuracy: {acc:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    cm_path = os.path.join(MODEL_DIR, "confusion_matrix.csv")
    np.savetxt(cm_path, cm, delimiter=",", fmt="%d")
    print(f"  Confusion matrix saved -> {cm_path}")

    # Test class counts
    counts_path = os.path.join(MODEL_DIR, "test_class_counts.csv")
    with open(counts_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "count"])
        for i, cls in enumerate(CLASS_ORDER):
            writer.writerow([cls, int((y_true == i).sum())])
    print(f"  Test class counts saved -> {counts_path}")

    # Save evaluation results to metadata
    meta_path = os.path.join(MODEL_DIR, "evaluation_results.json")
    with open(meta_path, "w") as f:
        json.dump({
            "test_accuracy": round(acc, 4),
            "test_macro_f1": round(macro_f1, 4),
            "test_samples": int(len(test_df)),
            "confusion_matrix": cm.tolist(),
        }, f, indent=2)
    print(f"  Evaluation results saved -> {meta_path}")

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE.")


if __name__ == "__main__":
    main()
