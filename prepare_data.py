#!/usr/bin/env python3
"""
prepare_data.py — Smart Mask Detection: Data Preparation
=========================================================
Creates stratified train/val/test splits, class weights, and manifests
from data/raw_resized/ into data/split/ and data/processed/.

Run:  python3 prepare_data.py
"""

import os
import csv
import random
from collections import Counter, defaultdict

BASE = "C:/Users/Azhar Anowar/Desktop/SmartMaskDetectionProject-Colab"
DATA_DIR = os.path.join(BASE, "data", "raw_resized")
SPLIT_DIR = os.path.join(BASE, "data", "split")
PROCESSED_DIR = os.path.join(BASE, "data", "processed")

EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
CLASS_ORDER = ["proper_mask", "no_mask", "incorrect_mask", "non_mask_covering"]


def discover_images():
    manifest = []
    for cls in CLASS_ORDER:
        cls_dir = os.path.join(DATA_DIR, cls)
        if not os.path.isdir(cls_dir):
            print(f"WARNING: missing folder {cls_dir}")
            continue
        for root, _dirs, files in os.walk(cls_dir):
            for fname in files:
                if fname.lower().endswith(EXT):
                    rel = os.path.relpath(os.path.join(root, fname), DATA_DIR)
                    # Store path relative to BASE so flow_from_dataframe can find it
                    full_rel = os.path.join("data", "raw_resized", rel)
                    manifest.append((str(full_rel), cls))
    return manifest


def stratified_split(manifest, train_ratio=0.70, val_ratio=0.15, seed=42):
    random.seed(seed)
    by_class = defaultdict(list)
    for rel, cls in manifest:
        by_class[cls].append((rel, cls))
    train, val, test = [], [], []
    for cls in CLASS_ORDER:
        items = by_class[cls]
        random.shuffle(items)
        n = len(items)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        train.extend(items[:n_train])
        val.extend(items[n_train:n_train + n_val])
        test.extend(items[n_train + n_val:])
    return train, val, test


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["relative_path", "class"])
        writer.writerows(rows)
    print(f"  wrote {len(rows)} rows -> {path}")


def compute_class_weights(manifest, class_order):
    counts = Counter(cls for _, cls in manifest)
    max_count = max(counts.values())
    weights = {cls: max_count / counts[cls] for cls in class_order}
    norm = sum(weights.values())
    weights = {cls: w / norm * len(class_order) for cls, w in weights.items()}
    return weights


def main():
    print("=" * 60)
    print("STEP 1: Discovering images...")
    print("=" * 60)
    manifest = discover_images()
    print(f"  Total images found: {len(manifest)}")

    sample_path = os.path.join(SPLIT_DIR, "manifest_sample.csv")
    write_csv(sample_path, manifest[:1000])

    print("\n" + "=" * 60)
    print("STEP 2: Creating stratified 70/15/15 splits...")
    print("=" * 60)
    train, val, test = stratified_split(manifest)
    print(f"  train: {len(train)}  val: {len(val)}  test: {len(test)}")

    train_path = os.path.join(SPLIT_DIR, "train_split.csv")
    val_path = os.path.join(SPLIT_DIR, "val_split.csv")
    test_path = os.path.join(SPLIT_DIR, "test_split.csv")
    write_csv(train_path, train)
    write_csv(val_path, val)
    write_csv(test_path, test)

    print("\n" + "=" * 60)
    print("STEP 3: Computing balanced class weights...")
    print("=" * 60)
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    weights = compute_class_weights(manifest, CLASS_ORDER)
    cw_path = os.path.join(PROCESSED_DIR, "class_weights.csv")
    with open(cw_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "weight"])
        for cls in CLASS_ORDER:
            writer.writerow([cls, f"{weights[cls]:.4f}"])
    print(f"  wrote {cw_path}")
    for cls in CLASS_ORDER:
        print(f"    {cls}: {weights[cls]:.4f}")

    print("\n" + "=" * 60)
    print("STEP 4: Class distribution...")
    print("=" * 60)
    dist_path = os.path.join(PROCESSED_DIR, "class_distribution.csv")
    with open(dist_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "count"])
        for cls in CLASS_ORDER:
            count = sum(1 for _, c in manifest if c == cls)
            writer.writerow([cls, count])
    print(f"  wrote {dist_path}")

    total = len(manifest)
    print("\n" + "=" * 60)
    print("DONE — Data preparation complete.")
    print(f"  Splits: train={len(train)} / val={len(val)} / test={len(test)}")
    print(f"  Total: {total}")
    print(f"  Class weights: { {cls: round(w, 3) for cls, w in weights.items()} }")
    print("-" * 60)
    print("Next: run `python3 train.py` (or upload data/split/*.csv to Colab).")


if __name__ == "__main__":
    main()
