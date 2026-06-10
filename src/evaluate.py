"""
Evaluate trained mango leaf disease model.

Outputs:
  - classification report (precision, recall, F1 per class)
  - confusion matrix
  - overall test accuracy

Author: Md Firoz Kabir
"""

import argparse
import os
import json

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
)

from tensorflow.keras.models import load_model

from data_loader import build_test_generator, CLASS_NAMES


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True, help="Path to .h5 weights file")
    p.add_argument("--test_dir", default="data/test")
    p.add_argument("--out_dir", default="results")
    p.add_argument("--batch_size", type=int, default=32)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    test_gen = build_test_generator(args.test_dir, args.batch_size)
    model = load_model(args.weights)

    probs = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(probs, axis=1)
    y_true = test_gen.classes

    report = classification_report(
        y_true, y_pred,
        target_names=CLASS_NAMES,
        digits=4,
        output_dict=True,
    )
    text_report = classification_report(
        y_true, y_pred,
        target_names=CLASS_NAMES,
        digits=4,
    )
    accuracy = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    with open(os.path.join(args.out_dir, "classification_report.txt"), "w") as f:
        f.write(f"Overall accuracy: {accuracy:.4f}\n\n")
        f.write(text_report)

    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump({"accuracy": float(accuracy), "report": report}, f, indent=2)

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "confusion_matrix.png"), dpi=200)
    plt.close()

    print(f"Test accuracy: {accuracy:.4f}")
    print(f"Results saved to {args.out_dir}/")


if __name__ == "__main__":
    main()
