"""
Utility helpers: plotting and metric formatting.

Author: Md Firoz Kabir
"""

import json
import matplotlib.pyplot as plt


def plot_history(history_json: str, out_path: str):
    with open(history_json) as f:
        history = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history["loss"], label="train")
    axes[0].plot(history["val_loss"], label="val")
    axes[0].set_title("Training and Validation Loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].legend()

    axes[1].plot(history["accuracy"], label="train")
    axes[1].plot(history["val_accuracy"], label="val")
    axes[1].set_title("Training and Validation Accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def format_classification_report_markdown(report: dict, class_names: list) -> str:
    header = "| Class | Precision | Recall | F1 | Support |\n|---|---|---|---|---|\n"
    rows = []
    for cls in class_names:
        r = report[cls]
        rows.append(
            f"| {cls} | {r['precision']:.2f} | {r['recall']:.2f} | "
            f"{r['f1-score']:.2f} | {int(r['support'])} |"
        )
    rows.append(
        f"| **Accuracy** | | | **{report['accuracy']:.2f}** | "
        f"{int(report['macro avg']['support'])} |"
    )
    return header + "\n".join(rows)
