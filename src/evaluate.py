from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix


def predict_neural_network(model, loader, device="cpu"):
    model.eval()
    labels = []
    predictions = []

    with torch.no_grad():
        for images, batch_labels in loader:
            logits = model(images.to(device))
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            labels.extend(batch_labels.tolist())

    return labels, predictions


def save_confusion_matrix(labels, predictions, classes, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    matrix = confusion_matrix(labels, predictions, labels=list(range(len(classes))))

    fig, ax = plt.subplots(figsize=(16, 14))
    sns.heatmap(
        matrix,
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        ax=ax,
    )
    ax.set_title("Confusion matrix")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.tick_params(axis="x", rotation=90)
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def save_evaluation_details(labels, predictions, classes, output_dir, image_names=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    class_indices = list(range(len(classes)))

    report = classification_report(
        labels,
        predictions,
        labels=class_indices,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    class_rows = [
        {
            "class": class_name,
            "precision": report[class_name]["precision"],
            "recall": report[class_name]["recall"],
            "f1": report[class_name]["f1-score"],
            "support": int(report[class_name]["support"]),
        }
        for class_name in classes
    ]
    pd.DataFrame(class_rows).to_csv(output_dir / "class_metrics.csv", index=False)

    matrix = confusion_matrix(labels, predictions, labels=class_indices)
    confused_pairs = []
    for true_index, true_class in enumerate(classes):
        for predicted_index, predicted_class in enumerate(classes):
            count = int(matrix[true_index, predicted_index])
            if true_index != predicted_index and count:
                confused_pairs.append(
                    {
                        "true_class": true_class,
                        "predicted_class": predicted_class,
                        "count": count,
                    }
                )
    pd.DataFrame(
        confused_pairs,
        columns=("true_class", "predicted_class", "count"),
    ).sort_values("count", ascending=False).to_csv(
        output_dir / "confused_pairs.csv",
        index=False,
    )

    if image_names is not None:
        mistakes = [
            {
                "image": image_name,
                "true_class": classes[label],
                "predicted_class": classes[prediction],
            }
            for image_name, label, prediction in zip(image_names, labels, predictions)
            if label != prediction
        ]
        pd.DataFrame(
            mistakes,
            columns=("image", "true_class", "predicted_class"),
        ).to_csv(output_dir / "misclassified_images.csv", index=False)


def save_learning_curves(history, output_dir):
    output_dir = Path(output_dir)
    history_frame = pd.DataFrame(history)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for axis, metric in zip(axes, ("loss", "accuracy", "macro_f1")):
        axis.plot(history_frame["epoch"], history_frame[f"train_{metric}"], label="train")
        axis.plot(history_frame["epoch"], history_frame[f"valid_{metric}"], label="valid")
        axis.set_title(metric.replace("_", " ").title())
        axis.set_xlabel("Epoch")
        axis.legend()

    fig.tight_layout()
    fig.savefig(output_dir / "learning_curves.png", dpi=150)
    plt.close(fig)
