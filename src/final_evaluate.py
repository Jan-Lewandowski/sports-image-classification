import argparse
import json
import time
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, f1_score

from src.data import create_dataloaders
from src.evaluate import (
    predict_neural_network,
    save_confusion_matrix,
    save_evaluation_details,
)
from src.models import create_mobilenet_v3_transfer


def evaluate_final_checkpoint(checkpoint_path, output_dir, device="cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if checkpoint["model_name"] != "mobilenet_v3":
        raise ValueError("Final evaluation currently expects the selected MobileNetV3.")

    model = create_mobilenet_v3_transfer(
        num_classes=len(checkpoint["classes"]),
        dropout=checkpoint["dropout"],
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    loaders, classes = create_dataloaders(
        image_size=checkpoint["image_size"],
        preprocessing=checkpoint["preprocessing"],
        grayscale=checkpoint["grayscale"],
        batch_size=32,
        random_seed=42,
    )

    start_time = time.perf_counter()
    labels, predictions = predict_neural_network(model, loaders["test"], device)
    prediction_time = time.perf_counter() - start_time

    output_dir.mkdir(parents=True, exist_ok=True)
    save_confusion_matrix(labels, predictions, classes, output_dir)
    save_evaluation_details(
        labels,
        predictions,
        classes,
        output_dir,
        loaders["test"].dataset.rows["name"].tolist(),
    )

    metrics = {
        "model": checkpoint["model_name"],
        "preprocessing": checkpoint["preprocessing"],
        "evaluation_split": "test",
        "test_samples": len(labels),
        "test_accuracy": accuracy_score(labels, predictions),
        "test_macro_f1": f1_score(labels, predictions, average="macro", zero_division=0),
        "prediction_time_seconds": prediction_time,
        "checkpoint": str(checkpoint_path),
    }
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Run the one-time final test evaluation.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/final_test/mobilenet_v3_after"),
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--confirm-final-test", action="store_true")
    args = parser.parse_args()

    if not args.confirm_final_test:
        raise ValueError("Add --confirm-final-test to evaluate the final test split.")
    if (args.output_dir / "metrics.json").exists():
        raise FileExistsError(
            f"Final test metrics already exist: {args.output_dir / 'metrics.json'}"
        )

    metrics = evaluate_final_checkpoint(args.checkpoint, args.output_dir, args.device)
    print(
        f"Final test accuracy: {metrics['test_accuracy']:.4f} | "
        f"Macro-F1: {metrics['test_macro_f1']:.4f}"
    )
    print(f"Saved final test results: {args.output_dir}")


if __name__ == "__main__":
    main()
