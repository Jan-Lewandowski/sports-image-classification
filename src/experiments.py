import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

from src.data import create_dataloaders
from src.evaluate import (
    predict_neural_network,
    save_confusion_matrix,
    save_learning_curves,
)
from src.models import (
    AdvancedCNN,
    SimpleCNN,
    SimpleMLP,
    count_parameters,
    create_knn_classifier,
    create_mobilenet_v3_transfer,
    create_resnet18_transfer,
)
from src.train import train_model


OUTPUT_DIRS = {
    "before": Path("outputs/before_preprocessing"),
    "after": Path("outputs/after_preprocessing"),
}
BEST_SIMPLE_CNN_CONFIG = {
    "epochs": 50,
    "patience": 8,
    "scheduler_patience": 2,
    "scheduler_factor": 0.5,
}
# Numery klas uzywane na osiach confusion matrix:
# 0: badminton, 1: baseball, 2: basketball, 3: boxing, 4: chess,
# 5: cricket, 6: fencing, 7: football, 8: formula1, 9: gymnastics,
# 10: hockey, 11: ice_hockey, 12: kabaddi, 13: motogp, 14: shooting,
# 15: swimming, 16: table_tennis, 17: tennis, 18: volleyball,
# 19: weight_lifting, 20: wrestling, 21: wwe.


def loader_to_numpy(loader):
    images = []
    labels = []
    for batch_images, batch_labels in loader:
        images.append(batch_images.reshape(len(batch_images), -1).numpy())
        labels.append(batch_labels.numpy())
    return np.concatenate(images), np.concatenate(labels)


def calculate_evaluation_metrics(labels, predictions):
    return {
        "eval_accuracy": accuracy_score(labels, predictions),
        "eval_macro_f1": f1_score(
            labels,
            predictions,
            average="macro",
            zero_division=0,
        ),
    }


def save_metrics(metrics, output_dir):
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)


def print_metrics(metrics):
    print(
        f"Accuracy: {metrics['eval_accuracy']:.4f} | "
        f"Macro-F1: {metrics['eval_macro_f1']:.4f} | "
        f"Training: {metrics['training_time_seconds']:.2f} s"
    )


def run_knn(loaders, classes, args, output_dir):
    train_images, train_labels = loader_to_numpy(loaders["train"])
    evaluation_images, evaluation_labels = loader_to_numpy(
        loaders[args.evaluation_split]
    )

    model = create_knn_classifier(
        n_neighbors=args.n_neighbors,
        weights=args.knn_weights,
        metric=args.knn_metric,
    )
    start_time = time.perf_counter()
    model.fit(train_images, train_labels)
    training_time = time.perf_counter() - start_time

    start_time = time.perf_counter()
    predictions = model.predict(evaluation_images)
    prediction_time = time.perf_counter() - start_time

    save_confusion_matrix(evaluation_labels, predictions, classes, output_dir)
    return {
        **calculate_evaluation_metrics(evaluation_labels, predictions),
        "epochs_trained": 0,
        "parameters": 0,
        "training_time_seconds": training_time,
        "prediction_time_seconds": prediction_time,
    }


def create_neural_model(model_name, args):
    input_channels = 1 if args.grayscale else 3

    if model_name == "mlp":
        return SimpleMLP(
            image_size=args.image_size,
            input_channels=input_channels,
            dropout=args.dropout,
        )

    if model_name == "advanced_cnn":
        return AdvancedCNN(input_channels=input_channels, dropout=args.dropout)

    if model_name in {"resnet18", "mobilenet_v3"}:
        if args.grayscale:
            raise ValueError("Transfer learning models require RGB images.")

        if model_name == "resnet18":
            return create_resnet18_transfer(
                dropout=args.dropout,
                pretrained=args.pretrained,
            )

        return create_mobilenet_v3_transfer(
            dropout=args.dropout,
            pretrained=args.pretrained,
        )

    return SimpleCNN(input_channels=input_channels, dropout=args.dropout)


def get_training_config(model_name, args):
    config = {
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "patience": args.patience,
        "scheduler_patience": None,
        "scheduler_factor": 0.5,
    }
    if model_name == "best-simple-cnn":
        config.update(BEST_SIMPLE_CNN_CONFIG)
    return config


def run_neural_network(model_name, preprocessing, loaders, classes, args, output_dir):
    model = create_neural_model(model_name, args)
    training_config = get_training_config(model_name, args)
    start_time = time.perf_counter()
    model, history = train_model(
        model,
        loaders["train"],
        loaders["valid"],
        **training_config,
        device=args.device,
    )
    training_time = time.perf_counter() - start_time

    start_time = time.perf_counter()
    labels, predictions = predict_neural_network(
        model,
        loaders[args.evaluation_split],
        args.device,
    )
    prediction_time = time.perf_counter() - start_time
    save_learning_curves(history, output_dir)
    save_confusion_matrix(labels, predictions, classes, output_dir)

    best_row = max(history, key=lambda row: row["valid_macro_f1"])
    torch.save(
        {
            "model_name": model_name,
            "model_state_dict": model.state_dict(),
            "classes": classes,
            "image_size": args.image_size,
            "preprocessing": preprocessing,
            "grayscale": args.grayscale,
            "dropout": args.dropout,
            "pretrained": args.pretrained,
            "training_config": training_config,
        },
        output_dir / "model.pt",
    )
    return {
        **calculate_evaluation_metrics(labels, predictions),
        "epochs_trained": len(history),
        "best_epoch": best_row["epoch"],
        "best_valid_loss": best_row["valid_loss"],
        "best_valid_accuracy": best_row["valid_accuracy"],
        "best_valid_macro_f1": best_row["valid_macro_f1"],
        "train_accuracy_at_best": best_row["train_accuracy"],
        "train_macro_f1_at_best": best_row["train_macro_f1"],
        "accuracy_gap": best_row["train_accuracy"] - best_row["valid_accuracy"],
        "parameters": count_parameters(model),
        "training_time_seconds": training_time,
        "prediction_time_seconds": prediction_time,
        "training_config": training_config,
    }


def run_experiment(model_name, preprocessing, args):
    torch.manual_seed(args.random_seed)
    np.random.seed(args.random_seed)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = OUTPUT_DIRS[preprocessing] / f"{timestamp}_{model_name}"
    output_dir.mkdir(parents=True, exist_ok=True)

    loaders, classes = create_dataloaders(
        image_size=args.image_size,
        preprocessing=preprocessing,
        grayscale=args.grayscale,
        batch_size=args.batch_size,
        max_samples_per_split=args.max_samples,
        random_seed=args.random_seed,
    )

    print(f"\nRunning {model_name} with preprocessing={preprocessing}")
    if model_name in {"resnet18", "mobilenet_v3"} and args.image_size != 224:
        print("Recommendation: use --image-size 224 for pretrained models.")

    if model_name == "knn":
        metrics = run_knn(loaders, classes, args, output_dir)
    else:
        metrics = run_neural_network(
            model_name,
            preprocessing,
            loaders,
            classes,
            args,
            output_dir,
        )

    metrics.update(
        {
            "experiment": output_dir.name,
            "model": model_name,
            "preprocessing": preprocessing,
            "evaluation_split": args.evaluation_split,
            "image_size": args.image_size,
            "pretrained": args.pretrained,
            "output_dir": str(output_dir),
        }
    )
    save_metrics(metrics, output_dir)
    print_metrics(metrics)
    print(f"Saved results: {output_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train and evaluate sports classifiers.")
    parser.add_argument(
        "--model",
        choices=(
            "knn",
            "mlp",
            "cnn",
            "best-simple-cnn",
            "advanced_cnn",
            "resnet18",
            "mobilenet_v3",
            "all",
        ),
        default="all",
    )
    parser.add_argument(
        "--preprocessing",
        choices=("before", "after", "both"),
        default="after",
    )
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--grayscale", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--n-neighbors", type=int, default=5)
    parser.add_argument("--knn-weights", choices=("uniform", "distance"), default="distance")
    parser.add_argument("--knn-metric", choices=("euclidean", "manhattan"), default="euclidean")
    parser.add_argument("--evaluation-split", choices=("valid", "test"), default="valid")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.random_seed)
    np.random.seed(args.random_seed)

    models = (
        ("knn", "mlp", "cnn", "advanced_cnn", "resnet18", "mobilenet_v3")
        if args.model == "all"
        else (args.model,)
    )
    preprocessing_variants = (
        ("before", "after")
        if args.preprocessing == "both"
        else (args.preprocessing,)
    )

    for preprocessing in preprocessing_variants:
        OUTPUT_DIRS[preprocessing].mkdir(parents=True, exist_ok=True)
        for model_name in models:
            run_experiment(model_name, preprocessing, args)


if __name__ == "__main__":
    main()
