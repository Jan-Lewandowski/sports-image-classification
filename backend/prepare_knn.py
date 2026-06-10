from pathlib import Path

import joblib
import numpy as np

from src.data import create_dataloaders
from src.models import create_knn_classifier


OUTPUT_PATH = Path("backend/artifacts/knn_before.joblib")


def loader_to_numpy(loader):
    images = []
    labels = []
    for batch_images, batch_labels in loader:
        images.append(batch_images.reshape(len(batch_images), -1).numpy())
        labels.append(batch_labels.numpy())
    return np.concatenate(images), np.concatenate(labels)


def main():
    loaders, classes = create_dataloaders(
        image_size=64,
        preprocessing="before",
        batch_size=32,
        random_seed=42,
    )
    train_images, train_labels = loader_to_numpy(loaders["train"])
    model = create_knn_classifier(
        n_neighbors=5,
        weights="distance",
        metric="euclidean",
    )
    model.fit(train_images, train_labels)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "classes": classes,
            "image_size": 64,
            "preprocessing": "before",
        },
        OUTPUT_PATH,
        compress=3,
    )
    print(f"Saved kNN artifact: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
