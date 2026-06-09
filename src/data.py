from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.transforms import create_transforms


DATA_DIR = Path("data")
SPLIT_PATH = Path("outputs/splits.csv")


class SportsImageDataset(Dataset):
    def __init__(self, rows, class_to_index, transform=None, grayscale=False):
        self.rows = rows.reset_index(drop=True)
        self.class_to_index = class_to_index
        self.transform = transform
        self.image_mode = "L" if grayscale else "RGB"

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        with Image.open(DATA_DIR / row["name"]) as image:
            image = image.convert(self.image_mode)
            if self.transform:
                image = self.transform(image)

        label = self.class_to_index[row["label"]]
        return image, label


def load_split_rows(max_samples_per_split=None, random_seed=42):
    rows = pd.read_csv(SPLIT_PATH)
    rows = rows[rows["name"].apply(lambda name: (DATA_DIR / name).exists())]

    if max_samples_per_split:
        sampled = []
        for _, split_rows in rows.groupby("split"):
            sample_size = min(max_samples_per_split, len(split_rows))
            sampled.append(split_rows.sample(sample_size, random_state=random_seed))
        rows = pd.concat(sampled, ignore_index=True)

    return rows


def create_dataloaders(
    image_size=64,
    preprocessing="before",
    grayscale=False,
    batch_size=32,
    max_samples_per_split=None,
    random_seed=42,
):
    rows = load_split_rows(max_samples_per_split, random_seed)
    classes = sorted(pd.read_csv(SPLIT_PATH)["label"].unique())
    class_to_index = {label: index for index, label in enumerate(classes)}

    train_transform, evaluation_transform = create_transforms(
        image_size=image_size,
        preprocessing=preprocessing,
        grayscale=grayscale,
    )

    datasets = {}
    loaders = {}
    for split in ("train", "valid", "test"):
        transform = train_transform if split == "train" else evaluation_transform
        datasets[split] = SportsImageDataset(
            rows[rows["split"] == split],
            class_to_index,
            transform,
            grayscale,
        )
        loaders[split] = DataLoader(
            datasets[split],
            batch_size=batch_size,
            shuffle=split == "train",
            num_workers=0,
            generator=torch.Generator().manual_seed(random_seed),
        )

    return loaders, classes
