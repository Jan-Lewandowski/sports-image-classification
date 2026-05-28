import csv
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

DATA_DIR = Path("data")
CSV_PATH = DATA_DIR / "cleaned.csv"
OUTPUT_DIR = Path("outputs/analysis")
SAMPLE_SIZE = 500


def load_dataset():
    rows = []
    with open(CSV_PATH, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append(row)
    return pd.DataFrame(rows)


def file_extensions(df):
    extensions = Counter()
    for name in df["name"]:
        path = DATA_DIR / name
        if path.exists():
            extensions[path.suffix.lower()] += 1
    return extensions


def image_stats(df):
    widths, heights, ratios, channels = [], [], [], []
    color_types = Counter()
    existing = df[df["name"].apply(lambda name: (DATA_DIR / name).exists())]

    sample = existing.sample(min(SAMPLE_SIZE, len(existing)), random_state=42)
    for name in sample["name"]:
        with Image.open(DATA_DIR / name) as image:
            width, height = image.size
            widths.append(width)
            heights.append(height)
            ratios.append(width / height)
            channels.append(len(image.getbands()))

            if image.mode in {"L", "1"}:
                color_types["grayscale"] += 1
            elif image.mode == "RGB":
                color_types["rgb"] += 1
            else:
                color_types["other"] += 1

    return {
        "widths": widths,
        "heights": heights,
        "ratios": ratios,
        "channel_counts": Counter(channels),
        "color_types": color_types,
    }


def format_range(values):
    return f"{min(values):.2f} - {max(values):.2f} (srednia: {sum(values) / len(values):.2f})"


def build_summary(df, extensions, missing_paths, stats):
    class_counts = df["label"].value_counts().sort_index()
    lines = [
        "problem: klasyfikacja wieloklasowa obrazow sportow na podstawie nazwy sportu",
        f"liczba rekordow w csv: {len(df)}",
        f"liczba klas: {df['label'].nunique()}",
        f"liczba istniejacych plikow: {len(df) - len(missing_paths)}",
        f"liczba brakujacych plikow: {len(missing_paths)}",
        "",
        "liczba obrazow na klase:",
    ]
    for label, count in class_counts.items():
        lines.append(f"  {label}: {count}")

    lines.extend(["", "rozszerzenia plikow:"])
    for extension, count in sorted(extensions.items()):
        lines.append(f"  {extension}: {count}")

    if missing_paths:
        lines.extend(["", "brakujace sciezki:"])
        lines.extend(f"  {path}" for path in missing_paths)

    lines.extend(
        [
            "",
            "rozmiary:",
            f"  szerokosc: {format_range(stats['widths'])}",
            f"  wysokosc: {format_range(stats['heights'])}",
            "",
            "proporcje (szerokosc/wysokosc):",
            f"  {format_range(stats['ratios'])}",
            "",
            "liczba kanalow:",
        ]
    )
    for channel_count, count in sorted(stats["channel_counts"].items()):
        lines.append(f"  {channel_count}: {count}")

    lines.extend(
        [
            "",
            "rgb vs grayscale:",
            f"  rgb: {stats['color_types']['rgb']}",
            f"  grayscale: {stats['color_types']['grayscale']}",
            f"  inne: {stats['color_types']['other']}",
        ]
    )
    return "\n".join(lines) + "\n"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset()
    class_counts = df["label"].value_counts().sort_index()
    missing_paths = [
        name for name in df["name"] if not (DATA_DIR / name).exists()
    ]

    with open(OUTPUT_DIR / "class_counts.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["label", "count"])
        for label, count in class_counts.items():
            writer.writerow([label, count])

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(class_counts.index, class_counts.values)
    ax.set_title("Liczba obrazow na klase")
    ax.set_xlabel("Klasa")
    ax.set_ylabel("Liczba obrazow")
    ax.tick_params(axis="x", rotation=90)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "images_per_class.png", dpi=150)
    plt.close(fig)

    stats = image_stats(df)
    summary = build_summary(df, file_extensions(df), missing_paths, stats)
    with open(OUTPUT_DIR / "summary.txt", "w", encoding="utf-8") as handle:
        handle.write(summary)


if __name__ == "__main__":
    main()
