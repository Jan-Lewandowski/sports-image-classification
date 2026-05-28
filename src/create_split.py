import csv
from pathlib import Path

from sklearn.model_selection import train_test_split

DATA_DIR = Path("data")
OUTPUT_PATH = Path("outputs/splits.csv")
VALID_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42

def main() -> None:
  rows = []
  with open(DATA_DIR / "cleaned.csv", newline="", encoding="utf-8") as handle:
    for row in csv.DictReader(handle):
      if (DATA_DIR / row["name"]).exists():
        rows.append({"name": row["name"], "label": row["label"]})

  labels = [row["label"] for row in rows]
  train, temp, _, temp_labels = train_test_split(
    rows,
    labels,
    test_size=VALID_RATIO + TEST_RATIO,
    random_state=RANDOM_SEED,
    stratify=labels,
  )
  valid, test = train_test_split(
    temp,
    test_size=TEST_RATIO / (VALID_RATIO + TEST_RATIO),
    random_state=RANDOM_SEED,
    stratify=temp_labels,
  )

  split_rows = (
    [{**row, "split": "train"} for row in train]
    + [{**row, "split": "valid"} for row in valid]
    + [{**row, "split": "test"} for row in test]
  )

  OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
  with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=["name", "label", "split"])
    writer.writeheader()
    writer.writerows(split_rows)

if __name__ == "__main__":
  main()
