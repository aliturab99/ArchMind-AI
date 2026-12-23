import json
from pathlib import Path
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "raw_cubicasa" / "training_pairs"

SPLITS = ["train", "val", "test"]


def analyze_split(split):
    path = DATA_DIR / f"{split}.jsonl"

    room_counts = []
    wall_counts = []
    vertex_counts = []
    opening_counts = []

    for line in open(path, encoding="utf-8"):
        sample = json.loads(line)
        target = sample["target"]

        rooms = target["rooms"]
        walls = target["walls"]

        room_counts.append(len(rooms))
        wall_counts.append(len(walls))

        for room in rooms:
            vertex_counts.append(len(room["polygon"]))

        for wall in walls:
            opening_counts.append(len(wall.get("openings", [])))

    print(f"\n--- {split.upper()} ---")

    for name, values in [
        ("Rooms per plan", room_counts),
        ("Walls per plan", wall_counts),
        ("Vertices per room", vertex_counts),
        ("Openings per wall", opening_counts),
    ]:
        print(f"\n{name}")
        print("Maximum:", max(values))
        print("Mean:", round(float(np.mean(values)), 2))
        print("95th percentile:", round(float(np.percentile(values, 95)), 2))
        print("99th percentile:", round(float(np.percentile(values, 99)), 2))


for split in SPLITS:
    analyze_split(split)