
import json
import numpy as np
from pathlib import Path
from collections import Counter


# ==================== CONFIGURATION ====================

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "raw_cubicasa"

SPLITS = {
    "train": RAW_DIR / "train.jsonl",
    "val": RAW_DIR / "val.jsonl",
    "test": RAW_DIR / "test.jsonl",
}


# ==================== LOAD DATASET ====================

def load_dataset():
    """Load all CubiCasa5K JSONL splits."""
    datasets = {}
    for split, path in SPLITS.items():
        if not path.exists():
            print(f"[WARNING] Missing dataset: {path}")
            continue

        with open(path, "r", encoding="utf-8") as file:
            datasets[split] = [
                json.loads(line)
                for line in file
                if line.strip()
            ]
        print(f"{split}: {len(datasets[split])} floor plans")
    return datasets


# ==================== COORDINATE ANALYSIS ====================

def analyze_coordinates(split, samples):
    """Analyze coordinate ranges across rooms and walls."""
    x_values = []
    y_values = []

    for sample in samples:
        gt = sample.get("gt", {})
        # Room polygon coordinates
        for room in gt.get("rooms", []):
            for x, y in room.get("polygon", []):
                x_values.append(x)
                y_values.append(y)

        # Wall endpoint coordinates
        for wall in gt.get("walls", []):
            for point in [wall.get("start"), wall.get("end")]:
                if isinstance(point, list) and len(point) == 2:
                    x_values.append(point[0])
                    y_values.append(point[1])

    print(f"\n{'=' * 40}")
    print(f" {split.upper()} COORDINATE ANALYSIS")
    print(f"{'=' * 40}")

    if not x_values or not y_values:
        print("No coordinates available.")
        return

    print("X min:", np.min(x_values))
    print("X max:", np.max(x_values))
    print("Y min:", np.min(y_values))
    print("Y max:", np.max(y_values))


# ==================== FRAME METADATA ANALYSIS ====================

def analyze_frame_metadata(split, samples):
    """Analyze unique frame metadata across a dataset split."""
    frames = Counter(
        json.dumps(sample.get("gt", {}).get("meta", {}).get("frame"),sort_keys=True )
        for sample in samples
    )

    print(f"\n{'=' * 40}")
    print(f" {split.upper()} FRAME METADATA")
    print(f"{'=' * 40}")
    print("Unique frames:", len(frames))
    
    print("\nMost common frames:")
    for frame, count in frames.most_common(10):
        print(f"{frame}: {count}")


# ==================== EXAMPLE METADATA ====================

def show_example_metadata(datasets):
    """Display metadata from the first training sample."""
    if "train" not in datasets or not datasets["train"]:
        print("\n[WARNING] No training samples available.")
        return

    metadata = (datasets["train"][0].get("gt", {}).get("meta", {}))

    print(f"\n{'=' * 40}")
    print(" EXAMPLE FLOOR PLAN METADATA")
    print(f"{'=' * 40}")
    print(json.dumps(metadata, indent=2))


# ==================== MAIN ====================

def main():
    print("\nLoading CubiCasa5K dataset...\n")
    datasets = load_dataset()
    if not datasets:
        raise FileNotFoundError(f"No JSONL dataset splits found in {RAW_DIR}")

    for split, samples in datasets.items():
        analyze_coordinates(split, samples)

    for split, samples in datasets.items():
        analyze_frame_metadata(split, samples)

    show_example_metadata(datasets)
    print("\nDataset analysis completed!")


if __name__ == "__main__":
    main()
