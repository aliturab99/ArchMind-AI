import json
from pathlib import Path

# ==================== CONFIGURATION ====================
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "raw_cubicasa"
OUTPUT_DIR = DATASET_DIR / "normalized_cubicasa"

FRAME = 1024.0
SPLITS = ["train", "val", "test"]

# ==================== DIRECTORY SETUP ====================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Dataset directory:", DATASET_DIR)
print("Dataset exists:", DATASET_DIR.exists())
print("Output directory:", OUTPUT_DIR)

# ==================== COORDINATE NORMALIZATION ====================

def normalize_point(point):
    """Normalize a 2D coordinate using the original frame."""
    return [point[0] / FRAME,point[1] / FRAME]

def normalize_sample(sample):
    """
    Normalize room polygons, wall coordinates,
    wall thickness, and opening dimensions.

    Original sample remains unchanged.
    """
    # Create an independent copy
    sample = json.loads(json.dumps(sample))
    gt = sample["gt"]

    # Normalize room polygons
    for room in gt.get("rooms", []):
        room["polygon"] = [normalize_point(point) for point in room["polygon"]]

    # Normalize walls and openings
    for wall in gt.get("walls", []):
        wall["start"] = normalize_point(wall["start"])
        wall["end"] = normalize_point(wall["end"])
        wall["thickness"] /= FRAME

        for opening in wall.get("openings", []):
            opening["center"] = normalize_point(opening["center"])
            opening["width"] /= FRAME

    # Update metadata
    gt.setdefault("meta", {})
    gt["meta"]["original_frame"] = FRAME
    gt["meta"]["frame"] = 1.0
    return sample


# ==================== DATASET PROCESSING ====================

def normalize_dataset(split):
    """Normalize an entire JSONL dataset split."""
    input_path = DATASET_DIR / f"{split}.jsonl"
    output_path = OUTPUT_DIR / f"{split}.jsonl"

    if not input_path.exists():
        print(f"[WARNING] Missing dataset: {input_path}")
        return 0

    count = 0

    with open(input_path, "r", encoding="utf-8") as infile, \
        open(output_path, "w", encoding="utf-8") as outfile:
        for line_number, line in enumerate(infile, start=1):

            if not line.strip():
                continue

            try:
                sample = json.loads(line)
                normalized = normalize_sample(sample)
                outfile.write(json.dumps(normalized) + "\n")
                count += 1

            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Error processing {split} at line "f"{line_number}: {error}") from error

    print(f"\n{split.upper()} NORMALIZATION")
    print(f"Normalized samples: {count}")
    print(f"Saved to: {output_path}")
    return count


# ==================== VERIFICATION ====================

def verify_normalization():
    """Inspect one normalized training sample."""
    path = OUTPUT_DIR / "train.jsonl"

    if not path.exists():
        print("[WARNING] Normalized training file not found.")
        return

    with open(path, "r", encoding="utf-8") as file:
        first_line = next((line for line in file if line.strip()),None)

        if first_line is None:
            print("[WARNING] Training dataset is empty.")
            return
        
        sample = json.loads(first_line)

    gt = sample["gt"]
    print("\n" + "=" * 45)
    print(" NORMALIZATION VERIFICATION")
    print("=" * 45)
    print("\nRoom polygon:")
    print(gt["rooms"][0]["polygon"])
    print("\nWall:")
    print(gt["walls"][0])
    print("\nMetadata:")
    print(json.dumps(gt["meta"], indent=2))


# ==================== MAIN ====================

def main():
    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATASET_DIR}"
        )
    print("\nStarting coordinate normalization...")

    total_samples = 0
    for split in SPLITS:
        total_samples += normalize_dataset(split)

    print("\n" + "=" * 45)
    print(" NORMALIZATION COMPLETED")
    print("=" * 45)
    print("Total normalized samples:", total_samples)
    verify_normalization()

if __name__ == "__main__":
    main()
