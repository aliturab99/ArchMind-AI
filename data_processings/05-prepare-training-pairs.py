
import json
from pathlib import Path
from collections import Counter


# ==================== CONFIGURATION ====================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_DIR / "raw_cubicasa" / "normalized_cubicasa"
OUTPUT_DIR = PROJECT_DIR / "raw_cubicasa" / "training_pairs"

SPLITS = ["train", "val", "test"]


# ==================== DIRECTORY SETUP ====================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Dataset directory:", DATASET_DIR)
print("Dataset exists:", DATASET_DIR.exists())
print("Output directory:", OUTPUT_DIR)


# ==================== TRAINING PAIR GENERATION ====================

def create_training_pair(sample):
    """
    Create an input-target training pair.

    Input:
        Room requirements (room counts and total rooms).

    Target:
        Normalized room and wall geometry.
    """

    gt = sample["gt"]

    rooms = gt.get("rooms", [])
    walls = gt.get("walls", [])

    # Input: room requirements
    room_counts = Counter(room["label"].lower() for room in rooms)

    input_data = {"room_counts": dict(room_counts),"total_rooms": len(rooms)}

    # Target: normalized floor-plan geometry
    target_data = {"rooms": rooms,"walls": walls}

    return {"id": sample["id"],"input": input_data,"target": target_data}


# ==================== DATASET PROCESSING ====================

def process_split(split):
    """Generate training pairs for a dataset split."""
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
                pair = create_training_pair(sample)
                outfile.write(json.dumps(pair) + "\n")

                count += 1

            except (json.JSONDecodeError, KeyError, TypeError, AttributeError) as error:
                raise ValueError(f"Error processing {split} at line " f"{line_number}: {error}") from error

    print(f"\n{split.upper()} TRAINING PAIRS")
    print(f"Total pairs: {count}")
    print(f"Saved to: {output_path}")

    return count


# ==================== VERIFICATION ====================

def verify_training_pairs():
    """Inspect one generated training pair."""
    path = OUTPUT_DIR / "train.jsonl"

    if not path.exists():
        print("[WARNING] Training pairs file not found.")
        return

    with open(path, "r", encoding="utf-8") as file:
        first_line = next((line for line in file if line.strip()),None)

        if first_line is None:
            print("[WARNING] Training pairs file is empty.")
            return
        
        example = json.loads(first_line)

    print("\n" + "=" * 45)
    print(" TRAINING PAIR VERIFICATION")
    print("=" * 45)

    print("\nINPUT:")
    print(json.dumps(example["input"], indent=2))
    print("\nTARGET SUMMARY:")
    print("Rooms:", len(example["target"]["rooms"]))
    print("Walls:", len(example["target"]["walls"]))

    if example["target"]["rooms"]:
        print("\nFIRST ROOM:")
        print(json.dumps(
            example["target"]["rooms"][0],
            indent=2
        ))

    if example["target"]["walls"]:
        print("\nFIRST WALL:")
        print(json.dumps(example["target"]["walls"][0],indent=2))


# ==================== MAIN ====================

def main():
    if not DATASET_DIR.exists():
        raise FileNotFoundError(f"Normalized dataset directory not found: {DATASET_DIR}")
    
    print("\nGenerating ArchMind training pairs...")

    total_pairs = 0
    for split in SPLITS:
        total_pairs += process_split(split)

    print("\n" + "=" * 45)
    print(" TRAINING PAIR GENERATION COMPLETED")
    print("=" * 45)
    print("Total training pairs:", total_pairs)

    verify_training_pairs()


if __name__ == "__main__":
    main()
