from pathlib import Path
import pandas as pd

# ==================== CONFIGURATION ====================
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "raw_cubicasa"

CUBICASA_TO_SCHEMA = {
    "bedroom": "bedroom",
    "bath": "bath",
    "kitchen": "kitchen",
    "living": "living",
    "balcony": "balcony",
    "store": "store",
    "foyer": "entrance",
}

UNMAPPED_LABELS = {
    "corridor",
    "utility",
    "wic",
    "undefined",
}

SPLITS = {
    "train": RAW_DIR / "train.jsonl",
    "val": RAW_DIR / "val.jsonl",
    "test": RAW_DIR / "test.jsonl",
}

# ==================== DATA PROCESSING ====================

def align_roles_with_schema(roles: list) -> list:
    """
    Map CubiCasa room labels to ArchMind schema labels.
    Preserve labels that are not explicitly mapped.
    """
    if not isinstance(roles, list):
        return []
    return [CUBICASA_TO_SCHEMA.get(role, role)for role in roles]


def count_schema_room_types(room_types: list) -> dict:
    """
    Count occurrences of each room type.
    """
    counts = {}
    for room_type in room_types:
        counts[room_type] = counts.get(room_type, 0) + 1
    return counts


def enhance_data(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    """
    Add ArchMind-compatible room labels and room counts.
    """
    df = df.copy()
    df["schemaRoomTypes"] = df["roles"].apply(align_roles_with_schema)
    df["roomCounts"] = df["schemaRoomTypes"].apply(count_schema_room_types)
    output_path = RAW_DIR / f"{split_name}.csv"
    df.to_csv(output_path,index=False,header=True,encoding="utf-8")
    print(f"[SUCCESS] {split_name}: {len(df)} samples processed")
    print(f"          Saved to: {output_path}")
    return df


# ==================== MAIN ====================

def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for split_name, file_path in SPLITS.items():
        if not file_path.exists():
            print(f"[WARNING] Missing file: {file_path}")
            continue
        print(f"\nProcessing {split_name}...")
        df = pd.read_json(file_path, lines=True)
        enhance_data(df, split_name)

    print("\nDataset preprocessing completed!")

if __name__ == "__main__":
    main()
