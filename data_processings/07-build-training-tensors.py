import json
import numpy as np
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = PROJECT_DIR / "raw_cubicasa" / "training_pairs"
OUTPUT_DIR = PROJECT_DIR / "processed_tensors"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "val", "test"]

# Fixed dimensions based on dataset audit
MAX_ROOMS = 22
MAX_WALLS = 79
MAX_VERTICES = 25
MAX_OPENINGS = 8

# Consistent category IDs
ROOM_TYPES = [
    "bedroom",
    "bath",
    "corridor",
    "foyer",
    "kitchen",
    "living",
    "wic",
    "utility",
    "store",
    "undefined",
    "balcony"
]

ROOM_TO_ID = {
    name: idx for idx, name in enumerate(ROOM_TYPES)
}

WALL_TYPES = {
    "interior": 0,
    "exterior": 1
}

OPENING_TYPES = {
    "door": 0,
    "window": 1
}


def process_sample(sample):

    rooms = sample["target"]["rooms"]
    walls = sample["target"]["walls"]

    # Safety checks: never silently truncate annotations
    if len(rooms) > MAX_ROOMS:
        raise ValueError(f"Too many rooms: {sample['id']}")

    if len(walls) > MAX_WALLS:
        raise ValueError(f"Too many walls: {sample['id']}")

    # Input: room-count requirements
    requirements = np.zeros(len(ROOM_TYPES), dtype=np.float32)

    for room in rooms:
        label = room["label"].lower()

        if label not in ROOM_TO_ID:
            raise ValueError(f"Unknown room label: {label}")

        requirements[ROOM_TO_ID[label]] += 1

    # Target: room polygons
    room_polygons = np.zeros(
        (MAX_ROOMS, MAX_VERTICES, 2),
        dtype=np.float32
    )

    room_types = np.full(
        MAX_ROOMS, -1, dtype=np.int64
    )

    room_mask = np.zeros(MAX_ROOMS, dtype=np.float32)

    vertex_mask = np.zeros(
        (MAX_ROOMS, MAX_VERTICES),
        dtype=np.float32
    )

    # Target: wall features
    # [start_x, start_y, end_x, end_y, thickness, wall_type]
    wall_features = np.zeros(
        (MAX_WALLS, 6),
        dtype=np.float32
    )

    wall_mask = np.zeros(MAX_WALLS, dtype=np.float32)

    # Target: openings
    # [center_x, center_y, width, opening_type]
    opening_features = np.zeros(
        (MAX_WALLS, MAX_OPENINGS, 4),
        dtype=np.float32
    )

    opening_mask = np.zeros(
        (MAX_WALLS, MAX_OPENINGS),
        dtype=np.float32
    )

    # Target: room-wall relationship
    room_wall = np.zeros(
        (MAX_ROOMS, MAX_WALLS),
        dtype=np.float32
    )

    wall_id_to_index = {
        wall["id"]: idx
        for idx, wall in enumerate(walls)
    }

    # Process rooms
    for room_idx, room in enumerate(rooms):

        polygon = room["polygon"]

        if len(polygon) > MAX_VERTICES:
            raise ValueError(
                f"Too many vertices in {sample['id']}"
            )

        room_polygons[room_idx, :len(polygon)] = polygon

        room_types[room_idx] = ROOM_TO_ID[
            room["label"].lower()
        ]

        room_mask[room_idx] = 1

        vertex_mask[room_idx, :len(polygon)] = 1

        # Build room-wall relationships
        for wall_id in room["walls"]:

            if wall_id not in wall_id_to_index:
                raise ValueError(
                    f"Missing wall reference: {wall_id}"
                )

            wall_idx = wall_id_to_index[wall_id]

            room_wall[room_idx, wall_idx] = 1

    # Process walls
    for wall_idx, wall in enumerate(walls):

        if wall["type"] not in WALL_TYPES:
            raise ValueError(
                f"Unknown wall type: {wall['type']}"
            )

        wall_features[wall_idx] = [
            *wall["start"],
            *wall["end"],
            wall["thickness"],
            WALL_TYPES[wall["type"]]
        ]

        wall_mask[wall_idx] = 1

        openings = wall.get("openings", [])

        if len(openings) > MAX_OPENINGS:
            raise ValueError(
                f"Too many openings in {sample['id']}"
            )

        for opening_idx, opening in enumerate(openings):

            if opening["type"] not in OPENING_TYPES:
                raise ValueError(
                    f"Unknown opening type: {opening['type']}"
                )

            opening_features[wall_idx, opening_idx] = [
                *opening["center"],
                opening["width"],
                OPENING_TYPES[opening["type"]]
            ]

            opening_mask[wall_idx, opening_idx] = 1

    return {
        "requirements": requirements,
        "room_polygons": room_polygons,
        "room_types": room_types,
        "room_mask": room_mask,
        "vertex_mask": vertex_mask,
        "wall_features": wall_features,
        "wall_mask": wall_mask,
        "opening_features": opening_features,
        "opening_mask": opening_mask,
        "room_wall": room_wall,
    }


# Process each split independently
for split in SPLITS:

    input_path = INPUT_DIR / f"{split}.jsonl"

    results = []
    sample_ids = []

    with open(input_path, "r", encoding="utf-8") as f:

        for line in f:

            if not line.strip():
                continue

            sample = json.loads(line)

            results.append(process_sample(sample))
            sample_ids.append(sample["id"])

    # Stack individual samples into batch arrays
    tensors = {
        key: np.stack([item[key] for item in results])
        for key in results[0]
    }

    tensors["sample_ids"] = np.array(sample_ids)

    output_path = OUTPUT_DIR / f"{split}.npz"

    np.savez_compressed(output_path, **tensors)

    print(f"\n{split.upper()}")
    print("Samples:", len(results))
    print("Saved:", output_path)

    for key, value in tensors.items():
        print(f"{key}: {value.shape}")