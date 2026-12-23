
import numpy as np
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
SOURCE_DIR = PROJECT_DIR / "processed_tensors"
OUTPUT_DIR = PROJECT_DIR / "canonical_tensors"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def canonicalize_polygon(points):
    """Consistent direction and starting vertex."""
    points = points.copy()

    # Signed polygon area
    x = points[:, 0]
    y = points[:, 1]

    area = 0.5 * np.sum(
        x * np.roll(y, -1) - np.roll(x, -1) * y
    )

    # Force consistent orientation
    if area < 0:
        points = points[::-1]

    # Start at topmost vertex, then leftmost
    start = min(
        range(len(points)),
        key=lambda i: (points[i, 1], points[i, 0])
    )

    return np.roll(points, -start, axis=0)


def process_split(split):

    print(f"\nProcessing {split}...", flush=True)

    with np.load(SOURCE_DIR / f"{split}.npz") as archive:
        data = {key: archive[key] for key in archive.files}

    n = len(data["sample_ids"])

    for i in range(n):

        # -------------------------
        # 1. Canonicalize rooms
        # -------------------------

        room_indices = np.where(data["room_mask"][i] == 1)[0]

        room_records = []

        for r in room_indices:

            vertex_count = int(data["vertex_mask"][i, r].sum())

            polygon = data["room_polygons"][i, r, :vertex_count]

            polygon = canonicalize_polygon(polygon)

            room_type = int(data["room_types"][i, r])

            centroid = polygon.mean(axis=0)

            room_records.append({
                "type": room_type,
                "polygon": polygon,
                "old_index": r,
                "centroid": centroid
            })

        room_records.sort(
            key=lambda item: (
                item["type"],
                item["centroid"][1],
                item["centroid"][0]
            )
        )

        old_room_indices = [r["old_index"] for r in room_records]

        data["room_polygons"][i] = 0
        data["room_types"][i] = -1
        data["room_mask"][i] = 0
        data["vertex_mask"][i] = 0

        for new_r, record in enumerate(room_records):

            polygon = record["polygon"]
            count = len(polygon)

            data["room_polygons"][i, new_r, :count] = polygon
            data["room_types"][i, new_r] = record["type"]
            data["room_mask"][i, new_r] = 1
            data["vertex_mask"][i, new_r, :count] = 1

        # -------------------------
        # 2. Canonicalize walls
        # -------------------------

        wall_indices = np.where(data["wall_mask"][i] == 1)[0]

        wall_records = []

        for w in wall_indices:

            wall = data["wall_features"][i, w].copy()

            start = wall[0:2].copy()
            end = wall[2:4].copy()

            # Consistent endpoint direction
            if (start[1], start[0]) > (end[1], end[0]):
                wall[0:2] = end
                wall[2:4] = start

            midpoint = (wall[0:2] + wall[2:4]) / 2

            wall_records.append({
                "old_index": w,
                "features": wall,
                "sort_key": (
                    wall[5],
                    midpoint[1],
                    midpoint[0],
                    wall[1],
                    wall[0]
                )
            })

        wall_records.sort(key=lambda item: item["sort_key"])

        # -------------------------
        # 3. Rebuild wall arrays
        # -------------------------

        old_wall_features = data["wall_features"][i].copy()
        old_opening_features = data["opening_features"][i].copy()
        old_opening_mask = data["opening_mask"][i].copy()
        old_room_wall = data["room_wall"][i].copy()

        data["wall_features"][i] = 0
        data["wall_mask"][i] = 0
        data["opening_features"][i] = 0
        data["opening_mask"][i] = 0
        data["room_wall"][i] = 0

        for new_w, record in enumerate(wall_records):

            old_w = record["old_index"]

            data["wall_features"][i, new_w] = record["features"]
            data["wall_mask"][i, new_w] = 1

            # Preserve and sort openings
            opening_indices = np.where(old_opening_mask[old_w] == 1)[0]

            openings = old_opening_features[old_w, opening_indices]

            if len(openings):
                order = np.lexsort((openings[:, 0], openings[:, 1]))
                openings = openings[order]

                data["opening_features"][i, new_w, :len(openings)] = openings
                data["opening_mask"][i, new_w, :len(openings)] = 1

        # -------------------------
        # 4. Rebuild room-wall links
        # -------------------------

        for new_r, old_r in enumerate(old_room_indices):

            for new_w, record in enumerate(wall_records):

                old_w = record["old_index"]

                data["room_wall"][i, new_r, new_w] = (
                    old_room_wall[old_r, old_w]
                )

        if i % 500 == 0:
            print(f"{split}: {i}/{n}", flush=True)

    output_path = OUTPUT_DIR / f"{split}.npz"

    np.savez_compressed(output_path, **data)

    print(f"Saved: {output_path}", flush=True)


for split in ["train", "val", "test"]:
    process_split(split)

print("\nCanonicalization completed.", flush=True)
