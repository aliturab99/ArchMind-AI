
import numpy as np
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
ORIGINAL_DIR = PROJECT_DIR / "processed_tensors"
CANONICAL_DIR = PROJECT_DIR / "canonical_tensors"

print("Starting canonicalization validation...", flush=True)


def canonical_wall_rows(walls):
    rows = []

    for wall in walls:
        wall = wall.copy()

        start = wall[:2].copy()
        end = wall[2:4].copy()

        # Treat endpoints as an unordered pair
        if (start[1], start[0]) > (end[1], end[0]):
            start, end = end, start

        row = np.concatenate([start, end, wall[4:]])
        rows.append(row)

    if not rows:
        return np.empty((0, 6))

    rows = np.array(rows)

    # Sort complete wall rows, preserving feature relationships
    order = np.lexsort(tuple(rows[:, col] for col in reversed(range(6))))

    return rows[order]


for split in ["train", "val", "test"]:

    print(f"\nChecking {split}...", flush=True)

    with np.load(ORIGINAL_DIR / f"{split}.npz") as a:
        original = {k: a[k] for k in a.files}

    with np.load(CANONICAL_DIR / f"{split}.npz") as b:
        canonical = {k: b[k] for k in b.files}

    errors = []
    n = len(original["sample_ids"])

    def polygon_area(points):
        x, y = points[:, 0], points[:, 1]
        return abs(0.5 * np.sum(
            x * np.roll(y, -1) - np.roll(x, -1) * y
        ))

    for i in range(n):

        if original["sample_ids"][i] != canonical["sample_ids"][i]:
            errors.append((i, "sample_id_changed"))
            continue

        old_rooms = np.where(original["room_mask"][i] == 1)[0]
        new_rooms = np.where(canonical["room_mask"][i] == 1)[0]

        old_types = original["room_types"][i, old_rooms]
        new_types = canonical["room_types"][i, new_rooms]

        if not np.array_equal(
            np.bincount(old_types, minlength=11),
            np.bincount(new_types, minlength=11)
        ):
            errors.append((i, "room_categories_changed"))

        old_areas = []
        new_areas = []

        for r in old_rooms:
            count = int(original["vertex_mask"][i, r].sum())
            old_areas.append((
                int(original["room_types"][i, r]),
                polygon_area(original["room_polygons"][i, r, :count])
            ))

        for r in new_rooms:
            count = int(canonical["vertex_mask"][i, r].sum())
            new_areas.append((
                int(canonical["room_types"][i, r]),
                polygon_area(canonical["room_polygons"][i, r, :count])
            ))

        old_areas.sort()
        new_areas.sort()

        if len(old_areas) != len(new_areas) or not np.allclose(
            np.array(old_areas), np.array(new_areas), atol=1e-6
        ):
            errors.append((i, "polygon_geometry_changed"))

        old_walls = original["wall_features"][i][
            original["wall_mask"][i] == 1
        ]
        new_walls = canonical["wall_features"][i][
            canonical["wall_mask"][i] == 1
        ]

        if not np.allclose(
            canonical_wall_rows(old_walls),
            canonical_wall_rows(new_walls),
            atol=1e-6
        ):
            errors.append((i, "wall_features_changed"))

        old_opening_counts = original["opening_mask"][i].sum()
        new_opening_counts = canonical["opening_mask"][i].sum()

        if old_opening_counts != new_opening_counts:
            errors.append((i, "opening_count_changed"))

        old_links = original["room_wall"][i].sum()
        new_links = canonical["room_wall"][i].sum()

        if old_links != new_links:
            errors.append((i, "room_wall_relationships_changed"))

        if i % 500 == 0:
            print(f"{split}: {i}/{n}", flush=True)

    print(f"{split} errors: {len(errors)}", flush=True)
    print("Examples:", errors[:10], flush=True)

print("\nCanonicalization validation completed.", flush=True)
