
import numpy as np
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "processed_tensors"

print("Starting tensor validation...", flush=True)

for split in ["train", "val", "test"]:

    print(f"\nLoading {split}...", flush=True)

    with np.load(DATA_DIR / f"{split}.npz") as archive:
        data = {key: archive[key] for key in archive.files}

    sample_count = len(data["sample_ids"])
    errors = []

    print(f"Loaded {sample_count} samples.", flush=True)

    for i in range(sample_count):

        if i % 500 == 0:
            print(f"{split}: {i}/{sample_count}", flush=True)

        room_indices = np.where(data["room_mask"][i] == 1)[0]
        wall_indices = np.where(data["wall_mask"][i] == 1)[0]

        actual_counts = np.bincount(
            data["room_types"][i, room_indices],
            minlength=11
        )

        if not np.array_equal(
            actual_counts,
            data["requirements"][i].astype(int)
        ):
            errors.append((i, "room_count_mismatch"))

        for r in room_indices:
            if data["vertex_mask"][i, r].sum() < 3:
                errors.append((i, "invalid_vertex_mask"))

        active_vertices = data["room_polygons"][i][
            data["vertex_mask"][i] == 1
        ]

        if not np.all(np.isfinite(active_vertices)):
            errors.append((i, "non_finite_coordinates"))

        if np.any(active_vertices < 0) or np.any(active_vertices > 1):
            errors.append((i, "coordinate_out_of_range"))

        relationships = data["room_wall"][i]

        if np.any((relationships != 0) & (relationships != 1)):
            errors.append((i, "invalid_relationship"))

        if np.any(relationships[room_indices][:, ~np.isin(
            np.arange(relationships.shape[1]), wall_indices
        )] != 0):
            errors.append((i, "relationship_to_padded_wall"))

        active_walls = data["wall_features"][i, wall_indices]

        if not np.all(np.isfinite(active_walls)):
            errors.append((i, "invalid_wall_features"))

        for w in wall_indices:
            active_openings = data["opening_features"][i, w][
                data["opening_mask"][i, w] == 1
            ]

            if not np.all(np.isfinite(active_openings)):
                errors.append((i, "invalid_openings"))

    print(f"{split} errors: {len(errors)}", flush=True)
    print("Examples:", errors[:10], flush=True)

print("\nValidation finished.", flush=True)
