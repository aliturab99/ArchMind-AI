# import numpy as np
# from pathlib import Path

# PROJECT_DIR = Path(__file__).resolve().parent.parent
# DATA_DIR = PROJECT_DIR / "processed_tensors"

# for split in ["train", "val", "test"]:
#     data = np.load(DATA_DIR / f"{split}.npz")
#     errors = []

#     for i in range(len(data["sample_ids"])):
#         # Active room and wall indices
#         room_indices = np.where(data["room_mask"][i] == 1)[0]
#         wall_indices = np.where(data["wall_mask"][i] == 1)[0]

#         # 1. Requirements must match room types
#         actual_counts = np.bincount(
#             data["room_types"][i, room_indices],
#             minlength=11
#         )

#         if not np.array_equal(
#             actual_counts,
#             data["requirements"][i].astype(int)
#         ):
#             errors.append((i, "room_count_mismatch"))

#         # 2. All active room polygons must have vertices
#         for r in room_indices:
#             if data["vertex_mask"][i, r].sum() < 3:
#                 errors.append((i, "invalid_vertex_mask"))

#         # 3. All active coordinates must be normalized
#         active_vertices = data["room_polygons"][i][
#             data["vertex_mask"][i] == 1
#         ]

#         if not np.all(np.isfinite(active_vertices)):
#             errors.append((i, "non_finite_coordinates"))

#         if np.any(active_vertices < 0) or np.any(active_vertices > 1):
#             errors.append((i, "coordinate_out_of_range"))

#         # 4. Check room-wall references
#         active_relationships = data["room_wall"][i]

#         if np.any(active_relationships[room_indices] > 1):
#             errors.append((i, "invalid_relationship"))

#         # 5. Check wall features
#         active_walls = data["wall_features"][i, wall_indices]

#         if not np.all(np.isfinite(active_walls)):
#             errors.append((i, "invalid_wall_features"))

#         # 6. Check opening features
#         for w in wall_indices:
#             active_openings = data["opening_features"][i, w][
#                 data["opening_mask"][i, w] == 1
#             ]

#             if not np.all(np.isfinite(active_openings)):
#                 errors.append((i, "invalid_openings"))

#     print(f"\n--- {split.upper()} ---")
#     print("Total samples:", len(data["sample_ids"]))
#     print("Errors:", len(errors))

#     if errors:
#         print("First errors:", errors[:10])
#     else:
#         print("All tensor checks passed!")

import numpy as np
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "processed_tensors"

print("Starting tensor validation...", flush=True)

for split in ["train", "val", "test"]:
    print(f"\nLoading {split}...", flush=True)
    file_path = DATA_DIR / f"{split}.npz"

    if not file_path.exists():
        print(f"Missing file: {file_path}", flush=True)
        continue

    with np.load(file_path) as data:
        print(f"Samples: {len(data['sample_ids'])}", flush=True)
        errors = []

        for i in range(len(data["sample_ids"])):
            if i % 100 == 0:
                print(f"{split}: {i}/{len(data['sample_ids'])}", flush=True)

            room_indices = np.where(data["room_mask"][i] == 1)[0]
            wall_indices = np.where(data["wall_mask"][i] == 1)[0]

            actual_counts = np.bincount(data["room_types"][i, room_indices],minlength=11)

            if not np.array_equal(actual_counts,data["requirements"][i].astype(int)):
                errors.append((i, "room_count_mismatch"))

            for r in room_indices:
                if data["vertex_mask"][i, r].sum() < 3:
                    errors.append((i, "invalid_vertex_mask"))

            active_vertices = data["room_polygons"][i][data["vertex_mask"][i] == 1]

            if not np.all(np.isfinite(active_vertices)):
                errors.append((i, "non_finite_coordinates"))

            if np.any(active_vertices < 0) or np.any(active_vertices > 1):
                errors.append((i, "coordinate_out_of_range"))

            if np.any(data["room_wall"][i] < 0) or np.any(data["room_wall"][i] > 1):
                errors.append((i, "invalid_relationship"))

            active_walls = data["wall_features"][i, wall_indices]

            if not np.all(np.isfinite(active_walls)):
                errors.append((i, "invalid_wall_features"))

            for w in wall_indices:
                active_openings = data["opening_features"][i, w][data["opening_mask"][i, w] == 1]

                if not np.all(np.isfinite(active_openings)):
                    errors.append((i, "invalid_openings"))

        print(f"{split} errors: {len(errors)}", flush=True)
        print("Examples:", errors[:10], flush=True)

print("\nValidation finished.", flush=True)
