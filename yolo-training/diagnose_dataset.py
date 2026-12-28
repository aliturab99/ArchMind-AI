# from pathlib import Path
# from collections import Counter

# root = Path("floor-plan-dataset")

# for split in ["train", "valid", "val", "test"]:

#     label_dir = root / split / "labels"

#     if not label_dir.exists():
#         continue

#     counts = Counter()
#     mixed = []

#     for file in label_dir.glob("*.txt"):
#         types = set()

#         for line in file.read_text().splitlines():
#             parts = line.split()

#             if not parts:
#                 continue

#             n = len(parts)

#             if n == 5:
#                 types.add("detection")

#             elif n >= 7 and (n - 1) % 2 == 0:
#                 types.add("segmentation")

#             else:
#                 types.add("invalid")

#         counts.update(types)

#         if "detection" in types and "segmentation" in types:
#             mixed.append(file.name)

#     print(f"\n{split.upper()}")
#     print(counts)
#     print("Mixed annotation files:", len(mixed))

#     for name in mixed[:10]:
#         print(" ", name)

from pathlib import Path
from collections import defaultdict

file = Path(
    "floor-plan-dataset/train/labels/"
    "10-marla-house-design_jpg.rf.3c0e9e979c6d0c0c0e4fcf9a3bb7bfa7.txt"
)

groups = defaultdict(list)

for line in file.read_text().splitlines():
    parts = line.split()

    if not parts:
        continue

    class_id = int(float(parts[0]))

    if len(parts) == 5:
        groups["detection"].append(class_id)
    else:
        groups["segmentation"].append(class_id)

print("Detection classes:", groups["detection"])
print("Segmentation classes:", groups["segmentation"])
print("Original annotation:")
print(file.read_text())