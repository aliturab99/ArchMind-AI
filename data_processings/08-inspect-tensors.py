import numpy as np
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "processed_tensors"

data = np.load(DATA_DIR / "train.npz")

print("Available tensors:")

for key in data.files:
    print(key, data[key].shape, data[key].dtype)


# Inspect first floor plan
idx = 0

print("\nFirst floor plan")

print("Sample ID:", data["sample_ids"][idx])

print("Requirements:")
print(data["requirements"][idx])

print("Actual room count:")
print(int(data["room_mask"][idx].sum()))

print("Actual wall count:")
print(int(data["wall_mask"][idx].sum()))

print("Actual vertex count:")
print(int(data["vertex_mask"][idx].sum()))

print("Actual opening count:")
print(int(data["opening_mask"][idx].sum()))

print("Room-wall relationships:")
print(int(data["room_wall"][idx].sum()))