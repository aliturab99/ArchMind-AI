
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

with np.load(ROOT / "processed_tensors/train.npz") as a:
    old = {k: a[k] for k in a.files}

with np.load(ROOT / "canonical_tensors/train.npz") as b:
    new = {k: b[k] for k in b.files}

i = 0

old_mask = old["wall_mask"][i] == 1
new_mask = new["wall_mask"][i] == 1

old_walls = old["wall_features"][i, old_mask]
new_walls = new["wall_features"][i, new_mask]

def normalize_wall(w):
    w = w.copy()

    start = tuple(w[:2])
    end = tuple(w[2:4])

    if (start[1], start[0]) > (end[1], end[0]):
        w[:2], w[2:4] = w[2:4].copy(), w[:2].copy()

    return w

old_rows = sorted(
    [tuple(normalize_wall(w)) for w in old_walls]
)

new_rows = sorted(
    [tuple(normalize_wall(w)) for w in new_walls]
)

print("Original wall count:", len(old_walls))
print("Canonical wall count:", len(new_walls))
print("Original first 3 walls:")
print(old_walls[:3])

print("\nCanonical first 3 walls:")
print(new_walls[:3])

print("\nWall collections identical:", np.allclose(
    np.array(old_rows),
    np.array(new_rows),
    atol=1e-6
))

print("\nOriginal first normalized wall:")
print(old_rows[0])

print("\nCanonical first normalized wall:")
print(new_rows[0])