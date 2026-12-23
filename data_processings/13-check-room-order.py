
from pathlib import Path
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "canonical_tensors"

data = np.load(DATA_DIR / "train.npz")

room_types = data["room_types"]
room_mask = data["room_mask"]
requirements = data["requirements"]

ROOM_NAMES = [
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

errors = []

for i in range(len(room_types)):

    valid_types = room_types[i][room_mask[i] > 0]

    expected = []

    for room_idx, count in enumerate(requirements[i]):
        expected.extend([room_idx] * int(round(count)))

    actual = valid_types.tolist()

    if actual != expected:
        errors.append({
            "sample": i,
            "actual": actual,
            "expected": expected
        })

print("Total samples:", len(room_types))
print("Ordering errors:", len(errors))

if errors:
    print("\nFirst 3 errors:")

    for error in errors[:3]:
        print(error)
else:
    print("All room slots match the requirement ordering.")
