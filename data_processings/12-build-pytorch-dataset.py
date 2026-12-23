
import numpy as np
import torch

from pathlib import Path
from torch.utils.data import Dataset, DataLoader


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "canonical_tensors"

BATCH_SIZE = 16
NUM_WORKERS = 0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", DEVICE)


class FloorPlanDataset(Dataset):

    def __init__(self, split):

        file_path = DATA_DIR / f"{split}.npz"

        with np.load(file_path) as archive:
            self.data = {
                key: archive[key].copy()
                for key in archive.files
            }

        print(
            f"{split}: loaded {len(self.data['sample_ids'])} samples"
        )

    def __len__(self):
        return len(self.data["sample_ids"])

    def __getitem__(self, index):

        return {
            "requirements": torch.tensor(
                self.data["requirements"][index],
                dtype=torch.float32
            ),

            "room_polygons": torch.tensor(
                self.data["room_polygons"][index],
                dtype=torch.float32
            ),

            "room_types": torch.tensor(
                self.data["room_types"][index],
                dtype=torch.long
            ),

            "room_mask": torch.tensor(
                self.data["room_mask"][index],
                dtype=torch.float32
            ),

            "vertex_mask": torch.tensor(
                self.data["vertex_mask"][index],
                dtype=torch.float32
            ),

            "sample_id": str(
                self.data["sample_ids"][index]
            )
        }


# Create datasets
train_dataset = FloorPlanDataset("train")
val_dataset = FloorPlanDataset("val")
test_dataset = FloorPlanDataset("test")


# Create dataloaders
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS
)


# Inspect one batch
batch = next(iter(train_loader))

print("\nBatch verification:")

for key, value in batch.items():

    if isinstance(value, torch.Tensor):
        print(key, value.shape, value.dtype)

    else:
        print(key, value[:3])


print("\nDataset sizes:")
print("Train:", len(train_dataset))
print("Validation:", len(val_dataset))
print("Test:", len(test_dataset))

print("\nDataLoader batches:")
print("Train:", len(train_loader))
print("Validation:", len(val_loader))
print("Test:", len(test_loader))

print("\nPyTorch dataset preparation completed.")
