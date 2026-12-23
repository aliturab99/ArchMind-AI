
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

from models.cvae import ArchMindCVAE
from models.losses import cvae_loss


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "canonical_tensors"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load training tensors
data = np.load(DATA_DIR / "train.npz")

requirements = torch.from_numpy(data["requirements"]).float()
room_polygons = torch.from_numpy(data["room_polygons"]).float()
room_types = torch.from_numpy(data["room_types"]).long()
room_mask = torch.from_numpy(data["room_mask"]).float()
vertex_mask = torch.from_numpy(data["vertex_mask"]).float()

dataset = TensorDataset(
    requirements,
    room_polygons,
    room_types,
    room_mask,
    vertex_mask
)

train_loader = DataLoader(
    dataset,
    batch_size=16,
    shuffle=True
)

# Initialize model
model = ArchMindCVAE().to(device)

# Get one batch
batch = next(iter(train_loader))

requirements, room_polygons, room_types, room_mask, vertex_mask = [
    tensor.to(device) for tensor in batch
]

# Forward pass
outputs = model(
    requirements,
    room_polygons,
    room_types,
    room_mask,
    vertex_mask
)

losses = cvae_loss(
    outputs,
    room_polygons,
    room_mask,
    vertex_mask
)

print("Device:", device)
print("Generated polygons:", outputs["polygons"].shape)
print("Vertex logits:", outputs["vertex_logits"].shape)

for name, value in losses.items():
    print(f"{name}: {value.item():.6f}")

print("CVAE forward pass successful.")

