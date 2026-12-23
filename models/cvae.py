
import torch
import torch.nn as nn
import torch.nn.functional as F


class ArchMindCVAE(nn.Module):

    def __init__(
        self,
        num_requirements=11,
        num_room_types=11,
        max_rooms=22,
        max_vertices=25,
        latent_dim=128,
        hidden_dim=512
    ):
        super().__init__()

        self.num_requirements = num_requirements
        self.num_room_types = num_room_types
        self.max_rooms = max_rooms
        self.max_vertices = max_vertices
        self.latent_dim = latent_dim

        # Encoder input:
        # Polygon coordinates + vertex masks +
        # room type encoding + room masks + requirements
        encoder_input_dim = (
            max_rooms * max_vertices * 2
            + max_rooms * max_vertices
            + max_rooms * num_room_types
            + max_rooms
            + num_requirements
        )

        self.encoder = nn.Sequential(
            nn.Linear(encoder_input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 256),
            nn.GELU()
        )

        self.mu = nn.Linear(256, latent_dim)
        self.logvar = nn.Linear(256, latent_dim)

        # Decoder
        self.decoder_context = nn.Sequential(
            nn.Linear(latent_dim + num_requirements, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU()
        )

        self.slot_embeddings = nn.Parameter(
            torch.randn(max_rooms, hidden_dim) * 0.02
        )

        self.room_decoder = nn.Sequential(
            nn.Linear(hidden_dim * 2 + num_room_types, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 256),
            nn.GELU()
        )

        self.coordinate_head = nn.Linear(
            256, max_vertices * 2
        )

        self.vertex_head = nn.Linear(
            256, max_vertices
        )

    def encode(
        self,
        requirements,
        room_polygons,
        room_types,
        room_mask,
        vertex_mask
    ):

        type_encoding = F.one_hot(
            room_types.clamp(min=0),
            num_classes=self.num_room_types
        ).float()

        type_encoding = type_encoding * room_mask.unsqueeze(-1)

        geometry = (
            room_polygons * vertex_mask.unsqueeze(-1)
        )

        x = torch.cat([
            geometry.flatten(start_dim=1),
            vertex_mask.flatten(start_dim=1),
            type_encoding.flatten(start_dim=1),
            room_mask,
            requirements
        ], dim=1)

        encoded = self.encoder(x)

        return self.mu(encoded), self.logvar(encoded)

    def reparameterize(self, mu, logvar):

        std = torch.exp(0.5 * logvar)
        epsilon = torch.randn_like(std)

        return mu + epsilon * std

    def build_room_slots(self, requirements):

        counts = requirements.round().long().clamp(min=0)

        cumulative = counts.cumsum(dim=1)
        starts = cumulative - counts

        positions = torch.arange(
            self.max_rooms,
            device=requirements.device
        ).view(1, 1, -1)

        slot_types = (
            (positions >= starts.unsqueeze(-1))
            & (positions < cumulative.unsqueeze(-1))
        )

        slot_types = slot_types.float().transpose(1, 2)

        room_mask = (
            torch.arange(
                self.max_rooms,
                device=requirements.device
            ).unsqueeze(0)
            < counts.sum(dim=1, keepdim=True)
        ).float()

        return slot_types, room_mask

    def decode(self, z, requirements):

        slot_types, room_mask = self.build_room_slots(
            requirements
        )

        context = self.decoder_context(
            torch.cat([z, requirements], dim=1)
        )

        context = context.unsqueeze(1).expand(
            -1, self.max_rooms, -1
        )

        slots = self.slot_embeddings.unsqueeze(0).expand(
            requirements.size(0), -1, -1
        )

        decoder_input = torch.cat([
            context,
            slots,
            slot_types
        ], dim=-1)

        decoded = self.room_decoder(decoder_input)

        polygons = torch.sigmoid(
            self.coordinate_head(decoded)
        ).view(
            -1, self.max_rooms, self.max_vertices, 2
        )

        vertex_logits = self.vertex_head(decoded)

        return polygons, vertex_logits, room_mask

    def forward(
        self,
        requirements,
        room_polygons,
        room_types,
        room_mask,
        vertex_mask
    ):

        mu, logvar = self.encode(
            requirements,
            room_polygons,
            room_types,
            room_mask,
            vertex_mask
        )

        z = self.reparameterize(mu, logvar)

        polygons, vertex_logits, generated_room_mask = (
            self.decode(z, requirements)
        )

        return {
            "polygons": polygons,
            "vertex_logits": vertex_logits,
            "room_mask": generated_room_mask,
            "mu": mu,
            "logvar": logvar
        }