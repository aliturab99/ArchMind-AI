
import torch
import torch.nn.functional as F


def cvae_loss(
    outputs,
    target_polygons,
    target_room_mask,
    target_vertex_mask,
    beta=0.001
):

    predicted_polygons = outputs["polygons"]
    vertex_logits = outputs["vertex_logits"]

    mu = outputs["mu"]
    logvar = outputs["logvar"]

    # Geometry reconstruction
    geometry_mask = (
        target_vertex_mask
        * target_room_mask.unsqueeze(-1)
    )

    geometry_error = F.smooth_l1_loss(
        predicted_polygons,
        target_polygons,
        reduction="none"
    )

    geometry_loss = (
        geometry_error * geometry_mask.unsqueeze(-1)
    ).sum() / (
        geometry_mask.sum() * 2
    ).clamp(min=1)

    # Vertex prediction
    vertex_error = F.binary_cross_entropy_with_logits(
        vertex_logits,
        target_vertex_mask,
        reduction="none"
    )

    vertex_loss = (
        vertex_error * target_room_mask.unsqueeze(-1)
    ).sum() / (
        target_room_mask.sum() * vertex_logits.size(-1)
    ).clamp(min=1)

    # KL divergence
    kl_loss = -0.5 * torch.sum(
        1 + logvar - mu.pow(2) - logvar.exp(),
        dim=1
    ).mean()

    total_loss = (
        geometry_loss
        + 0.25 * vertex_loss
        + beta * kl_loss
    )

    return {
        "total": total_loss,
        "geometry": geometry_loss,
        "vertex": vertex_loss,
        "kl": kl_loss
    }
