"""Patch correspondence and differentiable temporal scoring for DA."""
import torch
import torch.nn.functional as F


def local_mask(device):
    axis = torch.arange(16, device=device)
    xy = torch.cartesian_prod(axis, axis)
    return (xy[:, None] - xy[None]).abs().amax(-1) > 1


@torch.no_grad()
def match(z, outside):
    """z contains consecutive normalized teacher patch features from one video."""
    sim = torch.bmm(z[:-1], z[1:].transpose(1, 2))
    sim.masked_fill_(outside, -torch.inf)
    return sim.argmax(2), sim.argmax(1)


def patch_errors(taps, reconstructed):
    return torch.stack([1 - F.cosine_similarity(t, r, dim=-1)
                        for t, r in zip(taps, reconstructed, strict=True)], dim=1)


def offset(d, fwd, bwd):
    """Aligned neighbor average minus center. Missing sides repeat the center."""
    right = d[1:].gather(2, fwd[:, None].expand_as(d[1:])) - d[:-1]
    left = d[:-1].gather(2, bwd[:, None].expand_as(d[:-1])) - d[1:]
    return (F.pad(right, (0, 0, 0, 0, 0, 1)) + F.pad(left, (0, 0, 0, 0, 1, 0))) * .5


def aggregate(d, alpha=.5):
    taps = d.topk(5, -1).values.mean(-1)
    if taps.size(1) == 4:
        return taps.mean(1)
    groups = taps.reshape(-1, 4, 3)
    return ((1 - alpha) * groups.mean(-1) + alpha * groups.max(-1).values).mean(1)
