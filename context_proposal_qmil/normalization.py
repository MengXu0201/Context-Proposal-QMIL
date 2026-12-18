"""Entmax-1.5 normalization used for singleton segment aggregation."""

from __future__ import annotations

import torch


def entmax15(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    if not logits.is_floating_point():
        raise TypeError("entmax15 requires floating-point logits")
    dim = dim if dim >= 0 else logits.dim() + dim
    scaled = logits / 2
    scaled = scaled - scaled.max(dim=dim, keepdim=True).values
    ordered = scaled.sort(dim=dim, descending=True).values
    shape = [1] * logits.dim()
    shape[dim] = ordered.size(dim)
    rho = torch.arange(1, ordered.size(dim) + 1, device=logits.device, dtype=logits.dtype).view(shape)
    mean = ordered.cumsum(dim) / rho
    mean_sq = ordered.square().cumsum(dim) / rho
    delta = ((1 - rho * (mean_sq - mean.square())) / rho).clamp_min(0)
    thresholds = mean - delta.sqrt()
    support = (thresholds <= ordered).sum(dim=dim, keepdim=True).clamp_min(1)
    tau = thresholds.gather(dim, support - 1)
    probabilities = torch.clamp(scaled - tau, min=0).square()
    return probabilities / probabilities.sum(dim=dim, keepdim=True).clamp_min(torch.finfo(probabilities.dtype).tiny)
