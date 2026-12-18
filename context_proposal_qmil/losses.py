"""Utility-supervised gated loss with branch, risk-control, overlap, and frame terms."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def task_loss_per_sample(prediction: torch.Tensor, target: torch.Tensor, task: str) -> torch.Tensor:
    if task == "classification":
        return F.cross_entropy(prediction, target.long(), reduction="none")
    if task == "regression":
        return (prediction.reshape(-1) - target.float().reshape(-1)).square()
    raise ValueError(f"Unknown task {task!r}")


def frame_loss(output: torch.Tensor, target: torch.Tensor, task: str) -> torch.Tensor:
    if task == "classification":
        expanded = target.long()[:, None, None].expand(output.shape[:3]).reshape(-1)
        return F.cross_entropy(output.reshape(-1, output.size(-1)), expanded)
    expanded = target.float().reshape(-1, 1, 1).expand(output.shape[:3])
    return F.mse_loss(output.squeeze(-1), expanded)


def utility_gated_loss(
    output: dict[str, Any],
    target: torch.Tensor,
    *,
    task: str,
    utility_temperature: float,
    risk_margin: float,
    lambda_branch: float,
    lambda_gate: float,
    lambda_risk: float,
    lambda_overlap: float,
    lambda_frame: float = 0.1,
) -> dict[str, torch.Tensor]:
    if utility_temperature <= 0:
        raise ValueError("utility_temperature must be positive")
    loss_seg = task_loss_per_sample(output["prediction_seg"], target, task)
    loss_ctx = task_loss_per_sample(output["prediction_ctx"], target, task)
    loss_fused = task_loss_per_sample(output["prediction_fused"], target, task)
    utility_logit = ((loss_seg.detach() - loss_ctx.detach()) / float(utility_temperature)).clamp(-10, 10)
    target_gate = torch.sigmoid(utility_logit)
    predicted_gate = output["gate"].reshape(-1)
    # BCE(g, target) is evaluated through the pre-sigmoid scalar logit. This is
    # algebraically identical and is the CUDA-autocast-safe formulation.
    gate_logits = output.get("gate_logits")
    if gate_logits is None:
        gate_logits = torch.logit(predicted_gate.clamp(1e-6, 1.0 - 1e-6))
    gate = F.binary_cross_entropy_with_logits(gate_logits.reshape(-1), target_gate.float())
    risk_per_sample = F.relu(loss_fused - loss_seg.detach() - float(risk_margin))
    risk = risk_per_sample.mean()
    branch = 0.5 * loss_seg.mean() + 0.5 * loss_ctx.mean()
    frames = frame_loss(output["frame_outputs"], target, task)
    overlap = output["overlap_loss"]
    fused = loss_fused.mean()
    total = (
        fused
        + float(lambda_branch) * branch
        + float(lambda_frame) * frames
        + float(lambda_gate) * gate
        + float(lambda_risk) * risk
        + float(lambda_overlap) * overlap
    )
    return {
        "total": total,
        "fused": fused,
        "branch": branch,
        "singleton": loss_seg.mean(),
        "context": loss_ctx.mean(),
        "frame": frames,
        "gate": gate,
        "risk": risk,
        "overlap": overlap,
        "loss_seg_per_sample": loss_seg,
        "loss_ctx_per_sample": loss_ctx,
        "loss_fused_per_sample": loss_fused,
        "target_gate": target_gate,
        "gate_target_absolute_error": (predicted_gate - target_gate).abs(),
        "risk_violation_per_sample": risk_per_sample,
        "risk_violation_indicator": (risk_per_sample > 0).to(loss_fused.dtype),
    }
