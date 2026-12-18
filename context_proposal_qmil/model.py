"""Context Proposal-QMIL architecture.

Frames are encoded with an ImageNet-22k-pretrained ConvNeXt-Tiny and averaged into
segment tokens. A shared quality scorer drives two branches: singleton aggregation
of segment tokens with Entmax-1.5, and top-k aggregation of contextual proposals
built from consecutive segments. A utility gate adds the contextual feature to the
singleton feature as a gated residual.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import timm
import torch
import torch.nn as nn

from .normalization import entmax15


ENCODER_NAME = "convnext_tiny_in22k"


@dataclass(frozen=True)
class ContextWindow:
    start: int
    end: int
    length: int


def enumerate_context_windows(segment_count: int, max_length: int) -> tuple[ContextWindow, ...]:
    if not 2 <= int(max_length) <= int(segment_count):
        raise ValueError("max_length must be between 2 and segment_count")
    return tuple(
        ContextWindow(start, start + length - 1, length)
        for length in range(2, int(max_length) + 1)
        for start in range(int(segment_count) - length + 1)
    )


def context_iou_matrix(windows: tuple[ContextWindow, ...]) -> torch.Tensor:
    output = torch.zeros(len(windows), len(windows), dtype=torch.float32)
    for row, first in enumerate(windows):
        for col, second in enumerate(windows):
            intersection = max(0, min(first.end, second.end) - max(first.start, second.start) + 1)
            union = first.length + second.length - intersection
            output[row, col] = float(intersection) / float(union)
    return output


class ConvNeXtTinyEncoder(nn.Module):
    def __init__(self, *, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(
            "convnext_tiny.fb_in22k", pretrained=pretrained, features_only=True, out_indices=(3,)
        )
        self.feature_dim = int(self.backbone.feature_info.channels()[0])

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        feature_map = self.backbone(frames.contiguous(memory_format=torch.channels_last))[0]
        return feature_map.mean(dim=(-2, -1))


class QualityScorer(nn.Module):
    def __init__(self, dimension: int, dropout: float):
        super().__init__()
        hidden = max(64, dimension // 4)
        self.net = nn.Sequential(nn.Linear(dimension, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.net(values).squeeze(-1)


class LearnableOrderDescriptor(nn.Module):
    """Proposal descriptor: window mean, order-modulated endpoint change, and length embedding."""

    def __init__(self, dimension: int, segment_count: int, windows: tuple[ContextWindow, ...]):
        super().__init__()
        self.dimension = int(dimension)
        self.segment_count = int(segment_count)
        self.windows = windows
        self.mean_norm = nn.LayerNorm(dimension)
        self.delta_norm = nn.LayerNorm(dimension)
        self.mean_projection = nn.Linear(dimension, dimension, bias=False)
        self.delta_projection = nn.Linear(dimension, dimension, bias=False)
        self.length_embedding = nn.Embedding(segment_count + 1, dimension)
        self.length_projection = nn.Linear(dimension, dimension, bias=False)
        hidden = max(64, dimension // 4)
        self.order_gate = nn.Sequential(
            nn.Linear(3 * dimension, hidden), nn.GELU(), nn.Linear(hidden, 1)
        )
        self.proposal_norm = nn.LayerNorm(dimension)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.eye_(self.mean_projection.weight)
        nn.init.zeros_(self.delta_projection.weight)
        nn.init.zeros_(self.length_embedding.weight)
        nn.init.xavier_uniform_(self.length_projection.weight)
        nn.init.constant_(self.order_gate[-1].bias, -2.0)

    def forward(self, segment_tokens: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        means, deltas, lengths = [], [], []
        for window in self.windows:
            values = segment_tokens[:, window.start : window.end + 1]
            means.append(values.mean(dim=1))
            deltas.append(values[:, -1] - values[:, 0])
            lengths.append(window.length)
        mean = torch.stack(means, dim=1)
        delta = torch.stack(deltas, dim=1)
        length_ids = torch.tensor(lengths, dtype=torch.long, device=segment_tokens.device)
        length = self.length_embedding(length_ids).unsqueeze(0).expand(segment_tokens.size(0), -1, -1)
        beta = torch.sigmoid(self.order_gate(torch.cat([self.mean_norm(mean), self.delta_norm(delta), length], dim=-1)))
        raw = self.mean_projection(mean) + beta * self.delta_projection(delta) + self.length_projection(length)
        return self.proposal_norm(raw), {
            "mean": mean,
            "delta": delta,
            "length_ids": length_ids,
            "length_embedding": length,
            "beta": beta.squeeze(-1),
        }


class ContextProposalQMIL(nn.Module):
    """The same aggregation code path for classification and EF regression."""

    def __init__(
        self,
        *,
        task: str,
        max_context_length: int,
        context_topk: int,
        temperature: float,
        score_dropout: float = 0.0,
        video_dropout: float = 0.5,
        segment_count: int = 6,
        frames_per_segment: int = 3,
        encoder: str = ENCODER_NAME,
        pretrained: bool = True,
    ):
        super().__init__()
        if task not in {"classification", "regression"}:
            raise ValueError("task must be classification or regression")
        if encoder != ENCODER_NAME:
            raise ValueError(f"Unsupported encoder {encoder!r}; expected {ENCODER_NAME!r}")
        self.task = task
        self.encoder_name = encoder
        self.segment_count = int(segment_count)
        self.frames_per_segment = int(frames_per_segment)
        self.max_context_length = int(max_context_length)
        self.context_topk = int(context_topk)
        self.temperature = float(temperature)
        self.windows = enumerate_context_windows(self.segment_count, self.max_context_length)
        if not 1 <= self.context_topk <= len(self.windows):
            raise ValueError(f"context_topk must be in [1,{len(self.windows)}]")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")

        self.frame_encoder = ConvNeXtTinyEncoder(pretrained=pretrained)
        self.feature_dim = self.frame_encoder.feature_dim

        dimension = self.feature_dim
        output_dim = 2 if task == "classification" else 1
        self.segment_norm = nn.LayerNorm(dimension)
        self.quality_scorer = QualityScorer(dimension, score_dropout)
        self.context_descriptor = LearnableOrderDescriptor(dimension, self.segment_count, self.windows)
        self.singleton_norm = nn.LayerNorm(dimension)
        self.context_norm = nn.LayerNorm(dimension)
        hidden = max(64, dimension // 4)
        self.utility_gate = nn.Sequential(
            nn.Linear(3 * dimension, hidden), nn.GELU(), nn.Linear(hidden, 1)
        )
        nn.init.constant_(self.utility_gate[-1].bias, -2.0)
        self.context_residual = nn.Linear(dimension, dimension, bias=False)
        nn.init.zeros_(self.context_residual.weight)
        self.fused_norm = nn.LayerNorm(dimension)
        self.task_head = nn.Sequential(nn.Dropout(video_dropout), nn.Linear(dimension, output_dim))
        self.frame_head = nn.Linear(dimension, output_dim)
        self.register_buffer("context_iou", context_iou_matrix(self.windows), persistent=False)

    def encode_frames(self, clips: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if clips.dim() != 6:
            raise ValueError("clips must have shape [B,S,F,C,H,W]")
        batch, segments, frames, channels, height, width = clips.shape
        if (segments, frames) != (self.segment_count, self.frames_per_segment):
            raise ValueError(
                f"clips must contain {self.segment_count} segments of {self.frames_per_segment} frames"
            )
        flat = clips.reshape(batch * segments * frames, channels, height, width)
        frame_features = self.frame_encoder(flat).reshape(batch, segments, frames, self.feature_dim)
        segment_tokens = self.segment_norm(frame_features.mean(dim=2))
        return frame_features, segment_tokens

    def _context_weights(self, scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        top = torch.topk(scores, self.context_topk, dim=1, largest=True, sorted=True)
        selected = top.indices
        # CUDA autocast promotes softmax to float32. Cast back explicitly so
        # scatter and the proposal tensor keep one well-defined dtype.
        selected_weights = torch.softmax(top.values / self.temperature, dim=1).to(dtype=scores.dtype)
        weights = torch.zeros_like(scores).scatter(1, selected, selected_weights)
        return weights, selected

    def aggregate(self, segment_tokens: torch.Tensor) -> dict[str, Any]:
        singleton_scores = self.quality_scorer(segment_tokens)
        singleton_weights = entmax15(singleton_scores, dim=1)
        singleton_feature = (singleton_weights.unsqueeze(-1) * segment_tokens).sum(dim=1)

        context_tokens, parts = self.context_descriptor(segment_tokens)
        context_scores = self.quality_scorer(context_tokens)
        context_weights, selected_indices = self._context_weights(context_scores)
        context_feature = (context_weights.unsqueeze(-1) * context_tokens).sum(dim=1)

        singleton_normalized = self.singleton_norm(singleton_feature)
        context_normalized = self.context_norm(context_feature)
        gate_input = torch.cat(
            [singleton_normalized, context_normalized, (singleton_normalized - context_normalized).abs()], dim=-1
        )
        gate_logits = self.utility_gate(gate_input)
        gate = torch.sigmoid(gate_logits)
        fused_feature = self.fused_norm(singleton_feature + gate * self.context_residual(context_feature))

        pair_mass = context_weights.unsqueeze(2) * context_weights.unsqueeze(1)
        upper = torch.triu(self.context_iou.to(pair_mass.dtype), diagonal=1)
        raw_overlap = gate.squeeze(-1).square() * (pair_mass * upper).sum(dim=(1, 2))
        return {
            "singleton_scores": singleton_scores,
            "singleton_weights": singleton_weights,
            "singleton_feature": singleton_feature,
            "context_tokens": context_tokens,
            "context_scores": context_scores,
            "context_weights": context_weights,
            "context_feature": context_feature,
            "context_parts": parts,
            "selected_context_indices": selected_indices,
            "gate": gate,
            "gate_logits": gate_logits,
            "fused_feature": fused_feature,
            "raw_overlap_penalty": raw_overlap,
            "overlap_loss": raw_overlap.mean(),
        }

    def forward(self, clips: torch.Tensor) -> dict[str, Any]:
        frame_features, segment_tokens = self.encode_frames(clips)
        output = self.aggregate(segment_tokens)
        output["frame_features"] = frame_features
        output["segment_tokens"] = segment_tokens
        output["prediction_seg"] = self.task_head(output["singleton_feature"])
        output["prediction_ctx"] = self.task_head(output["context_feature"])
        output["prediction_fused"] = self.task_head(output["fused_feature"])
        output["frame_outputs"] = self.frame_head(frame_features)
        return output


def build_model(config: dict[str, Any], *, pretrained: bool) -> ContextProposalQMIL:
    return ContextProposalQMIL(
        task=config["task"],
        encoder=config["encoder"],
        max_context_length=int(config["max_context_length"]),
        context_topk=int(config["context_topk"]),
        temperature=float(config["temperature"]),
        score_dropout=float(config["score_dropout"]),
        video_dropout=float(config["video_dropout"]),
        segment_count=int(config["segment_count"]),
        frames_per_segment=int(config["frames_per_segment"]),
        pretrained=pretrained,
    )
