"""Optimization, early stopping, best-checkpoint selection, and inference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .losses import utility_gated_loss
from .metrics import classification_metrics, regression_metrics
from .utils import canonical_hash, denormalize_ef, to_json, write_csv


CHECKPOINT_FORMAT = "context-proposal-qmil-checkpoint-v1"
LOSS_NAMES = ("total", "fused", "branch", "singleton", "context", "frame", "gate", "risk", "overlap")


def make_optimizer(model: torch.nn.Module, *, encoder_lr: float, new_lr: float, weight_decay: float):
    encoder_ids = {id(parameter) for parameter in model.frame_encoder.parameters()}
    encoder = [parameter for parameter in model.parameters() if id(parameter) in encoder_ids and parameter.requires_grad]
    new = [parameter for parameter in model.parameters() if id(parameter) not in encoder_ids and parameter.requires_grad]
    return torch.optim.AdamW(
        [
            {"params": encoder, "lr": encoder_lr, "name": "frame_encoder"},
            {"params": new, "lr": new_lr, "name": "new_modules"},
        ],
        weight_decay=weight_decay,
    )


def loss_kwargs(config: dict[str, Any]) -> dict[str, Any]:
    return {
        "task": config["task"],
        "utility_temperature": config["utility_temperature"],
        "risk_margin": config["risk_margin"],
        "lambda_branch": config["lambda_branch"],
        "lambda_gate": config["lambda_gate"],
        "lambda_risk": config["lambda_risk"],
        "lambda_overlap": config["lambda_overlap"],
        "lambda_frame": config["lambda_frame"],
    }


@torch.no_grad()
def predict(
    model: torch.nn.Module, loader, *, device: torch.device, config: dict[str, Any]
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Fused-branch predictions and metrics: malignant probability or EF in percent."""
    model.eval()
    classification = config["task"] == "classification"
    rows: list[dict[str, Any]] = []
    for batch in loader:
        clips = batch["clip"].to(device, non_blocking=True)
        output = model(clips)
        if classification:
            prediction = torch.softmax(output["prediction_fused"], dim=1)[:, 1]
        else:
            prediction = denormalize_ef(output["prediction_fused"].reshape(-1), config["ef_mean"], config["ef_std"])
        for index in range(clips.size(0)):
            rows.append(
                {
                    "video_id": str(batch["video_id"][index]),
                    "target": int(batch["target"][index]) if classification else float(batch["true_ef"][index]),
                    "prediction": float(prediction[index]),
                    "gate": float(output["gate"][index]),
                }
            )
    targets = [row["target"] for row in rows]
    predictions = [row["prediction"] for row in rows]
    metrics = classification_metrics(targets, predictions) if classification else regression_metrics(targets, predictions)
    return metrics, rows


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    if checkpoint.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"Not a Context Proposal-QMIL checkpoint: {path}")
    if canonical_hash(checkpoint["config"]) != checkpoint["config_hash"]:
        raise ValueError(f"Checkpoint configuration hash mismatch: {path}")
    return checkpoint


def train_model(
    model: torch.nn.Module,
    *,
    train_loader,
    validation_loader,
    output_dir: Path,
    config: dict[str, Any],
    checkpoint_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    config_hash = canonical_hash(config)
    (output_dir / "config.json").write_text(
        json.dumps({"config": config, "config_hash": config_hash}, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = make_optimizer(
        model,
        encoder_lr=config["encoder_lr"],
        new_lr=config["new_module_lr"],
        weight_decay=config["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["max_epochs"], eta_min=config["eta_min"]
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history: list[dict[str, Any]] = []
    best_score = -float("inf")
    best_epoch = 0
    stale = 0
    best_path = output_dir / "best.pth"
    for epoch in range(1, int(config["max_epochs"]) + 1):
        model.train()
        sums = {name: 0.0 for name in LOSS_NAMES}
        examples = 0
        for batch in train_loader:
            clips = batch["clip"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                output = model(clips)
                losses = utility_gated_loss(output, target, **loss_kwargs(config))
            scaler.scale(losses["total"]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["max_grad_norm"])
            scaler.step(optimizer)
            scaler.update()
            count = clips.size(0)
            examples += count
            for name in sums:
                sums[name] += float(losses[name].detach()) * count
        validation_metrics, _ = predict(model, validation_loader, device=device, config=config)
        score = validation_metrics["auc"] if config["task"] == "classification" else -validation_metrics["mae"]
        if not np.isfinite(score):
            raise ValueError(
                "Validation AUC is undefined: the validation records must contain both benign (label 0) "
                "and malignant (label 1) videos."
                if config["task"] == "classification"
                else "Validation EF MAE is undefined: check the validation EF values and videos."
            )
        history.append(
            {
                "epoch": epoch,
                **{f"training_{name}_loss": value / max(1, examples) for name, value in sums.items()},
                "validation_metrics": validation_metrics,
                "selection_score_higher_is_better": score,
                "encoder_lr": optimizer.param_groups[0]["lr"],
                "new_module_lr": optimizer.param_groups[1]["lr"],
            }
        )
        (output_dir / "history.json").write_text(to_json(history), encoding="utf-8")
        if np.isfinite(score) and score > best_score:
            best_score = float(score)
            best_epoch = epoch
            stale = 0
            torch.save(
                {
                    **(checkpoint_metadata or {}),
                    "format": CHECKPOINT_FORMAT,
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "validation_metrics": validation_metrics,
                    "config": config,
                    "config_hash": config_hash,
                },
                best_path,
            )
        else:
            stale += 1
        scheduler.step()
        if stale >= int(config["patience"]):
            break
    if not best_path.is_file():
        raise RuntimeError("Training produced no finite validation score, so no checkpoint was saved")
    checkpoint = load_checkpoint(best_path, map_location=device)
    if checkpoint["config_hash"] != config_hash:
        raise RuntimeError("Checkpoint configuration hash mismatch")
    model.load_state_dict(checkpoint["model_state"])
    metrics, rows = predict(model, validation_loader, device=device, config=config)
    write_csv(rows, output_dir / "validation_predictions.csv")
    summary = {
        "dataset": config["dataset"],
        "task": config["task"],
        "seed": config["seed"],
        "config_hash": config_hash,
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "validation_metrics": metrics,
        "checkpoint": str(best_path),
    }
    (output_dir / "summary.json").write_text(to_json(summary), encoding="utf-8")
    return summary
