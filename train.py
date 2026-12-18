#!/usr/bin/env python3
"""Train Context Proposal-QMIL on user-provided training and validation records."""

from __future__ import annotations

import argparse
from pathlib import Path

from context_proposal_qmil.data import DATASETS, load_records, make_train_loaders, task_for
from context_proposal_qmil.model import build_model
from context_proposal_qmil.split_validation import development_fingerprint
from context_proposal_qmil.training import train_model
from context_proposal_qmil.utils import compute_ef_normalization, read_yaml, set_reproducibility, to_json


ROOT = Path(__file__).resolve().parent
INT_KEYS = ("max_context_length", "context_topk")
FLOAT_KEYS = (
    "temperature",
    "encoder_lr",
    "new_module_lr",
    "weight_decay",
    "score_dropout",
    "video_dropout",
    "lambda_branch",
    "lambda_gate",
    "lambda_risk",
    "utility_temperature",
    "risk_margin",
    "lambda_overlap",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--config", required=True, type=Path, help="dataset configuration, e.g. configs/buv.yaml")
    parser.add_argument("--base-config", type=Path, default=ROOT / "configs" / "base.yaml")
    parser.add_argument("--data-root", required=True, type=Path, help="frame-folder root (BUV, WHBUS) or AVI folder (EchoNet)")
    parser.add_argument("--train-records", required=True, type=Path, help="training records (.csv or .json)")
    parser.add_argument("--val-records", required=True, type=Path, help="validation records (.csv or .json)")
    parser.add_argument("--manifest", type=Path, help="BUV only: per-video labels, inclusion flags, and source groups")
    parser.add_argument("--seed", type=int, help="random seed (default: first canonical seed in the base configuration)")
    parser.add_argument("--output-dir", required=True, type=Path, help="new directory for the checkpoint and logs")
    parser.add_argument("--num-workers", type=int, help="data-loader workers (default: base configuration)")
    args = parser.parse_args()
    if (args.manifest is not None) != (args.dataset == "buv"):
        parser.error("--manifest is required for BUV and is not used for other datasets")
    return args


def main() -> None:
    args = parse_args()
    base = read_yaml(args.base_config)
    model_config = read_yaml(args.config)
    if model_config.get("dataset") != args.dataset:
        raise ValueError(f"{args.config} is not a configuration for dataset {args.dataset!r}")
    missing = sorted({"encoder", *INT_KEYS, *FLOAT_KEYS} - model_config.keys())
    if missing:
        raise ValueError(f"{args.config} lacks required fields: {missing}")
    if args.output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {args.output_dir}")

    train_records = load_records(args.train_records, args.dataset)
    validation_records = load_records(args.val_records, args.dataset)
    fingerprint = development_fingerprint(
        args.dataset, train_records, validation_records, manifest_path=args.manifest
    )

    sampling = base["sampling"]
    training = base["training"]
    seed = int(args.seed if args.seed is not None else training["canonical_seeds"][0])
    workers = int(args.num_workers if args.num_workers is not None else training["num_workers"])
    config = {
        "dataset": args.dataset,
        "task": task_for(args.dataset),
        "seed": seed,
        "encoder": model_config["encoder"],
        **{key: int(model_config[key]) for key in INT_KEYS},
        **{key: float(model_config[key]) for key in FLOAT_KEYS},
        "lambda_frame": float(training["lambda_frame"]),
        "max_epochs": int(training["max_epochs"][args.dataset]),
        "patience": int(training["patience"][args.dataset]),
        "batch_size": int(training["batch_size"]),
        "eta_min": float(training["eta_min"]),
        "max_grad_norm": float(training["max_grad_norm"]),
        "segment_count": int(sampling["segment_count"]),
        "frames_per_segment": int(sampling["frames_per_segment"]),
        "image_size": int(sampling["image_size"]),
    }
    if config["task"] == "regression":
        # EF is standardized with statistics of the user's training partition only.
        config["ef_mean"], config["ef_std"] = compute_ef_normalization(row["ef"] for row in train_records)

    set_reproducibility(seed)
    train_loader, validation_loader = make_train_loaders(
        args.dataset,
        train_records,
        validation_records,
        data_root=args.data_root,
        sampling=config,
        batch_size=config["batch_size"],
        workers=workers,
        seed=seed,
        ef_mean=config.get("ef_mean"),
        ef_std=config.get("ef_std"),
    )
    model = build_model(config, pretrained=True)
    args.output_dir.mkdir(parents=True)
    summary = train_model(
        model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        output_dir=args.output_dir,
        config=config,
        checkpoint_metadata=fingerprint,
    )
    print(to_json(summary), end="")


if __name__ == "__main__":
    main()
