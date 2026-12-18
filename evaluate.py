#!/usr/bin/env python3
"""Evaluate a locally trained Context Proposal-QMIL checkpoint on user-provided test records."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from context_proposal_qmil.data import DATASETS, load_records, make_test_loader
from context_proposal_qmil.model import build_model
from context_proposal_qmil.split_validation import check_test_records
from context_proposal_qmil.training import load_checkpoint, predict
from context_proposal_qmil.utils import set_reproducibility, to_json, write_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--checkpoint", required=True, type=Path, help="best.pth written by train.py")
    parser.add_argument("--data-root", required=True, type=Path, help="frame-folder root (BUV, WHBUS) or AVI folder (EchoNet)")
    parser.add_argument("--test-records", required=True, type=Path, help="test records (.csv or .json)")
    parser.add_argument("--manifest", type=Path, help="BUV only: the manifest used for training")
    parser.add_argument("--output-dir", required=True, type=Path, help="new directory for predictions and metrics")
    parser.add_argument("--num-workers", type=int, default=6)
    args = parser.parse_args()
    if (args.manifest is not None) != (args.dataset == "buv"):
        parser.error("--manifest is required for BUV and is not used for other datasets")
    return args


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {args.output_dir}")
    checkpoint = load_checkpoint(args.checkpoint)
    config = checkpoint["config"]
    if config["dataset"] != args.dataset:
        raise ValueError(f"Checkpoint was trained on {config['dataset']!r}, not {args.dataset!r}")
    records = load_records(args.test_records, args.dataset)
    check_test_records(args.dataset, records, checkpoint, manifest_path=args.manifest)

    set_reproducibility(int(config["seed"]))
    model = build_model(config, pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    loader = make_test_loader(
        args.dataset,
        records,
        data_root=args.data_root,
        sampling=config,
        workers=args.num_workers,
        ef_mean=config.get("ef_mean"),
        ef_std=config.get("ef_std"),
    )
    metrics, rows = predict(model, loader, device=device, config=config)
    args.output_dir.mkdir(parents=True)
    write_csv(rows, args.output_dir / "test_predictions.csv")
    (args.output_dir / "test_metrics.json").write_text(to_json(metrics), encoding="utf-8")
    print(to_json(metrics), end="")


if __name__ == "__main__":
    main()
