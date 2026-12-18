"""Loading of user-provided record files and construction of data loaders."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch.utils.data import DataLoader, Dataset

from .datasets import EchoNetVideoDataset, FrameFolderVideoDataset
from .utils import read_records, seed_worker_factory


DATASETS = ("buv", "whbus", "echonet")
REQUIRED_FIELDS = {
    "buv": ("video_id", "label"),
    "whbus": ("video_id", "label"),
    "echonet": ("video_id", "ef", "number_of_frames"),
}


def task_for(dataset: str) -> str:
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset!r}")
    return "regression" if dataset == "echonet" else "classification"


def load_records(path: str | Path, dataset: str) -> list[dict[str, Any]]:
    records = read_records(path)
    if not records:
        raise ValueError(f"No records found in {path}")
    for index, record in enumerate(records):
        missing = [field for field in REQUIRED_FIELDS[dataset] if record.get(field) in (None, "")]
        if missing:
            raise ValueError(f"{path}: record {index} lacks required field(s) {missing}")
    return records


def build_dataset(
    dataset: str,
    records: Sequence[dict],
    *,
    data_root: str | Path,
    training: bool,
    sampling: Mapping[str, Any],
    ef_mean: float | None = None,
    ef_std: float | None = None,
) -> Dataset:
    common = {
        "segment_count": int(sampling["segment_count"]),
        "frames_per_segment": int(sampling["frames_per_segment"]),
        "image_size": int(sampling["image_size"]),
    }
    if task_for(dataset) == "regression":
        return EchoNetVideoDataset(
            records=records, root=data_root, training=training, ef_mean=ef_mean, ef_std=ef_std, **common
        )
    return FrameFolderVideoDataset(records=records, root=data_root, training=training, **common)


def make_train_loaders(
    dataset: str,
    train_records: Sequence[dict],
    validation_records: Sequence[dict],
    *,
    data_root: str | Path,
    sampling: Mapping[str, Any],
    batch_size: int,
    workers: int,
    seed: int,
    ef_mean: float | None = None,
    ef_std: float | None = None,
) -> tuple[DataLoader, DataLoader]:
    common = {"data_root": data_root, "sampling": sampling, "ef_mean": ef_mean, "ef_std": ef_std}
    train_set = build_dataset(dataset, train_records, training=True, **common)
    validation_set = build_dataset(dataset, validation_records, training=False, **common)
    generator = torch.Generator().manual_seed(seed)
    loader_common = {
        "num_workers": workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": workers > 0,
        "worker_init_fn": seed_worker_factory(seed),
    }
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, generator=generator, **loader_common)
    validation_loader = DataLoader(validation_set, batch_size=1, shuffle=False, **loader_common)
    return train_loader, validation_loader


def make_test_loader(
    dataset: str,
    records: Sequence[dict],
    *,
    data_root: str | Path,
    sampling: Mapping[str, Any],
    workers: int,
    ef_mean: float | None = None,
    ef_std: float | None = None,
) -> DataLoader:
    test_set = build_dataset(
        dataset, records, data_root=data_root, training=False, sampling=sampling, ef_mean=ef_mean, ef_std=ef_std
    )
    return DataLoader(
        test_set,
        batch_size=1,
        shuffle=False,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
    )
