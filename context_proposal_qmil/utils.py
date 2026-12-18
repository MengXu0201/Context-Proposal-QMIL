"""Reproducibility, file I/O, hashing, and EF-normalization helpers."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import torch
import yaml


def set_reproducibility(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker_factory(seed: int):
    """Seed Python, NumPy, and torch in each data-loader worker."""
    def seed_worker(worker_id: int) -> None:
        worker_seed = int(seed) + int(worker_id)
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)
    return seed_worker


def read_yaml(path: str | Path) -> dict[str, Any]:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Configuration is not a mapping: {path}")
    return value


def read_records(path: str | Path) -> list[dict[str, Any]]:
    """Read records from a CSV file with a header row or a JSON list of objects."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list) or not all(isinstance(row, dict) for row in payload):
            raise ValueError(f"JSON record file must contain a list of objects: {path}")
        return [dict(row) for row in payload]
    raise ValueError(f"Record files must be .csv or .json: {path}")


def json_safe(value: Any) -> Any:
    """Replace undefined (NaN or infinite) floats with None so they serialize as JSON null."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def to_json(value: Any) -> str:
    return json.dumps(json_safe(value), indent=2, sort_keys=True, allow_nan=False) + "\n"


def write_csv(rows: Iterable[Mapping[str, Any]], path: str | Path) -> None:
    rows = list(rows)
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def text_sha256(value: str) -> str:
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


def canonical_hash(payload: dict[str, Any]) -> str:
    value = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def compute_ef_normalization(ef_values: Iterable[Any]) -> tuple[float, float]:
    """Mean and population standard deviation (ddof=0) of the training EF values."""
    values = np.asarray([float(value) for value in ef_values], dtype=np.float64)
    if values.size == 0:
        raise ValueError("EF normalization requires at least one training record")
    return float(values.mean()), float(values.std(ddof=0))


def normalize_ef(ef: torch.Tensor, mean: float, std: float) -> torch.Tensor:
    if std <= 0:
        raise ValueError("EF standard deviation must be positive")
    return (ef - float(mean)) / float(std)


def denormalize_ef(normalized: torch.Tensor, mean: float, std: float) -> torch.Tensor:
    if std <= 0:
        raise ValueError("EF standard deviation must be positive")
    return normalized * float(std) + float(mean)
