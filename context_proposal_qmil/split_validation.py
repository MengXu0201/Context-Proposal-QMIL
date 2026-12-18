"""Partition separation and BUV label / source-group integrity checks.

For BUV, labels and source groups come from a user-provided manifest. Split records
must agree with it, and no video or source group may appear in more than one of the
training, validation, and test partitions. Checkpoints store SHA-256 digests of the
development video IDs (and BUV source groups) so evaluation can reject overlapping
test records without storing the identifiers themselves.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from .utils import file_sha256, read_records, text_sha256


PRIMARY_LABELS = ("benign", "malignant")
MANIFEST_FIELDS = ("final_primary_label", "include_primary", "source_group_id")


def _bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    lowered = str(value).strip().lower()
    if lowered in {"true", "1", "yes"}:
        return True
    if lowered in {"false", "0", "no"}:
        return False
    raise ValueError(f"Invalid BUV manifest Boolean {value!r}")


def record_id(record: Mapping[str, Any]) -> str:
    value = record.get("canonical_video_id", record.get("video_id"))
    if value is None:
        raise ValueError("Record lacks canonical_video_id/video_id")
    return str(value)


def load_buv_manifest(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"BUV manifest not found: {path}")
    records = []
    for raw in read_records(path):
        record = dict(raw)
        missing = [field for field in MANIFEST_FIELDS if field not in record]
        if missing:
            raise ValueError(f"BUV manifest record lacks {missing}")
        record["include_primary"] = _bool(record["include_primary"])
        record["canonical_video_id"] = record_id(record)
        records.append(record)
    if len({row["canonical_video_id"] for row in records}) != len(records):
        raise ValueError("BUV manifest contains duplicate video IDs")
    return records


def validate_records_against_manifest(
    records: Sequence[Mapping[str, Any]], manifest_records: Sequence[Mapping[str, Any]]
) -> None:
    by_id = {record_id(row): row for row in manifest_records}
    seen: set[str] = set()
    for item in records:
        video_id = record_id(item)
        if video_id in seen:
            raise ValueError(f"Duplicate BUV video ID in split: {video_id}")
        seen.add(video_id)
        if video_id not in by_id:
            raise ValueError(f"BUV split requests video absent from manifest: {video_id}")
        source = by_id[video_id]
        if not source["include_primary"]:
            raise ValueError(f"BUV primary analysis requests excluded video: {video_id}")
        if source["final_primary_label"] not in PRIMARY_LABELS:
            raise ValueError(f"BUV unresolved video requested in primary mode: {video_id}")
        expected_label = int(source["final_primary_label"] == "malignant")
        supplied_label = item.get("label")
        if supplied_label is None or int(supplied_label) != expected_label:
            raise ValueError(
                f"BUV split label mismatch for {video_id}: got {supplied_label}; manifest requires {expected_label}. "
                "Folder-derived labels cannot override the corrected manifest."
            )
        supplied_group = item.get("source_group_id")
        if supplied_group not in (None, "") and str(supplied_group) != str(source["source_group_id"]):
            raise ValueError(f"BUV source-group mismatch for {video_id}")


def validate_group_split_assignments(
    splits: Mapping[str, Sequence[Mapping[str, Any]]], manifest_records: Sequence[Mapping[str, Any]]
) -> None:
    by_id = {record_id(row): row for row in manifest_records}
    group_splits: dict[str, set[str]] = defaultdict(set)
    video_splits: dict[str, set[str]] = defaultdict(set)
    for split_name, records in splits.items():
        validate_records_against_manifest(records, manifest_records)
        for item in records:
            video_id = record_id(item)
            video_splits[video_id].add(split_name)
            group_splits[str(by_id[video_id]["source_group_id"])].add(split_name)
    duplicate_videos = {key: value for key, value in video_splits.items() if len(value) > 1}
    if duplicate_videos:
        raise ValueError(f"BUV videos cross split boundaries: {duplicate_videos}")
    crossing_groups = {key: value for key, value in group_splits.items() if len(value) > 1}
    if crossing_groups:
        raise ValueError(f"BUV source groups cross split boundaries: {crossing_groups}")


def check_disjoint_partitions(partitions: Mapping[str, Sequence[Mapping[str, Any]]]) -> None:
    owners: dict[str, set[str]] = defaultdict(set)
    for name, records in partitions.items():
        for item in records:
            owners[record_id(item)].add(name)
    crossing = sorted(video_id for video_id, names in owners.items() if len(names) > 1)
    if crossing:
        raise ValueError(f"{len(crossing)} video ID(s) appear in more than one partition, e.g. {crossing[0]!r}")


def _source_groups(records: Sequence[Mapping[str, Any]], manifest_records: Sequence[Mapping[str, Any]]) -> set[str]:
    by_id = {record_id(row): row for row in manifest_records}
    return {str(by_id[record_id(item)]["source_group_id"]) for item in records}


def development_fingerprint(
    dataset: str,
    train: Sequence[Mapping[str, Any]],
    validation: Sequence[Mapping[str, Any]],
    *,
    manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate the development partitions and return digests to store with the checkpoint."""
    check_disjoint_partitions({"train": train, "validation": validation})
    development = [*train, *validation]
    fingerprint: dict[str, Any] = {
        "development_video_id_sha256": sorted({text_sha256(record_id(item)) for item in development})
    }
    if dataset == "buv":
        manifest = load_buv_manifest(manifest_path)
        validate_group_split_assignments({"train": train, "validation": validation}, manifest)
        fingerprint["development_source_group_sha256"] = sorted(
            {text_sha256(group) for group in _source_groups(development, manifest)}
        )
        fingerprint["buv_manifest_sha256"] = file_sha256(manifest_path)
    return fingerprint


def check_test_records(
    dataset: str,
    test: Sequence[Mapping[str, Any]],
    checkpoint: Mapping[str, Any],
    *,
    manifest_path: str | Path | None = None,
) -> None:
    """Reject test records that overlap the development data recorded in the checkpoint."""
    development_ids = set(checkpoint["development_video_id_sha256"])
    overlapping = [record_id(item) for item in test if text_sha256(record_id(item)) in development_ids]
    if overlapping:
        raise ValueError(f"{len(overlapping)} test video(s) were used for training or validation")
    if dataset == "buv":
        if file_sha256(manifest_path) != checkpoint["buv_manifest_sha256"]:
            raise ValueError("BUV manifest differs from the manifest used for training")
        manifest = load_buv_manifest(manifest_path)
        validate_records_against_manifest(test, manifest)
        development_groups = set(checkpoint["development_source_group_sha256"])
        crossing = [group for group in _source_groups(test, manifest) if text_sha256(group) in development_groups]
        if crossing:
            raise ValueError(f"{len(crossing)} BUV source group(s) appear in both development and test records")
