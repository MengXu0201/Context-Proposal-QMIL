"""Video datasets: temporal segment sampling, frame preprocessing, and training augmentation."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset

from .utils import normalize_ef


MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def sample_segment_indices(
    total_frames: int,
    *,
    segment_count: int = 6,
    frames_per_segment: int = 3,
    deterministic: bool,
) -> list[int]:
    total_needed = segment_count * frames_per_segment
    if total_frames <= 0:
        return [0] * total_needed
    indices: list[int] = []
    for segment in range(segment_count):
        start = int(segment * total_frames / segment_count)
        end = int((segment + 1) * total_frames / segment_count)
        segment_length = max(1, end - start)
        max_anchor = max(0, segment_length - frames_per_segment)
        offset = max_anchor // 2 if deterministic else random.randint(0, max_anchor)
        anchor = start + offset
        indices.extend(
            min(anchor + frame, total_frames - 1) for frame in range(frames_per_segment)
        )
    if len(indices) != total_needed:
        raise AssertionError("Sampler returned an invalid number of indices")
    return indices


class FrameFolderVideoDataset(Dataset):
    """Binary video classification from folders of ordered image frames (BUV, WHBUS).

    Each record needs ``video_id`` (frame folder relative to ``root``) and ``label``
    (0 = benign, 1 = malignant). Training mode samples random within-segment offsets
    and applies a random rotation and vertical flip shared by all frames of a clip.
    """

    def __init__(
        self,
        *,
        records: Sequence[dict],
        root: str | Path,
        training: bool,
        segment_count: int = 6,
        frames_per_segment: int = 3,
        image_size: int = 224,
    ):
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"Frame root not found: {self.root}")
        self.records = list(records)
        self.training = bool(training)
        self.segment_count = int(segment_count)
        self.frames_per_segment = int(frames_per_segment)
        self.image_size = int(image_size)
        self.samples = []
        for record in self.records:
            video_id = str(record["video_id"])
            folder = self.root / video_id
            frames = sorted(
                path for path in folder.iterdir()
                if path.suffix.lower() in IMAGE_SUFFIXES
            )
            if not frames:
                raise FileNotFoundError(f"No image frames found for {folder}")
            self.samples.append((video_id, int(record["label"]), frames))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        video_id, label, paths = self.samples[index]
        indices = sample_segment_indices(
            len(paths),
            segment_count=self.segment_count,
            frames_per_segment=self.frames_per_segment,
            deterministic=not self.training,
        )
        images = [Image.open(paths[position]).convert("RGB") for position in indices]
        rotation = random.choice((-15, -10, -5, 5, 10, 15)) if self.training else 0
        vertical_flip = self.training and random.random() < 0.5
        tensors = []
        for image in images:
            image = TF.resize(image, (self.image_size, self.image_size))
            if rotation:
                image = TF.rotate(
                    image,
                    rotation,
                    interpolation=TF.InterpolationMode.BILINEAR,
                    expand=False,
                    fill=0,
                )
            if vertical_flip:
                image = TF.vflip(image)
            tensors.append(TF.normalize(TF.to_tensor(image), MEAN, STD))
        clip = torch.stack(tensors).reshape(
            self.segment_count, self.frames_per_segment, 3, self.image_size, self.image_size
        )
        return {
            "clip": clip,
            "target": torch.tensor(label, dtype=torch.long),
            "video_id": video_id,
        }


class EchoNetVideoDataset(Dataset):
    """EF regression from AVI videos (EchoNet-Dynamic).

    Each record needs ``video_id`` (``root/<video_id>.avi``), ``ef`` (percent), and
    ``number_of_frames``. Targets are standardized with the training-set EF statistics.
    """

    def __init__(
        self,
        *,
        records: Sequence[dict],
        root: str | Path,
        training: bool,
        ef_mean: float,
        ef_std: float,
        segment_count: int = 6,
        frames_per_segment: int = 3,
        image_size: int = 224,
    ):
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"Video root not found: {self.root}")
        self.records = list(records)
        self.training = bool(training)
        self.ef_mean = float(ef_mean)
        self.ef_std = float(ef_std)
        self.segment_count = int(segment_count)
        self.frames_per_segment = int(frames_per_segment)
        self.image_size = int(image_size)
        self.mean = torch.tensor(MEAN).view(3, 1, 1)
        self.std = torch.tensor(STD).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.records)

    def _read_frames(self, path: Path, indices: Iterable[int]) -> list[torch.Tensor]:
        capture = cv2.VideoCapture(str(path))
        output = []
        for position in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(position))
            ok, frame = capture.read()
            if not ok:
                frame = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
            elif frame.ndim == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
            else:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
            tensor = torch.from_numpy(frame).permute(2, 0, 1).contiguous().float() / 255
            output.append((tensor - self.mean) / self.std)
        capture.release()
        return output

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        video_id = str(record["video_id"])
        ef = float(record["ef"])
        total_frames = int(record["number_of_frames"])
        indices = sample_segment_indices(
            total_frames,
            segment_count=self.segment_count,
            frames_per_segment=self.frames_per_segment,
            deterministic=not self.training,
        )
        frames = self._read_frames(self.root / f"{video_id}.avi", indices)
        clip = torch.stack(frames).reshape(
            self.segment_count, self.frames_per_segment, 3, self.image_size, self.image_size
        )
        target_ef = torch.tensor(ef, dtype=torch.float32)
        return {
            "clip": clip,
            "target": normalize_ef(target_ef, self.ef_mean, self.ef_std),
            "true_ef": target_ef,
            "video_id": video_id,
        }
