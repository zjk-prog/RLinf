# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Episode-local Cosmos3 WAM and forward-dynamics windows from LeRobot v3."""

from __future__ import annotations

import json
import random
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from rlinf.data.datasets.cosmos3.lerobot_v3_writer import (
    IMAGE,
    WRIST,
    has_signed_gripper,
    load_quantiles,
    normalize_libero_actions,
)


@dataclass
class _Episode:
    task: str
    fps: int
    cameras: list[tuple[Path, float]]
    timestamps: np.ndarray
    actions: torch.Tensor
    valid: np.ndarray

    def decode_views(self, frame_ids: np.ndarray) -> list[torch.Tensor]:
        from lerobot.datasets.video_utils import decode_video_frames

        return [
            decode_video_frames(
                path, (self.timestamps[frame_ids] + offset).tolist(), tolerance_s=1e-4
            )
            for path, offset in self.cameras
        ]


class LeRobotV3Episodes:
    """Locate episode-local frames and outgoing actions in shared v3 files."""

    def __init__(
        self,
        root: Path,
        camera_keys: list[str],
        *,
        prefer_cosmos_action: bool = True,
        action_stats_path: str | Path | None = None,
        fps: int | None = None,
    ) -> None:
        self.root = root
        self.camera_keys = camera_keys
        self.prefer_cosmos_action = prefer_cosmos_action
        self.action_stats_path = action_stats_path
        self.quantiles = None
        self.cached_path = None
        self.info = json.loads((root / "meta/info.json").read_text())
        if self.info["codebase_version"] != "v3.0" or (
            fps is not None and self.info["fps"] != fps
        ):
            raise ValueError(
                f"Expected LeRobot v3.0 at {fps or 'native'} fps, got {root}: "
                f"{self.info['codebase_version']}, {self.info['fps']} fps"
            )
        episode_columns = [
            "episode_index",
            "tasks",
            "data/chunk_index",
            "data/file_index",
            "dataset_from_index",
            "length",
        ]
        episode_columns.extend(
            f"videos/{key}/{field}"
            for key in camera_keys
            for field in ("chunk_index", "file_index", "from_timestamp")
        )
        self.records = {}
        for path in sorted((root / "meta/episodes").glob("chunk-*/file-*.parquet")):
            for row in pq.read_table(path, columns=episode_columns).to_pylist():
                index = row["episode_index"]
                if index in self.records:
                    raise ValueError(f"Duplicate episode {index} in {root}")
                self.records[index] = row

    def read(self, episode_index: int) -> _Episode:
        """Read one episode, keeping at most one shared frame parquet in memory."""
        if episode_index not in self.records:
            raise ValueError(f"Unknown episode {episode_index} in {self.root}")
        row = self.records[episode_index]
        path = self.root / self.info["data_path"].format(
            chunk_index=row["data/chunk_index"], file_index=row["data/file_index"]
        )
        if path != self.cached_path:
            parquet = pq.ParquetFile(path)
            names = parquet.schema_arrow.names
            column = (
                "cosmos_action"
                if self.prefer_cosmos_action and "cosmos_action" in names
                else "action"
            )
            self.table = parquet.read(
                columns=["index", "timestamp", column]
                + (["action_valid"] if "action_valid" in names else [])
            )
            self.cached_path = path
        table = self.table
        first = table["index"][0].as_py()
        offset = row["dataset_from_index"] - first
        n = row["length"]
        if offset < 0 or offset + n > len(table):
            raise ValueError(
                f"Invalid frame range for episode {episode_index} in {path}"
            )
        rows = table.slice(offset, n)
        if not np.array_equal(
            rows["index"].to_numpy(), row["dataset_from_index"] + np.arange(n)
        ):
            raise ValueError(
                f"Invalid frame range for episode {episode_index} in {path}"
            )
        direct = "cosmos_action" in rows.column_names
        column = "cosmos_action" if direct else "action"
        raw = np.asarray(rows[column].to_pylist(), dtype=np.float32)
        if raw.shape != (n, 10 if direct else 7):
            raise ValueError(f"Unexpected {column} shape in {path}: {raw.shape}")
        if direct:
            actions = torch.from_numpy(raw)
        else:
            if self.quantiles is None:
                self.quantiles = load_quantiles(self.action_stats_path)
            actions = normalize_libero_actions(
                raw, self.quantiles, signed_gripper=has_signed_gripper(self.info)
            )
        cameras = []
        for key in self.camera_keys:
            prefix = f"videos/{key}/"
            video = self.info["video_path"].format(
                video_key=key,
                chunk_index=row[prefix + "chunk_index"],
                file_index=row[prefix + "file_index"],
            )
            cameras.append((self.root / video, row[prefix + "from_timestamp"]))
        valid = (
            rows["action_valid"].to_numpy().astype(bool)
            if "action_valid" in rows.column_names
            else np.ones(n, dtype=bool)
        )
        return _Episode(
            row["tasks"][0],
            self.info["fps"],
            cameras,
            rows["timestamp"].to_numpy(),
            actions,
            valid,
        )


def _successful_episode_indices(root: Path, recorded: set[int]) -> set[int] | None:
    """Return successful episode indices from ``pace.json``, or None for expert datasets."""
    manifest = root / "pace.json"
    if not manifest.is_file():
        return None
    payload = json.loads(manifest.read_text())
    episodes = payload.get("episodes")
    if not isinstance(episodes, list):
        raise ValueError(f"Expected an 'episodes' list in {manifest}")
    labels: dict[int, bool] = {}
    for entry in episodes:
        if (
            not isinstance(entry, dict)
            or "episode_index" not in entry
            or type(entry.get("success")) is not bool
        ):
            raise ValueError(
                f"Expected episode_index and boolean success in {manifest}, got {entry!r}"
            )
        labels[int(entry["episode_index"])] = entry["success"]
    missing = sorted(recorded - set(labels))
    if missing:
        raise ValueError(
            f"Missing success labels in {manifest} for episodes {missing[:5]}"
        )
    return {index for index, ok in labels.items() if ok}


class Cosmos3LeRobotV3Dataset(Dataset):
    """Read aligned action and video windows, splitting by whole episode across roots.

    An integer image_size resizes each view to a square, as in the Cosmos
    reference reader. A (height, width) pair specifies the final canvas.
    concat_view places the wrist camera to the right of the third-person view.
    """

    def __init__(
        self,
        roots: str | Path | Sequence[str | Path],
        *,
        mode: str,
        horizon: int,
        history: int = 0,
        stride: int = 1,
        image_size: int | tuple[int, int] = 256,
        camera_mode: str = "image",
        fps: int | None = None,
        split: str = "full",
        val_ratio: float = 0.0,
        seed: int = 0,
        prefer_cosmos_action: bool = True,
        action_stats_path: str | Path | None = None,
        success_only: bool = False,
    ) -> None:
        if mode not in ("wam", "forward_dynamics") or camera_mode not in (
            "image",
            "wrist_image",
            "concat_view",
        ):
            raise ValueError(
                f"Unsupported Cosmos mode or camera: {mode}, {camera_mode}"
            )
        if horizon < 1 or stride < 1 or history < 0:
            raise ValueError(
                "Expected positive horizon and stride and nonnegative history"
            )
        if split not in ("train", "val", "full") or not 0 <= val_ratio < 1:
            raise ValueError(
                f"Expected train/val/full and val_ratio in [0,1), got {split}, {val_ratio}"
            )
        self.mode = mode
        self.horizon = horizon
        self.history = history if mode == "forward_dynamics" else 0
        view_size = (
            (image_size, image_size)
            if isinstance(image_size, int)
            else tuple(image_size)
        )
        if len(view_size) != 2 or min(view_size) <= 0:
            raise ValueError(
                f"Expected positive image height and width, got {view_size}"
            )
        if camera_mode == "concat_view" and not isinstance(image_size, int):
            height, width = view_size
            if width % 2:
                raise ValueError(
                    f"Expected even canvas width for concat_view, got {width}"
                )
            view_size = (height, width // 2)
        self.view_size = view_size
        self.viewpoint = {
            "image": "third_person_view",
            "wrist_image": "wrist_view",
            "concat_view": "concat_view",
        }[camera_mode]
        camera_keys = {
            "image": [IMAGE],
            "wrist_image": [WRIST],
            "concat_view": [IMAGE, WRIST],
        }[camera_mode]
        roots = [roots] if isinstance(roots, (str, Path)) else roots
        roots = [Path(root).expanduser().resolve() for root in roots]
        if not roots or len(set(roots)) != len(roots):
            raise ValueError("Expected distinct LeRobot dataset roots")
        records = []
        for root in roots:
            source = LeRobotV3Episodes(
                root,
                camera_keys,
                prefer_cosmos_action=prefer_cosmos_action,
                action_stats_path=action_stats_path,
                fps=fps,
            )
            allowed = (
                _successful_episode_indices(root, set(source.records))
                if success_only
                else None
            )
            records.extend(
                (source, index)
                for index in source.records
                if allowed is None or index in allowed
            )
        n_val = (
            min(len(records) - 1, max(1, round(len(records) * val_ratio)))
            if val_ratio and records
            else 0
        )
        validation = (
            set(random.Random(seed).sample(range(len(records)), n_val))
            if split != "full"
            else set()
        )
        self.episodes: list[tuple[_Episode, np.ndarray]] = []
        self.ends: list[int] = []
        for i, (source, index) in enumerate(records):
            if split != "full" and ((i in validation) != (split == "val")):
                continue
            episode = source.read(index)
            starts = np.arange(
                0, len(episode.actions) - horizon, stride, dtype=np.int64
            )
            invalid = np.r_[0, np.cumsum(~episode.valid)]
            starts = starts[
                invalid[starts + horizon]
                == invalid[np.maximum(0, starts - self.history)]
            ]
            if len(starts):
                self.episodes.append((episode, starts))
                self.ends.append((self.ends[-1] if self.ends else 0) + len(starts))

    def __len__(self) -> int:
        return self.ends[-1] if self.ends else 0

    def __getitem__(self, index: int) -> dict:
        if not 0 <= index < len(self):
            raise IndexError(index)
        ep = bisect_right(self.ends, index)
        episode, starts = self.episodes[ep]
        start = starts[index - (self.ends[ep - 1] if ep else 0)]
        stop = start + self.horizon
        past = max(0, start - self.history)
        context = (
            [0, *np.maximum(0, np.arange(start - self.history + 1, start + 1))]
            if self.history
            else [start]
        )
        frame_ids, order = np.unique(
            [*context, *range(start + 1, stop + 1)], return_inverse=True
        )
        views = []
        for frames in episode.decode_views(frame_ids):
            if frames.shape[-2:] != self.view_size:
                frames = F.interpolate(
                    frames, self.view_size, mode="bilinear", align_corners=False
                )
            views.append(frames.mul(255).clamp_(0, 255).to(torch.uint8))
        frames = torch.cat(views, dim=-1)[order]
        actions = episode.actions[start:stop]
        if self.mode == "wam":
            return {
                "mode": "wam",
                "video": frames.permute(1, 0, 2, 3),
                "action": actions,
                "ai_caption": episode.task,
                "conditioning_fps": torch.tensor(episode.fps),
                "viewpoint": self.viewpoint,
            }
        video = frames.permute(0, 2, 3, 1).numpy()
        history_actions = F.pad(
            episode.actions[past:start], (0, 0, self.history - (start - past), 0)
        )
        return {
            "task": episode.task,
            "context": video[: len(context)],
            "future": video[len(context) :],
            "history_actions": history_actions,
            "actions": actions,
        }
