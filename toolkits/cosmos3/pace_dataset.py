# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""LeRobot export and forward-dynamics windows for WoVR PACE."""

import hashlib
import io
import json
from bisect import bisect_right
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGE = "observation.images.image"
ACTION_REPRESENTATION = "libero_normalized_frame_wise_relative_rot6d"


def action_stats_digest(path: str | Path) -> str:
    """Identify the action statistics used to normalize PACE records."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class PaceWindows(Dataset):
    """Read full, episode-local forward-dynamics windows from PACE shards."""

    def __init__(
        self,
        roots: list[Path],
        horizon: int,
        history: int,
        image_size: tuple[int, int],
        fps: int,
        stride: int,
        action_stats_sha256: str,
    ) -> None:
        self.horizon = horizon
        self.history = history
        self.image_size = tuple(image_size)
        self.stride = stride
        self.episodes = []
        self.ends = []
        self._cached_path = None
        self._cached_rows = None
        for root in roots:
            manifest = json.loads((root / "pace.json").read_text())
            info = json.loads((root / "meta/info.json").read_text())
            if (
                manifest.get("action_representation") != ACTION_REPRESENTATION
                or manifest.get("source") != "libero_physics"
                or manifest.get("action_stats_sha256") != action_stats_sha256
                or info.get("fps") != fps
                or tuple(info["features"][IMAGE]["shape"]) != (*image_size, 3)
            ):
                raise ValueError(f"Incompatible PACE observations or actions in {root}")
            for episode in manifest["episodes"]:
                steps = episode["steps"]
                if steps >= horizon:
                    self.episodes.append(
                        (root / episode["parquet"], episode["task"], steps)
                    )
                    count = (steps - horizon) // stride + 1
                    self.ends.append((self.ends[-1] if self.ends else 0) + count)
        if not self.ends:
            raise ValueError(f"Expected a PACE episode with at least {horizon} actions")

    def __len__(self) -> int:
        return self.ends[-1]

    def __getitem__(self, index: int) -> dict:
        import pyarrow.parquet as pq

        if not 0 <= index < len(self):
            raise IndexError(index)
        episode = bisect_right(self.ends, index)
        offset = self.ends[episode - 1] if episode else 0
        start = (index - offset) * self.stride
        path, task, steps = self.episodes[episode]
        if path != self._cached_path:
            rows = pq.read_table(
                path, columns=["frame_index", IMAGE, "action", "action_valid"]
            ).to_pylist()
            if len(rows) != steps + 1 or any(
                row["frame_index"] != i or row["action_valid"] != (i < steps)
                for i, row in enumerate(rows)
            ):
                raise ValueError(f"Invalid PACE frame/action alignment in {path}")
            self._cached_path, self._cached_rows = path, rows
        rows = self._cached_rows
        stop = start + self.horizon
        past = range(start - self.history, start)
        frame_ids = [
            0,
            *(max(0, step + 1) for step in past),
            *range(start + 1, stop + 1),
        ]
        # For a one-frame conditioning window, the current observation is the anchor.
        if not self.history:
            frame_ids[0] = start
        pixels = {}
        for frame in dict.fromkeys(frame_ids):
            encoded = rows[frame][IMAGE]["bytes"]
            with Image.open(io.BytesIO(encoded)) as source:
                pixels[frame] = np.array(source.convert("RGB"))
        frames = np.stack([pixels[frame] for frame in frame_ids])
        if frames.shape[1:] != (*self.image_size, 3):
            raise ValueError(f"Unexpected PACE image shape in {path}: {frames.shape}")
        past_actions = np.asarray(
            [rows[step]["action"] if step >= 0 else [0.0] * 10 for step in past],
            dtype=np.float32,
        ).reshape(self.history, 10)
        actions = np.asarray(
            [row["action"] for row in rows[start:stop]], dtype=np.float32
        )
        return {
            "task": task,
            "context": frames[: self.history + 1],
            "future": frames[self.history + 1 :],
            "history_actions": torch.from_numpy(past_actions),
            "actions": torch.from_numpy(actions),
        }
