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

"""Episode-wise Cosmos3 LeRobot v3 storage with policy and controller actions."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

IMAGE = "observation.images.image"
WRIST = "observation.images.wrist_image"
SIGNED_GRIPPER = "gripper_open_signed"
DATA_PATH = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
VIDEO_PATH = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"


def action_stats_file(path: str | Path | None) -> Path:
    """Resolve the fixed LIBERO frame-wise rot6d statistics."""
    if path:
        return Path(path).expanduser()
    from cosmos_framework.data.generator import action

    return (
        Path(action.__file__).parent
        / "normalizer_stats/libero_native_frame_wise_relative_rot6d.json"
    )


def load_quantiles(path: str | Path | None) -> dict[str, torch.Tensor]:
    """Load raw rotation quantiles in Cosmos action channel order."""
    stats = json.loads(action_stats_file(path).read_text())["global_raw"]
    return {
        key: torch.tensor(stats[key], dtype=torch.float32) for key in ("q01", "q99")
    }


def has_signed_gripper(info: dict) -> bool:
    """Return whether the 7D action declares the Cosmos signed-open channel."""
    names = info["features"]["action"].get("names")
    return bool(names and names[-1] == SIGNED_GRIPPER)


def normalize_libero_actions(
    actions: np.ndarray,
    quantiles: dict[str, torch.Tensor],
    *,
    signed_gripper: bool = True,
) -> torch.Tensor:
    """Encode [translation, axis-angle, open gripper] using Cosmos quantile_rot."""
    from cosmos_framework.data.generator.action.action_normalization import (
        normalize_action,
    )
    from cosmos_framework.data.generator.action.utils.pose_utils import convert_rotation

    raw = torch.as_tensor(actions, dtype=torch.float32)
    matrix = convert_rotation(
        raw[:, 3:6], input_format="axisangle", output_format="matrix"
    )
    rotation = convert_rotation(matrix, input_format="matrix", output_format="rot6d")
    motion = normalize_action(
        torch.cat((raw[:, :3], rotation), dim=1),
        "quantile",
        {key: values[:9] for key, values in quantiles.items()},
    )
    gripper = raw[:, 6:7]
    if not signed_gripper:
        gripper = normalize_action(
            gripper, "quantile", {key: values[9:] for key, values in quantiles.items()}
        )
    return torch.cat((motion, gripper), dim=1)


def _write_video(path: Path, frames: np.ndarray, fps: int) -> None:
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.height, stream.width = frames.shape[1:3]
        stream.pix_fmt = "yuv444p"
        stream.options = {"preset": "veryfast", "crf": "15"}
        stream.codec_context.thread_count = 2
        stream.codec_context.gop_size = fps
        for i, rgb in enumerate(frames):
            frame = av.VideoFrame.from_ndarray(
                np.ascontiguousarray(rgb), format="rgb24"
            )
            frame.pts = i
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


class Cosmos3LeRobotV3Writer:
    """Write one parquet and one MP4 per camera per episode to a new root.

    Each action commands the transition from its row's image to the next image.
    Supply one more image than actions to record a terminal observation.
    Its row receives a padding action and action_valid=False.
    Call finish after the last episode to publish the dataset metadata.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        action_stats_path: str | Path | None = None,
        fps: int = 20,
        chunks_size: int = 1000,
    ) -> None:
        if fps <= 0 or chunks_size <= 0:
            raise ValueError("fps and chunks_size must be positive")
        self.root = Path(root)
        self.quantiles = load_quantiles(action_stats_path)
        self.root.mkdir(parents=True, exist_ok=False)
        self.fps = fps
        self.chunks_size = chunks_size
        self.tasks: dict[str, int] = {}
        self.episodes: list[dict] = []
        self.total_frames = 0
        self.features: dict = {}
        self.finished = False

    def add_episode(
        self,
        task: str,
        actions: np.ndarray,
        images: np.ndarray,
        *,
        cosmos_actions: np.ndarray | None = None,
        wrist_images: np.ndarray | None = None,
        extra_columns: Mapping[str, np.ndarray] | None = None,
    ) -> Path:
        """Append upright RGB frames and transition actions and return the parquet path."""
        if self.finished:
            raise RuntimeError("Cannot append to a finished dataset")
        actions = np.asarray(actions, dtype=np.float32)
        n = len(images)
        num_actions = len(actions)
        if (
            not task.strip()
            or not n
            or actions.ndim != 2
            or actions.shape[1] != 7
            or num_actions not in (n - 1, n)
            or not np.isfinite(actions).all()
        ):
            raise ValueError(
                f"Expected a task and {n - 1} or {n} finite 7D actions for {n} images, got {task!r}, {actions.shape}"
            )
        if np.any((actions[:, -1] < -1) | (actions[:, -1] > 1)):
            raise ValueError("Expected signed gripper in [-1,1] (+1 open, -1 closed)")
        if cosmos_actions is not None:
            cosmos_actions = np.asarray(cosmos_actions, dtype=np.float32)
            if (
                cosmos_actions.shape != (num_actions, 10)
                or not np.isfinite(cosmos_actions).all()
            ):
                raise ValueError(
                    f"Expected {(num_actions, 10)} finite 10D cosmos_actions, got {cosmos_actions.shape}"
                )
        extras = dict(extra_columns or {})
        if num_actions == n - 1:
            actions = np.pad(actions, ((0, 1), (0, 0)))
            if cosmos_actions is None:
                # Preserve the normalized terminal padding used by the expert converter.
                actions[-1, -1] = -1
            if cosmos_actions is not None:
                cosmos_actions = np.pad(cosmos_actions, ((0, 1), (0, 0)))
            valid = np.asarray(extras.setdefault("action_valid", np.arange(n) < n - 1))
            if valid.shape != (n,) or valid[-1]:
                raise ValueError(
                    "Expected action_valid=False for the terminal observation"
                )
        if cosmos_actions is None:
            cosmos_actions = normalize_libero_actions(actions, self.quantiles).numpy()
        ep = len(self.episodes)
        chunk, file = divmod(ep, self.chunks_size)
        location = {"chunk_index": chunk, "file_index": file}
        frames = np.arange(n, dtype=np.int64)
        task_index = self.tasks.get(task, len(self.tasks))
        columns = {
            "frame_index": frames,
            "index": frames + self.total_frames,
            "episode_index": np.full(n, ep, dtype=np.int64),
            "task_index": np.full(n, task_index, dtype=np.int64),
            "timestamp": frames / self.fps,
            "action": actions,
            "cosmos_action": cosmos_actions,
        }
        cameras = {IMAGE: images}
        if wrist_images is not None:
            cameras[WRIST] = wrist_images
        for name, values in extras.items():
            values = np.asarray(values)
            if (
                name in columns
                or name in (IMAGE, WRIST)
                or values.shape != (n,)
                or values.dtype.kind not in "biuf"
            ):
                raise ValueError(
                    f"Expected a distinct numeric or bool frame column, got {name!r} {values.shape}"
                )
            if name == "action_valid" and values.dtype != bool:
                raise ValueError("Expected boolean action_valid")
            columns[name] = values
        table = pa.table(
            {
                name: pa.FixedSizeListArray.from_arrays(values.ravel(), values.shape[1])
                if values.ndim == 2
                else values
                for name, values in columns.items()
            }
        )
        features = {
            name: {
                "dtype": str(values.dtype),
                "shape": list(values.shape[1:]) or [1],
                "names": None,
            }
            for name, values in columns.items()
        }
        features["action"]["names"] = [
            "dx",
            "dy",
            "dz",
            "rx",
            "ry",
            "rz",
            SIGNED_GRIPPER,
        ]
        episode = {
            "episode_index": ep,
            "length": n,
            "tasks": [task],
            "dataset_from_index": self.total_frames,
            "dataset_to_index": self.total_frames + n,
            "data/chunk_index": chunk,
            "data/file_index": file,
            "meta/episodes/chunk_index": chunk,
            "meta/episodes/file_index": 0,
        }
        for key, rgb in cameras.items():
            if (
                rgb.ndim != 4
                or rgb.shape[0] != n
                or rgb.shape[-1] != 3
                or rgb.dtype != np.uint8
            ):
                raise ValueError(
                    f"Expected {key} uint8 [{n},height,width,3], got {rgb.shape} {rgb.dtype}"
                )
            features[key] = {
                "dtype": "video",
                "shape": list(rgb.shape[1:]),
                "names": ["height", "width", "channels"],
                "info": {
                    "video.fps": self.fps,
                    "video.codec": "h264",
                    "video.pix_fmt": "yuv444p",
                    "video.height": rgb.shape[1],
                    "video.width": rgb.shape[2],
                    "video.channels": 3,
                    "video.is_depth_map": False,
                    "has_audio": False,
                },
            }
            episode.update(
                {
                    f"videos/{key}/{k}": v
                    for k, v in {
                        **location,
                        "from_timestamp": 0.0,
                        "to_timestamp": n / self.fps,
                    }.items()
                }
            )
        if self.features and self.features != features:
            raise ValueError("Expected the same feature schema for every episode")
        for key, rgb in cameras.items():
            _write_video(
                self.root / VIDEO_PATH.format(video_key=key, **location), rgb, self.fps
            )
        path = self.root / DATA_PATH.format(**location)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path)
        self.features = features
        self.tasks[task] = task_index
        self.episodes.append(episode)
        self.total_frames += n
        return path

    def finish(self) -> None:
        """Publish v3 episode ranges, task indices and the dataset manifest."""
        import pandas as pd

        if not self.episodes:
            raise ValueError("Expected at least one episode")
        meta = self.root / "meta"
        for start in range(0, len(self.episodes), self.chunks_size):
            path = (
                meta
                / f"episodes/chunk-{start // self.chunks_size:03d}/file-000.parquet"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(
                pa.Table.from_pylist(self.episodes[start : start + self.chunks_size]),
                path,
            )
        pd.DataFrame(
            {"task_index": list(self.tasks.values())}, index=list(self.tasks)
        ).to_parquet(meta / "tasks.parquet")
        info = {
            "codebase_version": "v3.0",
            "robot_type": "libero_panda",
            "fps": self.fps,
            "chunks_size": self.chunks_size,
            "total_episodes": len(self.episodes),
            "total_frames": self.total_frames,
            "total_tasks": len(self.tasks),
            "data_files_size_in_mb": 100,
            "video_files_size_in_mb": 200,
            "total_chunks": self.episodes[-1]["data/chunk_index"] + 1,
            "splits": {"train": f"0:{len(self.episodes)}"},
            "data_path": DATA_PATH,
            "video_path": VIDEO_PATH,
            "features": self.features,
        }
        (meta / "info.json").write_text(json.dumps(info, indent=2) + "\n")
        self.finished = True
