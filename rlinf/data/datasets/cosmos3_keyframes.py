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

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from rlinf.models.embodiment.cosmos3.closed_loop_io import (
    load_lerobot_observation,
    prepare_canvas,
)


class Cosmos3KeyframeDataset(Dataset):
    """Expose curated LeRobot observations as WorldModelEnv reset samples."""

    def __init__(
        self,
        cfg,
        image_size,
        *,
        enable_kir=True,
        condition_frame_length=1,
        camera_mode="concat_view",
        action_stats_path=None,
    ):
        self.root = Path(cfg.root)
        self.height, self.width = image_size
        if camera_mode not in ("image", "concat_view"):
            raise ValueError(f"Unknown Cosmos3 camera_mode {camera_mode!r}")
        self.include_wrist = camera_mode == "concat_view"
        collection = (self.root / "collection.json").is_file()
        sources = {}
        rows = cfg.get("keyframes")
        if not rows and cfg.get("manifest"):
            rows = json.loads((self.root / cfg.manifest).read_text())["keyframes"]
        self.keyframes = []
        for row in rows or []:
            episode, frame, history = (
                row["episode_index"],
                row["frame_index"],
                row.get("history_length", 0),
            )
            if any(type(i) is not int or i < 0 for i in (episode, frame, history)):
                raise ValueError(
                    "Expected nonnegative episode, frame and history indices"
                )
            if history and not enable_kir:
                continue
            shard = row.get("shard")
            if collection:
                if (
                    not isinstance(shard, str)
                    or not shard.startswith("shard-")
                    or Path(shard).name != shard
                ):
                    raise ValueError(
                        "A PACE collection keyframe requires a shard directory name"
                    )
            elif shard is not None:
                raise ValueError("A shard name requires a PACE collection root")
            if shard not in sources:
                root = self.root / shard if collection else self.root
                sources[shard] = self._open_source(root, collection, action_stats_path)
            source = sources[shard]
            if history:
                if history != condition_frame_length - 1 or (
                    source is None and frame < history
                ):
                    raise ValueError(
                        "KIR history must match the world model condition window"
                    )
            self.keyframes.append((source, episode, frame, history))
        if not self.keyframes:
            raise ValueError("No Cosmos3 keyframes are configured")
        self.reset_weights = None
        fraction = cfg.get("kir_sampling_fraction")
        if fraction is not None:
            if not 0 <= fraction <= 1:
                raise ValueError("kir_sampling_fraction must be between zero and one")
            kir = torch.tensor([history > 0 for _, _, _, history in self.keyframes])
            kir_count = int(kir.sum())
            initial_count = len(kir) - kir_count
            if initial_count and kir_count:
                self.reset_weights = torch.where(
                    kir, fraction / kir_count, (1 - fraction) / initial_count
                )

    def _open_source(self, root, collection, action_stats_path):
        version = json.loads((root / "meta/info.json").read_text())["codebase_version"]
        if version.startswith("v2.") and not collection:
            return None
        if version != "v3.0":
            raise ValueError(
                f"Expected curated LeRobot v2 resets or v3.0 trajectories at {root}, got {version!r}"
            )
        from rlinf.data.datasets.cosmos3.lerobot_v3_dataset import LeRobotV3Episodes
        from rlinf.data.datasets.cosmos3.lerobot_v3_writer import IMAGE, WRIST

        return LeRobotV3Episodes(
            root,
            [IMAGE, WRIST] if self.include_wrist else [IMAGE],
            action_stats_path=action_stats_path,
        )

    def __len__(self):
        return len(self.keyframes)

    def __getitem__(self, index):
        source, episode, frame, history = self.keyframes[index]
        if source is not None:
            return self._v3_reset(source.read(episode), episode, frame, history)
        anchor, instruction = self._read_frame(episode, 0 if history else frame)
        sample = {"start_items": [anchor], "task": instruction}
        if history:
            window = []
            for context_frame in range(frame - history + 1, frame + 1):
                item, task = self._read_frame(
                    episode, context_frame, include_action=True
                )
                if task != instruction:
                    raise ValueError("KIR context and reference must share a task")
                window.append(item)
            sample["target_items"] = window
        return sample

    def _v3_reset(self, episode, index: int, frame: int, history: int) -> dict:
        if frame >= len(episode.timestamps):
            raise ValueError(
                f"Frame {frame} outside episode {index} of length {len(episode.timestamps)}"
            )
        first = max(0, frame - history)
        actions = episode.actions[first:frame]
        if not episode.valid[first:frame].all() or not torch.isfinite(actions).all():
            raise ValueError(
                f"Invalid KIR history actions [{first}, {frame}) in episode {index}"
            )
        local = list(range(frame - history + 1, frame + 1))
        ids = np.unique([0 if history else frame, *(max(0, k) for k in local)])
        views = [
            frames.mul(255).clamp_(0, 255).byte().permute(0, 2, 3, 1).numpy()
            for frames in episode.decode_views(ids)
        ]
        images = {}
        for i, k in enumerate(ids):
            wrist = Image.fromarray(views[1][i]) if self.include_wrist else None
            images[k] = self._image(Image.fromarray(views[0][i]), wrist)
        sample = {
            "start_items": [{"image": images[0 if history else frame]}],
            "task": episode.task,
        }
        if history:
            # v3 stores the outgoing action; a local observation needs its incoming action.
            sample["target_items"] = [
                {
                    "image": images[max(0, k)],
                    "action": episode.actions[k - 1]
                    if k > 0
                    else actions.new_zeros(10),
                }
                for k in local
            ]
        return sample

    def _image(self, external, wrist):
        canvas, _ = prepare_canvas(external, wrist, self.width, self.height)
        return torch.from_numpy(np.array(canvas)).permute(2, 0, 1).float().div_(255)

    def _read_frame(self, episode, frame, *, include_action=False):
        external, wrist, metadata = load_lerobot_observation(
            self.root,
            episode,
            frame,
            include_action=include_action,
            include_wrist=self.include_wrist,
        )
        item = {"image": self._image(external, wrist)}
        if include_action:
            action = torch.as_tensor(metadata["cosmos_action"], dtype=torch.float32)
            if action.shape != (10,) or not torch.isfinite(action).all():
                raise ValueError(
                    "KIR requires one finite native 10D action per local frame"
                )
            item["action"] = action
        return item, metadata["instruction"]
