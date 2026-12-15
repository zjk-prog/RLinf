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

"""Cosmos3 SFT dataloader builder.

The batch structure ``OmniMoTModel.training_step`` consumes (per-sample grouped
lists for video / text_token_ids / action, packed under a token budget) is
produced by cosmos's own ``PackingDataLoader``.
"""

from __future__ import annotations

import contextlib
import json
import os
import random
from pathlib import Path

from torch.utils.data import ConcatDataset
from torchdata.stateful_dataloader import StatefulDataLoader
from torchdata.stateful_dataloader.sampler import StatefulDistributedSampler

from rlinf.data.datasets.common.epoch import forward_set_epoch
from rlinf.utils.logging import get_logger

# Now the cosmos3 model just support libero in RLinf.
_DATA_TYPE_TO_EXPERIMENT = {
    "libero_10": "action_policy_libero_nano",  # libero_10 task, Default Settings
    "libero_all": "action_policy_libero_all_nano",  # libero_all task
}

_VALID_DATA_TYPES = frozenset(_DATA_TYPE_TO_EXPERIMENT.keys())


def _detect_data_type(data_paths: str) -> str:
    """Auto-detect data_type from the dataset directory structure."""
    import os as _os

    _LIBERO_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
    if all(_os.path.isdir(_os.path.join(data_paths, s)) for s in _LIBERO_SUITES):
        return "libero_all"
    return "libero_10"


def _build_sdk_libero_dataset(**kwargs):
    """Restore SDK-native openness before its packed SFT pipeline normalizes actions."""
    from cosmos_framework.data.generator.action.datasets.action_sft_dataset import (
        get_action_libero_sft_dataset,
    )

    from rlinf.data.datasets.cosmos3.lerobot_v3_writer import has_signed_gripper

    dataset = get_action_libero_sft_dataset(**kwargs)
    sft = dataset._dataset if kwargs.get("iterable_shuffle") else dataset
    libero = sft._dataset
    if has_signed_gripper(libero._info):
        actions = libero._row_action
        actions[:, -1] = (actions[:, -1] + 1) / 2
    return dataset


def build_cosmos3_sft_dataloader(
    cfg,
    data_paths,
    eval_dataset: bool = False,
    *,
    world_size: int = 1,
    rank: int = 0,
):
    """Build the Cosmos3 action-policy or PACE forward-dynamics dataloader."""
    logger = get_logger()
    if eval_dataset:
        raise NotImplementedError("Cosmos3 SFT eval dataloader is not supported yet.")

    if cfg.data.get("data_type") == "pace":
        if data_paths is None:
            data_paths = cfg.data.get("train_data_paths")
        p = cfg.data.pace.get("update_probability", 1.0)
        if p == 1:
            return _build_pace_dataloader(cfg, data_paths, world_size, rank)
        wam_paths = cfg.data.pace.get("wam_data_paths") or data_paths
        wam_success_only = bool(cfg.data.pace.get("wam_success_only", False))
        wam, meta = _build_pace_dataloader(
            cfg,
            wam_paths,
            world_size,
            rank,
            mode="wam",
            success_only=wam_success_only,
        )
        loaders = {"wam": wam}
        if p > 0:
            loaders["pace"], meta = _build_pace_dataloader(
                cfg, data_paths, world_size, rank
            )
        return PaceWamLoader(loaders, probability=p, seed=cfg.actor.seed), meta

    from cosmos_framework.configs.base.config import make_config
    from cosmos_framework.utils.config_helper import override
    from cosmos_framework.utils.lazy_config import instantiate

    from rlinf.models.embodiment.cosmos3 import _cosmos_framework_root

    model_cfg = cfg.actor.model
    data_cfg = cfg.data

    data_type = data_cfg.get("data_type", None)
    if data_type is None:
        # Auto-detect the data type from the dataset directory structure.
        data_type = _detect_data_type(str(data_paths))
        logger.info(
            f"Auto-detected data_type='{data_type}' from dataset at {data_paths}"
        )

    assert data_type in _VALID_DATA_TYPES, (
        f"Invalid data_type='{data_type}'. Valid: {sorted(_VALID_DATA_TYPES)}"
    )

    experiment_name = _DATA_TYPE_TO_EXPERIMENT[data_type]

    # Set the LIBERO_ROOT environment variable to the dataset directory.
    os.environ["LIBERO_ROOT"] = str(data_paths)

    max_samples_per_batch = model_cfg.get("max_samples_per_batch", None)
    num_workers = int(data_cfg.get("num_workers", 4))

    with contextlib.chdir(_cosmos_framework_root()):
        cosmos_data_cfg = make_config()
        cosmos_data_cfg = override(
            cosmos_data_cfg, ["--", f"experiment={experiment_name}"]
        )

        dl_cfg = cosmos_data_cfg.dataloader_train
        for stream in dl_cfg.dataloader.datasets.values():
            stream.dataset._target_ = (
                "rlinf.data.datasets.cosmos3.dataloader._build_sdk_libero_dataset"
            )
        # Optional smoke/memory knob: shrink the packed batch (recipe default 128).
        if max_samples_per_batch is not None:
            dl_cfg.max_samples_per_batch = int(max_samples_per_batch)
        try:
            dl_cfg.dataloader.num_workers = num_workers
        except Exception:  # noqa: BLE001
            pass

        loader = instantiate(dl_cfg)

    try:
        num_batches = len(loader)
    except Exception:  # noqa: BLE001 - iterable loader may not expose len
        num_batches = -1

    logger.info(
        "Cosmos3 SFT dataloader (cosmos PackingDataLoader): "
        "data_type='%s' -> experiment='%s' dataset=%s "
        "len=%s max_samples_per_batch=%s",
        data_type,
        experiment_name,
        data_paths,
        num_batches,
        max_samples_per_batch,
    )
    return loader, {"num_samples": num_batches if num_batches > 0 else 1}


def _keep_samples(samples: list[dict]) -> list[dict]:
    return samples


class _PaceSampler(StatefulDistributedSampler):
    def state_dict(self):
        return {**super().state_dict(), "epoch": self.epoch}

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.set_epoch(state_dict["epoch"])


class PaceWamLoader:
    """Advance the selected data stream for a rank-synchronous optimizer step."""

    def __init__(
        self, loaders: dict[str, StatefulDataLoader], probability: float, seed: int
    ):
        self.loaders = loaders
        self.probability = probability
        self.seed = seed
        self.iterators = {}
        self.set_step(0)

    def __len__(self) -> int:
        return len(self.loaders.get("pace", self.loaders["wam"]))

    def __iter__(self):
        return self

    def set_step(self, step: int) -> None:
        # Rank-local training RNG must not affect the shared objective schedule.
        draw = random.Random(f"{self.seed}:{step}").random()
        self.mode = "pace" if draw < self.probability else "wam"

    def __next__(self):
        loader = self.loaders[self.mode]
        if self.mode not in self.iterators:
            self.iterators[self.mode] = iter(loader)
        try:
            return next(self.iterators[self.mode])
        except StopIteration:
            forward_set_epoch(loader, loader.sampler.epoch + 1)
            self.iterators[self.mode] = iter(loader)
            return next(self.iterators[self.mode])

    def state_dict(self) -> dict:
        return {
            "pace_wam": {
                mode: self.loaders[mode].state_dict() for mode in self.iterators
            }
        }

    def load_state_dict(self, state: dict) -> None:
        # An existing PACE checkpoint has only the forward-dynamics stream.
        streams = state.get("pace_wam", {"pace": state})
        self.iterators.clear()
        for mode, loader in self.loaders.items():
            if mode in streams:
                loader.load_state_dict(streams[mode])
                self.iterators[mode] = iter(loader)


def _build_window_loader(cfg, dataset, world_size: int, rank: int):
    batch_size = cfg.actor.micro_batch_size
    if len(dataset) < world_size * batch_size:
        raise ValueError("Cosmos SFT needs at least one complete microbatch per rank")
    sampler = _PaceSampler(
        dataset, world_size, rank, seed=cfg.actor.seed, drop_last=True
    )
    return StatefulDataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=cfg.data.get("num_workers", 0),
        collate_fn=_keep_samples,
        drop_last=True,
    )


def _build_pace_dataloader(
    cfg,
    data_paths,
    world_size: int,
    rank: int,
    *,
    mode: str = "forward_dynamics",
    success_only: bool = False,
):
    from rlinf.data.datasets.cosmos3.lerobot_v3_dataset import Cosmos3LeRobotV3Dataset
    from rlinf.data.datasets.cosmos3.lerobot_v3_writer import action_stats_file
    from toolkits.cosmos3.pace_dataset import PaceWindows, action_stats_digest

    paths = [data_paths] if isinstance(data_paths, (str, Path)) else data_paths
    shards = []
    for name in paths:
        path = Path(name).expanduser().resolve()
        if (path / "meta/info.json").is_file():
            shards.append(path)
        elif path.is_dir() and (children := sorted(path.glob("shard-*"))):
            shards.extend(children)
        else:
            raise ValueError(
                f"Expected a LeRobot v3 dataset or PACE collection at {path}"
            )
    if not shards or len(set(shards)) != len(shards):
        raise ValueError("Expected at least one distinct dataset shard")

    canonical = [path for path in shards if (path / "meta/episodes").is_dir()]
    legacy = [path for path in shards if path not in canonical]
    model = cfg.actor.model
    pace = cfg.data.pace
    datasets = []
    if canonical:
        for path in canonical:
            manifest = path / "pace.json"
            if manifest.is_file():
                recorded = json.loads(manifest.read_text())["action_stats_sha256"]
                if recorded != action_stats_digest(
                    action_stats_file(pace.get("action_stats_path"))
                ):
                    raise ValueError(f"Incompatible PACE action statistics in {path}")
        datasets.append(
            Cosmos3LeRobotV3Dataset(
                canonical,
                mode=mode,
                horizon=model.action_horizon,
                history=pace.history,
                stride=pace.stride,
                image_size=tuple(model.image_size),
                camera_mode=model.get("camera_mode", "image"),
                fps=model.fps if mode == "forward_dynamics" else None,
                split=cfg.data.get("split", "train"),
                val_ratio=cfg.data.get("val_ratio", 0),
                seed=cfg.data.get("seed", 0),
                action_stats_path=pace.get("action_stats_path"),
                success_only=success_only,
            )
        )
    if legacy:
        if mode == "wam" or not all((path / "pace.json").is_file() for path in legacy):
            raise ValueError(f"Expected LeRobot v3 for {mode}, got {legacy}")
        if pace.history < 0 or pace.stride <= 0:
            raise ValueError(
                "PACE history must be nonnegative and stride must be positive"
            )
        datasets.append(
            PaceWindows(
                legacy,
                model.action_horizon,
                pace.history,
                tuple(model.image_size),
                model.fps,
                pace.stride,
                action_stats_digest(action_stats_file(pace.get("action_stats_path"))),
            )
        )
    dataset = datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)
    loader = _build_window_loader(cfg, dataset, world_size, rank)
    get_logger().info(
        "Cosmos3 %s: %d windows, %d shards, %d batches per rank",
        mode,
        len(dataset),
        len(shards),
        len(loader),
    )
    return loader, {"num_samples": len(dataset)}
