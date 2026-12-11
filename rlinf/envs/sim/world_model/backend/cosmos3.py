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

"""Native Cosmos dynamics for the standard world-model environment."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf

from rlinf.envs.sim.world_model.backend import (
    FrameQueue,
    load_wovr_reward_model,
    wovr_reward_instructions,
)
from rlinf.envs.sim.world_model.registry import register_backend
from rlinf.models.embodiment.cosmos3.closed_loop_io import augment_prompt
from rlinf.models.embodiment.cosmos3.wovr_policy import Cosmos3WoVRPolicy


class _WoVRSuccessProbability(torch.nn.Module):
    """Score frames with the Spatial classifier's sigmoid head before rounding."""

    def __init__(self, classifier: torch.nn.Module):
        super().__init__()
        self.net = classifier.net

    @torch.no_grad()
    def predict_rew(self, images: torch.Tensor) -> torch.Tensor:
        return self.net(images.clamp(-1.0, 1.0).float())


@register_backend("cosmos3")
class Cosmos3Backend:
    """Hold one frozen simulator with the policy's ``omni.*`` weight namespace.

    WorldModelEnv owns resets, rewards, and episode endings. For a five-frame
    window the session retains the reference and the most recent four frames
    with their incoming actions across chunks.
    """

    supports_kir = True
    requires_instructions = True

    def __init__(
        self,
        cfg: Any,
        device: torch.device,
        shared_model: Cosmos3WoVRPolicy | None = None,
    ) -> None:
        self.cfg, self.device = cfg, device
        self.chunk = int(cfg.chunk)
        self.condition_frame_length = int(cfg.condition_frame_length)
        self.image_size = tuple(cfg.image_size)
        if self.chunk <= 0 or self.condition_frame_length <= 0:
            raise ValueError("Cosmos chunk and condition_frame_length must be positive")
        if len(self.image_size) != 2 or any(int(size) <= 0 for size in self.image_size):
            raise ValueError("Cosmos image_size must contain positive [height, width]")
        if cfg.get("action_dim", 10) != 10:
            raise ValueError("Cosmos dynamics require native normalized 10D actions")
        if type(cfg.get("share_weights", False)) is not bool:
            raise ValueError("Cosmos share_weights must be a boolean")
        model_cfg = OmegaConf.to_container(cfg.model_cfg, resolve=True)
        self.camera_mode = model_cfg.get("camera_mode", "concat_view")
        if model_cfg.setdefault("num_action_chunks", self.chunk) != self.chunk:
            raise ValueError("Cosmos model_cfg.num_action_chunks must equal env.chunk")
        self.action_horizon = model_cfg.get("action_horizon")
        if self.action_horizon is None:
            self.action_horizon = self.chunk
        if self.chunk > self.action_horizon:
            raise ValueError("Cosmos env.chunk must be at most action_horizon")
        if cfg.get("num_frames") not in (
            None,
            self.action_horizon + self.condition_frame_length,
        ):
            raise ValueError(
                "Cosmos num_frames must equal the predicted chunk length "
                "(action_horizon) plus the condition window"
            )
        if "device" in model_cfg and torch.device(model_cfg["device"]) != device:
            raise ValueError(
                "Cosmos model_cfg.device must match the environment placement"
            )
        model_cfg.setdefault("device", str(device))
        if shared_model is not None and not cfg.get("share_weights", False):
            raise ValueError("A shared Cosmos model requires share_weights=true")
        self.model = (
            (
                Cosmos3WoVRPolicy.from_pretrained(model_cfg, for_simulation=True)
                if shared_model is None
                else shared_model
            )
            .eval()
            .requires_grad_(False)
        )
        if self.condition_frame_length not in (1, 1 + self.model.temporal_factor):
            raise ValueError(
                "Cosmos condition window must be one image or one reference plus a VAE block"
            )
        self.weight_version = 0
        self._sessions: dict[int, dict[str, Any]] = {}

    @staticmethod
    def build_dataset(cfg: Any) -> Any:
        """Reuse curated LeRobot keyframes or the existing WoVR NPY trajectories."""
        if cfg.get("dataset") is not None:
            from rlinf.data.datasets.cosmos3_keyframes import Cosmos3KeyframeDataset

            return Cosmos3KeyframeDataset(
                cfg.dataset,
                cfg.image_size,
                enable_kir=cfg.get("enable_kir", True),
                action_stats_path=cfg.get("action_stats_path"),
                condition_frame_length=cfg.condition_frame_length,
                camera_mode=OmegaConf.select(
                    cfg, "model_cfg.camera_mode", default="concat_view"
                ),
            )
        from rlinf.data.datasets.world_model import NpyTrajectoryDatasetWrapper

        dataset = NpyTrajectoryDatasetWrapper(
            cfg.initial_image_path,
            enable_kir=cfg.get("enable_kir", True),
            action_key=cfg.get("dataset_action_key", "cosmos_action"),
            target_n_frames=max(0, cfg.condition_frame_length - 1),
        )
        if dataset.action_dim != 10:
            raise ValueError(
                "Cosmos NPY trajectories must contain native normalized 10D actions"
            )
        return dataset

    @staticmethod
    def load_reward_model(cfg: Any) -> torch.nn.Module:
        """Load an existing RLinf or WoVR success classifier without training it."""
        reward = cfg.reward_model
        if reward.get("use_success_probability", False):
            if reward.type != "ResnetRewModel":
                raise ValueError("use_success_probability requires ResnetRewModel")
            return _WoVRSuccessProbability(load_wovr_reward_model(cfg)).requires_grad_(
                False
            )
        if reward.type == "resnet":
            if not reward.get("model_path"):
                raise ValueError(
                    "Cosmos reward_model.model_path must name a trained checkpoint"
                )
            from rlinf.models.embodiment.reward import get_reward_model_class

            model_cfg = OmegaConf.merge(
                {"precision": "fp32", "pretrained": False}, reward
            )
            return get_reward_model_class("resnet")(model_cfg).requires_grad_(False)
        if reward.type in ("ResnetRewModel", "TaskEmbedResnetRewModel"):
            return load_wovr_reward_model(cfg).requires_grad_(False)
        raise ValueError(f"Unsupported Cosmos reward model type: {reward.type!r}")

    def reward_instructions(self, env: Any) -> list[str] | None:
        """Repeat each raw task instruction for its generated frames."""
        return wovr_reward_instructions(env)

    def reward_images(self, images: torch.Tensor) -> torch.Tensor:
        """Select the classifier's camera from normalized [B,3,H,W] canvases."""
        view = self.cfg.reward_model.get("camera_view", "canvas")
        if view not in ("canvas", "external", "wrist"):
            raise ValueError(
                "reward_model.camera_view must be canvas, external, or wrist"
            )
        if self.camera_mode == "image":
            if view == "wrist":
                raise ValueError("Single-view Cosmos dynamics have no wrist camera")
            view = "canvas"
        if view != "canvas":
            height, width = self.cfg.reward_model.get(
                "view_size", [images.shape[-2], images.shape[-1] // 2]
            )
            height, width = int(height), int(width)
            if (
                height <= 0
                or width <= 0
                or height > images.shape[-2]
                or 2 * width > images.shape[-1]
            ):
                raise ValueError(
                    "reward_model.view_size must fit two cameras within the canvas"
                )
            start = 0 if view == "external" else width
            images = images[..., :height, start : start + width]
        size = self.cfg.reward_model.get("input_size")
        if size is not None and tuple(size) != images.shape[-2:]:
            images = torch.nn.functional.interpolate(
                images.float(), size=tuple(size), mode="bilinear", align_corners=False
            )
        return images

    def open_session(
        self,
        env_ids: Sequence[int],
        init_frames: FrameQueue,
        init_actions: torch.Tensor,
        seeds: Sequence[int],
        instructions: Sequence[str] | None = None,
    ) -> None:
        """Start each slot with a reference and its optional local history."""
        if instructions is None or not (
            len(env_ids) == len(init_frames) == len(seeds) == len(instructions)
        ):
            raise ValueError(
                "Cosmos sessions require one condition window, seed, and instruction per slot"
            )
        history_length = self.condition_frame_length - 1
        if history_length and (
            init_actions.shape != (len(env_ids), self.condition_frame_length, 10)
            or not torch.isfinite(init_actions).all()
        ):
            raise ValueError("Expected finite native actions for the condition window")
        sessions = {}
        for row, env_id in enumerate(env_ids):
            frames = torch.stack(list(init_frames[row]))
            expected = (self.condition_frame_length, 3, 1, *self.image_size)
            if tuple(frames.shape) != expected or not torch.isfinite(frames).all():
                raise ValueError(
                    f"Expected a finite Cosmos condition window {expected}, got {frames.shape}"
                )
            pixels = (
                ((frames[:, :, 0].float().cpu().clamp(-1, 1) + 1) * 127.5)
                .round()
                .to(torch.uint8)
                .permute(0, 2, 3, 1)
                .numpy()
            )
            sessions[int(env_id)] = {
                "context": pixels,
                "history_actions": init_actions[row, 1:].detach().float().cpu().clone()
                if history_length
                else None,
                "prompt": augment_prompt(
                    instructions[row], camera_mode=self.camera_mode
                ),
                "seed": int(seeds[row]),
                "step": 0,
            }
        self._sessions.update(sessions)

    def close_session(self, env_ids: Sequence[int]) -> None:
        """Release only the requested slots."""
        for env_id in env_ids:
            self._sessions.pop(int(env_id), None)

    @torch.no_grad()
    def generate(self, env_ids: Sequence[int], actions: torch.Tensor) -> torch.Tensor:
        """Advance slots atomically and return new frames [B,3,chunk,H,W] in [-1,1]."""
        ids = [int(env_id) for env_id in env_ids]
        actions = torch.as_tensor(actions).detach().float().cpu()
        expected = (len(ids), self.action_horizon, 10)
        if tuple(actions.shape) != expected or not torch.isfinite(actions).all():
            raise ValueError(
                f"Expected finite native actions {expected}, got {actions.shape}"
            )
        if len(set(ids)) != len(ids) or any(
            env_id not in self._sessions for env_id in ids
        ):
            raise ValueError(
                "Cosmos generation requires distinct slots with open sessions"
            )
        # Another train/eval environment can offload this shared module independently.
        self.onload()
        if not ids:
            return torch.empty(
                (0, 3, self.chunk, *self.image_size), dtype=torch.float32
            )
        batch_size = self.model.rollout_batch_size
        context_length = self.condition_frame_length
        contexts = []
        prompts = []
        seeds = []
        histories = []
        for env_id in ids:
            session = self._sessions[env_id]
            seeds.append(
                int(
                    np.random.SeedSequence(
                        [
                            session["seed"],
                            env_id,
                            session["step"],
                        ]
                    ).generate_state(1)[0]
                )
            )
            context = session["context"]
            contexts.append(context if context_length > 1 else context[0])
            prompts.append(session["prompt"])
            histories.append(session["history_actions"])

        videos = []
        expected_frames = (
            self.action_horizon + context_length,
            *self.image_size,
            3,
        )
        for start in range(0, len(ids), batch_size):
            stop = min(start + batch_size, len(ids))
            frames_batch = self.model.generate_dynamics_batch(
                contexts[start:stop],
                prompts[start:stop],
                actions[start:stop],
                seeds[start:stop],
                history_actions=histories[start:stop],
            )
            expected_batch = (stop - start, *expected_frames)
            if frames_batch.dtype != np.uint8 or frames_batch.shape != expected_batch:
                raise ValueError(
                    f"Expected Cosmos RGB uint8 frames {expected_batch}, "
                    f"got {frames_batch.shape}/{frames_batch.dtype}"
                )
            # The full predicted plan conditions dynamics. Reward and the next
            # policy observation use only the portion the environment executes.
            for frames in frames_batch:
                videos.append(
                    frames[context_length : context_length + self.chunk].copy()
                )
        for row, (env_id, video) in enumerate(zip(ids, videos, strict=True)):
            session = self._sessions[env_id]
            history_length = context_length - 1
            if history_length:
                context = session["context"]
                tail = np.concatenate((context[1:], video))[-history_length:]
                session["context"] = np.concatenate((context[:1], tail))
                session["history_actions"] = torch.cat(
                    (session["history_actions"], actions[row, : self.chunk])
                )[-history_length:]
            else:
                session["context"] = video[-1:].copy()
            session["step"] += 1
        return (
            torch.from_numpy(np.stack(videos))
            .permute(0, 4, 1, 2, 3)
            .float()
            .div_(127.5)
            .sub_(1)
        )

    def on_weights_updated(self, version: int) -> None:
        """Record the published actor version; sessions store pixels, not model caches."""
        if type(version) is not int or version < self.weight_version:
            raise ValueError(
                "Cosmos simulator weight versions must be nondecreasing integers"
            )
        self.weight_version = version
        self.model._text_prefixes.clear()

    def offload(self) -> None:
        """Move the simulator off its execution device between environment phases."""
        self.model.to("cpu")

    def onload(self) -> None:
        """Restore the simulator to the environment worker's device."""
        target = self.device
        if target.type != "cpu" and target.index is None:
            from rlinf.scheduler import Worker

            target = torch.device(target.type, Worker.torch_platform.current_device())
        if self.model.device != target:
            self.model.to(target)
