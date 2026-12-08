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

"""Physical PACE collection through RLinf's existing evaluation workers."""

import json
from collections import Counter
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

import numpy as np
import torch

from rlinf.scheduler import Channel
from rlinf.workers.env.env_worker import EnvWorker
from toolkits.cosmos3.pace_dataset import (
    ACTION_REPRESENTATION,
    action_stats_digest,
)


def pace_trials(cfg) -> list[tuple[int, int, int]]:
    """Return the exact task, seed, and trial IDs requested by the recipe."""
    tasks = list(cfg.tasks)
    seeds = list(cfg.seeds)
    count = cfg.trials_per_task
    if (
        not tasks
        or len(set(tasks)) != len(tasks)
        or any(type(task) is not int or not 0 <= task < 10 for task in tasks)
        or not seeds
        or len(set(seeds)) != len(seeds)
        or any(type(seed) is not int or seed < 0 for seed in seeds)
        or type(count) is not int
        or count <= 0
    ):
        raise ValueError(
            "PACE needs distinct Spatial tasks and seeds and a positive trial count"
        )
    return list(product(tasks, seeds, range(count)))


def prepare_pace_evaluation(cfg) -> None:
    """Set the common rollout schedule before launching the two worker groups."""
    env = cfg.env.eval
    model = cfg.rollout.model
    if (
        env.env_type != "libero"
        or env.task_suite_name != "libero_spatial"
        or env.action_normalization != "quantile_rot"
        or env.auto_reset
        or env.ignore_terminations
        or env.skip_intermediate_renders
        or env.video_cfg.save_video
        or (env.get("data_collection") or {}).get("enabled", False)
        or model.model_type != "cosmos3"
        or not model.wovr.enabled
        or model.action_dim != 10
        or model.camera_mode != "image"
        or not model.eval_flow_ode
        or cfg.rollout.get("rollout_backend", "huggingface") != "huggingface"
        or cfg.runner.get("enable_decoupled_mode", False)
        or cfg.runner.get("rtc", {}).get("enabled", False)
        or cfg.reward.get("use_reward_model", False)
        or env.max_episode_steps != env.max_steps_per_rollout_epoch
        or env.max_episode_steps <= 0
        or env.total_num_envs <= 0
    ):
        raise ValueError(
            "PACE needs a single-view Cosmos3 physics evaluation with full chunk frames"
        )
    trials = pace_trials(env.pace)
    env.rollout_epoch = (len(trials) + env.total_num_envs - 1) // env.total_num_envs

    root = Path(env.pace.output_dir)
    if root.exists():
        raise FileExistsError(f"PACE output directory already exists: {root}")


@dataclass
class _Trajectory:
    task: str
    frames: list[np.ndarray]
    actions: list[np.ndarray] = field(default_factory=list)
    controls: list[np.ndarray] = field(default_factory=list)


class PaceStage:
    """Record one environment stage, excluding padding and post-terminal steps."""

    def __init__(self, cfg, env, trials, shard: int, num_slots: int):
        self.env = env
        self.trials = trials
        self.num_slots = num_slots
        self.world_slots = cfg.env.eval.total_num_envs
        self.start_slot = shard * num_slots
        self.policy_seed = int(cfg.actor.seed)
        self.root = Path(cfg.env.eval.pace.output_dir) / f"shard-{shard:03d}"
        self.model = cfg.rollout.model
        self.metadata = {
            "source": "libero_physics",
            "suite": "libero_spatial",
            "sampler": "Euler Flow ODE",
            "sampler_steps": self.model.num_inference_steps,
            "sampler_shift": self.model.shift,
            "sampler_guidance": self.model.guidance_scale,
            "policy_weights": cfg.runner.get("ckpt_path")
            or self.model.sft_weights_path,
            "action_representation": ACTION_REPRESENTATION,
            "action_stats_sha256": action_stats_digest(cfg.env.eval.action_stats_path),
        }
        self.expected = sum(
            len(self.batch(epoch)) for epoch in range(cfg.env.eval.rollout_epoch)
        )
        self.action_stats_path = cfg.env.eval.action_stats_path
        self.dataset = None
        self.episodes = []
        self.active = {}

    def batch(self, epoch: int) -> list[tuple[int, int, int]]:
        start = epoch * self.world_slots + self.start_slot
        return self.trials[start : start + self.num_slots]

    def reset(self, epoch: int):
        if self.active:
            raise RuntimeError("PACE reset arrived before all assigned episodes ended")
        batch = self.batch(epoch)
        padded = batch + [self.trials[-1]] * (self.num_slots - len(batch))
        reset_ids = []
        for task, _, trial in padded:
            if trial >= self.env.trial_id_bins[task]:
                raise ValueError(
                    f"LIBERO task {task} does not provide reset index {trial}"
                )
            offset = int(self.env.cumsum_trial_id_bins[task - 1]) if task else 0
            reset_ids.append(offset + trial)
        self.env.is_start = False
        obs, info = self.env.reset(
            reset_state_ids=np.asarray(reset_ids, dtype=np.int64),
            seed=[seed for _, seed, _ in padded],
        )
        if list(zip(self.env.task_ids, self.env.trial_ids, strict=True)) != [
            (task, trial) for task, _, trial in padded
        ]:
            raise RuntimeError("LIBERO returned reset IDs different from the PACE plan")
        self.active = {
            slot: _Trajectory(
                obs["task_descriptions"][slot],
                [obs["main_images"][slot].numpy().copy()],
            )
            for slot in range(len(batch))
        }
        self.batch_trials = padded
        self.step = 0
        return self._seed_obs(obs), info

    def _seed_obs(self, obs):
        obs["policy_seeds"] = torch.tensor(
            [
                int(
                    np.random.SeedSequence(
                        [self.policy_seed, seed, task, trial, self.step]
                    ).generate_state(1)[0]
                )
                % (2**31)
                for task, seed, trial in self.batch_trials
            ],
            dtype=torch.long,
        )
        return obs

    def step_chunk(self, native_actions, controller_actions):
        result = self.env.chunk_step(controller_actions)
        observations, _, terminations, truncations, _ = result
        if (
            any(obs is None for obs in observations)
            or len(observations) != native_actions.shape[1]
        ):
            raise RuntimeError(
                "Expected one rendered LIBERO observation per action in the chunk"
            )
        valid = torch.zeros(self.num_slots, dtype=torch.bool)
        valid[list(self.active)] = True
        for index, obs in enumerate(observations):
            completed = []
            for slot, trajectory in self.active.items():
                trajectory.actions.append(
                    np.asarray(native_actions[slot, index], dtype=np.float32).copy()
                )
                trajectory.controls.append(controller_actions[slot, index].copy())
                trajectory.frames.append(obs["main_images"][slot].numpy().copy())
                if terminations[slot, index] or truncations[slot, index]:
                    self._save(slot, trajectory, bool(terminations[slot, index]))
                    completed.append(slot)
            for slot in completed:
                del self.active[slot]
        self.step += len(observations)
        self._seed_obs(observations[-1])
        return (
            result[0],
            result[1],
            terminations & valid[:, None],
            truncations & valid[:, None],
            result[4],
        )

    def _save(self, slot: int, trajectory: _Trajectory, success: bool) -> None:
        from rlinf.data.datasets.cosmos3.lerobot_v3_writer import Cosmos3LeRobotV3Writer

        if self.dataset is None:
            self.dataset = Cosmos3LeRobotV3Writer(
                self.root, fps=self.model.fps, action_stats_path=self.action_stats_path
            )
        episode = len(self.episodes)
        task, seed, trial = self.batch_trials[slot]
        controls = np.stack(trajectory.controls)
        controls[:, -1] *= -1  # LIBERO commands use -1 for open; v3 uses +1.
        parquet = self.dataset.add_episode(
            trajectory.task,
            controls,
            np.stack(trajectory.frames),
            cosmos_actions=np.stack(trajectory.actions),
        )
        self.episodes.append(
            {
                "episode_index": episode,
                "parquet": parquet.relative_to(self.root).as_posix(),
                "task": trajectory.task,
                "task_id": task,
                "trial": trial,
                "seed": seed,
                "steps": len(trajectory.actions),
                "success": success,
            }
        )

    def finish(self) -> None:
        if self.active or len(self.episodes) != self.expected:
            raise RuntimeError(
                f"Expected {self.expected} PACE episodes at {self.root}, got {len(self.episodes)}"
            )
        if self.episodes:
            self.dataset.finish()
            (self.root / "pace.json").write_text(
                json.dumps({**self.metadata, "episodes": self.episodes}, indent=2)
                + "\n"
            )


class PaceEnvWorker(EnvWorker):
    """Keep the standard evaluation channels and write aligned PACE trajectories."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self._pace_stages = {}
        self._pace_trials = pace_trials(cfg.env.eval.pace)

    def _reset_eval_env(self, stage_id: int, epoch: int):
        if stage_id not in self._pace_stages:
            self._pace_stages[stage_id] = PaceStage(
                self.cfg,
                self.eval_env_list[stage_id],
                self._pace_trials,
                self._rank * self.stage_num + stage_id,
                self.eval_num_envs_per_stage,
            )
        return self._pace_stages[stage_id].reset(epoch)

    def _step_eval_env(self, stage_id: int, raw_actions, chunk_actions):
        return self._pace_stages[stage_id].step_chunk(raw_actions, chunk_actions)

    def evaluate(self, input_channel: Channel, rollout_channel: Channel):
        metrics = super().evaluate(input_channel, rollout_channel)
        for stage in self._pace_stages.values():
            stage.finish()
            self.log_info(f"Saved {len(stage.episodes)} PACE episodes in {stage.root}")
        return metrics


def verify_pace_evaluation(cfg) -> Path:
    """Verify each planned trajectory was exported exactly once across shards."""
    root = Path(cfg.env.eval.pace.output_dir)
    shards = sorted(root.glob("shard-*/pace.json"))
    rows = [
        row for shard in shards for row in json.loads(shard.read_text())["episodes"]
    ]
    actual = Counter((row["task_id"], row["seed"], row["trial"]) for row in rows)
    expected = Counter(pace_trials(cfg.env.eval.pace))
    if actual != expected:
        raise RuntimeError(
            f"PACE collection at {root} has {sum((expected - actual).values())} missing and "
            f"{sum((actual - expected).values())} unexpected or duplicate trajectories"
        )
    summary = root / "collection.json"
    summary.write_text(
        json.dumps(
            {
                "episodes": len(rows),
                "episodes_per_task": dict(
                    sorted(Counter(row["task_id"] for row in rows).items())
                ),
                "shards": [str(manifest.parent) for manifest in shards],
            },
            indent=2,
        )
        + "\n"
    )
    return summary
