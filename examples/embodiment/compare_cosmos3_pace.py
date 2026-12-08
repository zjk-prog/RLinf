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

"""Run the paired LIBERO comparison with a native single-view PACE checkpoint."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

from examples.embodiment.compare_cosmos3_libero import (
    LiberoCase,
    Trajectory,
    comparison_cases,
    paired_frames,
    run_batched_trajectories,
    save_comparison,
    save_trajectory,
)
from examples.embodiment.cosmos3_libero_env import LiberoComparisonEnv
from rlinf.envs.action_utils import prepare_actions
from rlinf.envs.sim.world_model.backend.cosmos3 import Cosmos3Backend
from rlinf.models.embodiment.cosmos3.closed_loop_io import save_video
from rlinf.models.embodiment.cosmos3.wovr_policy import Cosmos3WoVRPolicy
from toolkits.cosmos3.evaluate_libero_spatial_edge import grpo_actions
from toolkits.cosmos3.evaluate_sft_checkpoints import WEIGHTS, training_config

CONFIG = Path(__file__).parent / "config/cosmos3_wovr.yaml"
WM_STEPS = 30


class NativePolicy:
    def __init__(self, model, model_cfg, prompts, cases):
        self.model = model
        self.cfg = model_cfg
        self.prompts = prompts
        self.cases = [(task, reset, None) for task, reset in cases]
        self.step = 0

    def predict_batch(self, images):
        start = time.monotonic()
        obs = {
            "main_images": torch.from_numpy(images),
            "task_descriptions": self.prompts,
        }
        native = grpo_actions(
            self.model,
            self.cfg,
            obs,
            self.cases,
            self.step,
            flow_ode=self.cfg.eval_flow_ode,
        )
        controls = prepare_actions(
            native,
            "libero",
            "cosmos3",
            self.model.num_action_chunks,
            10,
            env_cfg=self.cfg,
        )
        elapsed = time.monotonic() - start
        self.last_batch_info = [{"elapsed_s": elapsed} for _ in self.prompts]
        self.step += self.model.num_action_chunks
        return native.numpy(), controls


class NativeSimulator:
    def __init__(self, backend, initial, prompts, cases, seed):
        self.backend = backend
        self.initial = initial
        self.prompts = prompts
        self.seeds = [
            int(np.random.SeedSequence([seed, task, reset]).generate_state(1)[0])
            for task, reset in cases
        ]
        self.num_envs = len(initial)
        self.slots = list(range(self.num_envs))

    def reset(self):
        history = self.backend.condition_frame_length
        frame = torch.from_numpy(self.initial).permute(0, 3, 1, 2).unsqueeze(2)
        frame = frame.float().div_(127.5).sub_(1)
        self.backend.open_session(
            self.slots,
            [[sample] * history for sample in frame],
            torch.zeros((self.num_envs, history, 10)),
            self.seeds,
            instructions=self.prompts,
        )
        return self.initial.copy()

    def step(self, native, libero):
        started = time.monotonic()
        generated = self.backend.generate(self.slots, torch.from_numpy(native))
        frames = generated.permute(0, 2, 3, 4, 1).add_(1).mul_(127.5).round_().byte()
        elapsed = time.monotonic() - started
        return frames.numpy(), [{"elapsed_s": elapsed} for _ in self.slots]


def comparison_config(args):
    from rlinf.data.datasets.cosmos3.lerobot_v3_writer import action_stats_file

    saved_path = training_config(args.checkpoint, args.training_config)
    saved = OmegaConf.load(saved_path)
    source = saved.actor.model
    if saved.data.get("data_type") != "pace" or source.get("camera_mode") != "image":
        raise ValueError("Expected a third-person Cosmos3 PACE training configuration")
    model = OmegaConf.load(CONFIG).actor.model
    model.wovr.lora_enabled = False
    model.model_path = source.model_path
    model.native_config_path = source.get("native_config_path")
    model.camera_mode = source.camera_mode
    model.image_size = source.image_size
    model.fps = source.fps
    model.action_horizon = source.action_horizon
    model.num_action_chunks = source.action_horizon
    model.action_stats_path = str(action_stats_file(saved.data.pace.action_stats_path))
    model.action_normalization = "quantile_rot"
    model.policy_seed = args.seed
    model.sft_weights_path = str(
        Path(args.policy_weights or source.sft_weights_path).resolve(strict=True)
    )
    model.num_inference_steps, model.shift = 4, 1
    model.eval_flow_ode = True
    simulator_model = model.copy()
    simulator_model.sft_weights_path = str(
        (args.checkpoint / WEIGHTS).resolve(strict=True)
    )
    simulator_model.num_inference_steps, simulator_model.shift = WM_STEPS, args.wm_shift

    height, width = model.image_size
    horizon = model.num_action_chunks
    if args.steps % horizon or height != width:
        raise ValueError("Expected whole action chunks and square observations")
    return OmegaConf.create(
        {
            "training_config": str(saved_path),
            "comparison": {
                "suite": "libero_spatial",
                "task_order_index": 0,
                "task_ids": args.tasks,
                "reset_ids": args.resets,
                "steps": args.steps,
                "reset_seed": args.seed,
                "camera_size": height,
                "camera_mode": "image",
                "settle_steps": 15,
                "action_stats_path": model.action_stats_path,
                "save_raw_frames": False,
            },
            "rollout": {"model": model},
            "env": {
                "eval": {
                    "generation": {
                        "height": height,
                        "width": width,
                        "num_frames": horizon + 1,
                        "fps": model.fps,
                    }
                }
            },
            "dynamics": {
                "model_cfg": simulator_model,
                "chunk": horizon,
                "condition_frame_length": saved.data.pace.history + 1,
                "image_size": list(model.image_size),
            },
        }
    )


def case_path(output, task, reset):
    return output / f"task_{task:03d}" / f"reset_{reset:03d}"


def save_libero_initial(path, physical, index, initial):
    path.mkdir(parents=True)
    Image.fromarray(initial).save(path / "initial_observation.png")
    np.save(path / "libero_init_state.npy", physical.init_states[index])
    np.save(path / "libero_settled_state.npy", physical.reference_states[index])


def run_live(cfg, cases, output, metadata, batch_size, record_libero):
    model = cfg.rollout.model
    steps = cfg.comparison.steps
    horizon = model.num_action_chunks
    policy = Cosmos3WoVRPolicy.from_pretrained(model).eval().requires_grad_(False)
    if not record_libero:
        backend = Cosmos3Backend(cfg.dynamics, policy.device)
    for start in range(0, len(cases), batch_size):
        batch = cases[start : start + batch_size]
        specs = [LiberoCase(cfg, *case) for case in batch]
        prompts = [spec.instruction for spec in specs]
        with LiberoComparisonEnv(cfg, batch) as physical:
            if record_libero:
                trajectories = run_batched_trajectories(
                    "libero_rollout",
                    physical,
                    NativePolicy(policy, model, prompts, batch),
                    steps,
                    horizon,
                )
                for i, ((task, reset), prompt, trajectory) in enumerate(
                    zip(batch, prompts, trajectories, strict=True)
                ):
                    path = case_path(output, task, reset)
                    save_libero_initial(path, physical, i, trajectory.frames[0])
                    save_trajectory(path, trajectory, model.fps, save_raw_frames=True)
                    (path / "instruction.txt").write_text(
                        prompt + "\n", encoding="utf-8"
                    )
                continue
            initial = physical.reset()
            learned = NativeSimulator(
                backend, initial, prompts, batch, cfg.comparison.reset_seed
            )
            try:
                a = run_batched_trajectories(
                    "cosmos_rollout",
                    learned,
                    NativePolicy(policy, model, prompts, batch),
                    steps,
                    horizon,
                )
                b = run_batched_trajectories(
                    "libero_rollout",
                    physical,
                    NativePolicy(policy, model, prompts, batch),
                    steps,
                    horizon,
                )
                replay_a = run_batched_trajectories(
                    "libero_replay_cosmos", physical, None, steps, horizon, a
                )
                replay_b = run_batched_trajectories(
                    "cosmos_replay_libero", learned, None, steps, horizon, b
                )
                for i, spec in enumerate(specs):
                    path = case_path(output, spec.task_id, spec.reset_id)
                    save_libero_initial(path, physical, i, initial[i])
                    save_comparison(
                        cfg,
                        spec,
                        path,
                        initial[i],
                        a[i],
                        b[i],
                        replay_a[i],
                        replay_b[i],
                        worker=metadata,
                        timing_scope="Native Euler policy and native UniPC dynamics; each batch latency repeats across cases.",
                    )
            finally:
                backend.close_session(learned.slots)


def run_replays(cfg, cases, output, source, metadata):
    device = torch.device("cuda", torch.cuda.current_device())
    backend = Cosmos3Backend(cfg.dynamics, device)
    steps = cfg.comparison.steps
    horizon = cfg.dynamics.chunk
    fps = cfg.rollout.model.fps
    for task, reset in cases:
        reference = case_path(source, task, reset)
        track = reference / "libero_rollout"
        original = Trajectory(
            "libero_rollout",
            np.load(track / "frames.npy", mmap_mode="r", allow_pickle=False),
            np.load(track / "actions_native.npy", allow_pickle=False),
            np.load(track / "actions_libero.npy", allow_pickle=False),
            [],
        )
        prompt = (
            (reference / "instruction.txt").read_text(encoding="utf-8").rstrip("\n")
        )
        learned = NativeSimulator(
            backend,
            original.frames[:1].copy(),
            [prompt],
            [(task, reset)],
            cfg.comparison.reset_seed,
        )
        try:
            (replay,) = run_batched_trajectories(
                "cosmos_replay_libero", learned, None, steps, horizon, [original]
            )
        finally:
            backend.close_session(learned.slots)
        if not (
            np.array_equal(original.frames[0], replay.frames[0])
            and np.array_equal(original.native_actions, replay.native_actions)
            and np.array_equal(original.libero_actions, replay.libero_actions)
        ):
            raise RuntimeError("WM replay changed the source initial frame or actions")
        path = case_path(output, task, reset)
        path.mkdir(parents=True)
        metrics = save_trajectory(path, replay, fps, save_raw_frames=False)
        video = "libero_vs_wm_replay.mp4"
        save_video(
            path / video,
            paired_frames(
                original,
                replay,
                "LIBERO rollout",
                f"PACE replay | shift={cfg.dynamics.model_cfg.shift:g}",
            ),
            fps,
        )
        manifest = {
            **metadata,
            "task_id": task,
            "reset_id": reset,
            "instruction": prompt,
            "initial_image_sha256": hashlib.sha256(original.frames[0]).hexdigest(),
            "native_actions_sha256": hashlib.sha256(
                original.native_actions
            ).hexdigest(),
            "libero_actions_sha256": hashlib.sha256(
                original.libero_actions
            ).hexdigest(),
            "libero_settled_state_sha256": hashlib.sha256(
                (reference / "libero_settled_state.npy").read_bytes()
            ).hexdigest(),
            "wm_session_seed": learned.seeds[0],
            "wm_slot": learned.slots[0],
            "video": video,
            "replay": metrics,
        }
        (path / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def run(args):
    if args.replay_from is None:
        cfg = comparison_config(args)
    else:
        source = args.replay_from.resolve(strict=True)
        cfg = OmegaConf.load(source / "config.yaml")
        recording = json.loads((source / "summary.json").read_text())
        if recording.get("mode") != "libero_record":
            raise ValueError("Replay requires an output from --record-libero")
        checkpoint_weights = (args.checkpoint / WEIGHTS).resolve(strict=True)
        if Path(cfg.dynamics.model_cfg.sft_weights_path) != checkpoint_weights:
            raise ValueError("Use the same PACE checkpoint as the recording")
        cfg.dynamics.model_cfg.shift = args.wm_shift
        cfg.dynamics.model_cfg.num_inference_steps = WM_STEPS
    cases = comparison_cases(cfg.comparison)
    if args.replay_from is not None and recording["completed_cases"] != len(cases):
        raise ValueError("Replay requires a completed LIBERO recording")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, output / "config.yaml", resolve=True)
    metadata = {
        "backend": "native",
        "training_config": cfg.training_config,
        "policy_weights": cfg.rollout.model.sft_weights_path,
        "simulator_weights": cfg.dynamics.model_cfg.sft_weights_path,
        "policy_sampler": "Euler Flow ODE, steps=4, shift=1",
        "simulator_sampler": f"UniPC, steps={WM_STEPS}, shift={args.wm_shift:g}",
        "wm_shift": args.wm_shift,
    }
    if args.replay_from is not None:
        metadata.update(mode="wm_replay", replay_from=str(source))
        run_replays(cfg, cases, output, source, metadata)
    else:
        metadata["mode"] = "libero_record" if args.record_libero else "comparison"
        run_live(cfg, cases, output, metadata, args.batch_size, args.record_libero)
    summary = {**metadata, "completed_cases": len(cases), "steps": cfg.comparison.steps}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--training-config", type=Path)
    parser.add_argument(
        "--policy-weights",
        type=Path,
        help="Override the PACE initialization full_weights.pt.",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tasks", nargs="+", type=int)
    parser.add_argument("--resets", nargs="+", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--wm-shift", type=float, default=10.0, help="UniPC time shift."
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--record-libero", action="store_true", help="Record LIBERO once for replay."
    )
    modes.add_argument(
        "--replay-from",
        type=Path,
        help="Replay a --record-libero comparison directory.",
    )
    args = parser.parse_args()
    if not math.isfinite(args.wm_shift) or args.wm_shift <= 0:
        parser.error("--wm-shift must be finite and positive")
    if args.replay_from and any(
        value is not None
        for value in (
            args.tasks,
            args.resets,
            args.steps,
            args.seed,
            args.batch_size,
            args.training_config,
            args.policy_weights,
        )
    ):
        parser.error("--replay-from uses the recorded tasks, policy, steps, and seed")
    args.tasks = args.tasks if args.tasks is not None else list(range(10))
    args.resets = args.resets if args.resets is not None else [0]
    args.steps = args.steps if args.steps is not None else 240
    args.batch_size = args.batch_size if args.batch_size is not None else 1
    args.seed = args.seed if args.seed is not None else 1140
    if min(args.steps, args.batch_size) <= 0 or args.seed < 0:
        parser.error("Expected positive steps and batch size, and a nonnegative seed")
    run(args)


if __name__ == "__main__":
    main()
