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

"""Evaluate an RLinf Cosmos3 Edge SFT snapshot on LIBERO Spatial reset states.

Use the SFT checkout and SDK for the native sampler, or the GRPO checkout and
SDK with --grpo-config. Run one process per GPU with distinct shard outputs.
"""

import argparse
import json
import os
import time
import typing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from omegaconf import OmegaConf


def load_policy(
    checkpoint: Path,
    saved_config: Path,
    grpo_config: Path | None = None,
    *,
    flow_ode: bool = False,
):
    """Restore the online SFT network under the selected inference sampler."""
    saved = OmegaConf.load(saved_config)
    sft_model = saved.actor.model
    weights_path = checkpoint / "actor/model_state_dict/full_weights.pt"
    pace = saved.data.get("data_type") == "pace"
    variant = sft_model.get("model_variant")
    if sft_model.model_type != "cosmos3" or (
        variant != "edge" and not (pace and variant is None)
    ):
        raise ValueError("Expected a Cosmos3 Edge SFT training configuration")
    camera_mode = (
        sft_model.get("camera_mode") if pace else saved.data.get("camera_mode")
    )
    if camera_mode != "image":
        raise ValueError("Expected third-person-only SFT camera mode")
    if pace and grpo_config is None:
        raise ValueError(
            "PACE SFT evaluation requires the native WoVR sampler (--grpo-config)"
        )

    if grpo_config is not None:
        from rlinf.models.embodiment.cosmos3.wovr_policy import Cosmos3WoVRPolicy

        grpo = OmegaConf.load(grpo_config)
        cfg = grpo.actor.model
        cfg.wovr.lora_enabled = False
        cfg.sft_weights_path = str(weights_path)
        cfg.camera_mode = camera_mode
        cfg.policy_seed = int(grpo.actor.seed)
        if pace:
            from rlinf.data.datasets.cosmos3.lerobot_v3_writer import action_stats_file

            cfg.model_path = sft_model.model_path
            cfg.native_config_path = sft_model.get("native_config_path")
            cfg.image_size = sft_model.image_size
            cfg.action_stats_path = str(
                action_stats_file(saved.data.pace.action_stats_path)
            )
            cfg.action_normalization = "quantile_rot"
        else:
            cfg.image_size = [256, 256]
            cfg.action_stats_path = sft_model.action_stats_path
            cfg.action_normalization = sft_model.action_normalization
        policy = Cosmos3WoVRPolicy.from_pretrained(cfg).eval().requires_grad_(False)
        sampler = "Euler (Flow ODE)" if flow_ode else "Euler"
        noise_std = 0.0 if flow_ode else policy.noise_std
        print(
            f"GRPO sampler: {sampler}, steps={policy.num_inference_steps}, "
            f"shift={policy.shift}, guidance={policy.guidance_scale}, "
            f"noise_std={noise_std}, rollout_batch_size={policy.rollout_batch_size}",
            flush=True,
        )
        return policy, cfg

    if not hasattr(typing, "override"):
        from typing_extensions import override

        # The native SDK imports typing.override; the training runtime uses 3.11.
        typing.override = override

    from cosmos_framework.inference.args import ModelMode

    from rlinf.models import get_model
    from rlinf.models.embodiment.cosmos3 import load_online_sft_weights

    if not hasattr(ModelMode, "POLICY"):
        # RLinf still requests "policy", which the SDK sequence planner accepts.
        ModelMode.POLICY = SimpleNamespace(value="policy")

    cfg = sft_model
    cfg.camera_mode = camera_mode
    cfg.load_to_device = False
    cfg.ema_enabled = False
    policy = get_model(cfg)
    load_online_sft_weights(policy.omni.net, weights_path)
    policy.eval().requires_grad_(False)
    policy.prepare_for_inference(torch.device("cuda", 0))
    return policy, cfg


def grpo_actions(policy, model_cfg, camera_obs, trials, step, *, flow_ode=False):
    """Use the SFT checkpoint's single-view prompt for WAM sampling."""
    images = camera_obs["main_images"].cpu().numpy()
    prompts = camera_obs["task_descriptions"]
    seeds = [
        int(
            np.random.SeedSequence(
                [model_cfg.policy_seed, task, trial, step]
            ).generate_state(1)[0]
        )
        % (2**31)
        for task, trial, _ in trials
    ]
    outputs = []
    for start in range(0, len(seeds), policy.rollout_batch_size):
        rows = slice(start, start + policy.rollout_batch_size)
        if flow_ode:
            actions = policy.sample_flow_ode(images[rows], prompts[rows], seeds[rows])
        else:
            # The selected step determines which logprob the sampler records.
            selected = [0] * len(seeds[rows])
            actions = policy._sample_transitions(
                images[rows], prompts[rows], seeds[rows], selected
            )["actions"]
        outputs.append(actions[:, : policy.num_action_chunks])
    return torch.cat(outputs)


def evaluate_batch(
    env,
    policy,
    model_cfg,
    pairs,
    horizon,
    *,
    grpo=False,
    flow_ode=False,
    video_paths=None,
    video_fps=20,
):
    """Run fixed task/reset pairs and record each trial's first task success."""
    from rlinf.envs.action_utils import prepare_actions

    # This evaluator supplies explicit resets even on the first batch.
    env.is_start = False
    obs, _ = env.reset(
        reset_state_ids=np.array([pair[2] for pair in pairs], dtype=np.int64)
    )
    if list(zip(env.task_ids, env.trial_ids, strict=True)) != [
        (task, trial) for task, trial, _ in pairs
    ]:
        raise RuntimeError("LIBERO reset IDs differ from the planned evaluation trials")
    successes = np.zeros(len(pairs), dtype=np.int64)
    frames = None
    if video_paths is not None:
        frames = [[image.numpy().copy()] for image in obs["main_images"]]
    chunks = model_cfg.num_action_chunks
    for start in range(0, horizon, chunks):
        active = np.flatnonzero(successes == 0)
        if not len(active):
            break
        camera_obs = {
            "main_images": obs["main_images"][active],
            "task_descriptions": [obs["task_descriptions"][i] for i in active],
        }
        if grpo:
            prediction = grpo_actions(
                policy,
                model_cfg,
                camera_obs,
                [pairs[index] for index in active],
                start,
                flow_ode=flow_ode,
            )
        else:
            prediction, _ = policy.predict_action_batch(camera_obs, mode="eval")
        if (
            prediction.shape != (len(active), chunks, model_cfg.action_dim)
            or not torch.isfinite(prediction).all()
        ):
            raise ValueError("Expected finite LIBERO policy actions")
        controls = prepare_actions(
            prediction,
            env_type="libero",
            model_type="cosmos3",
            num_action_chunks=chunks,
            action_dim=model_cfg.action_dim,
            env_cfg=env.cfg,
        )
        actions = np.zeros((len(pairs), chunks, 7), dtype=np.float32)
        actions[active] = controls
        observations, _, terminated, _, _ = env.chunk_step(actions)
        terminated = terminated.numpy()
        newly_succeeded = (successes == 0) & terminated.any(axis=1)
        successes[newly_succeeded] = (
            start + 1 + terminated[newly_succeeded].argmax(axis=1)
        )
        if frames is not None:
            for slot in active:
                last = successes[slot] - start if newly_succeeded[slot] else chunks
                frames[slot].extend(
                    item["main_images"][slot].numpy().copy()
                    for item in observations[:last]
                )
        obs = observations[-1]
        if grpo and (start + chunks) % (5 * chunks) == 0:
            print(
                f"task={pairs[0][0]} trials={pairs[0][1]}..{pairs[-1][1]} "
                f"step={start + chunks}/{horizon} "
                f"successes={np.count_nonzero(successes)}/{len(pairs)}",
                flush=True,
            )
    if frames is not None:
        from rlinf.models.embodiment.cosmos3.closed_loop_io import save_video

        for path, images in zip(video_paths, frames, strict=True):
            path.parent.mkdir(parents=True, exist_ok=True)
            save_video(path, np.stack(images), video_fps)
    return successes.tolist()


def evaluate(args):
    from libero.libero import benchmark

    import rlinf
    from rlinf.envs.sim.libero.libero_env import LiberoEnv

    suite = benchmark.get_benchmark_dict()["libero_spatial"](task_order_index=0)
    cfg_path = (
        Path(rlinf.__file__).resolve().parent.parent
        / "examples/embodiment/config/env/libero_spatial.yaml"
    )
    cfg = OmegaConf.load(cfg_path)
    cfg.update(
        {
            "is_eval": True,
            "auto_reset": False,
            "ignore_terminations": False,
            "seed": args.seed,
            "max_episode_steps": args.horizon,
            "skip_intermediate_renders": args.video_dir is None,
        }
    )
    cfg.video_cfg.save_video = False
    groups = []
    offset = 0
    for task in range(suite.get_num_tasks()):
        count = len(suite.get_task_init_states(task))
        if args.tasks is not None and task not in args.tasks:
            offset += count
            continue
        trials = range(count if args.trials_per_task is None else args.trials_per_task)
        if len(trials) > count:
            raise ValueError(f"LIBERO task {task} provides only {count} reset states")
        for start in range(0, len(trials), args.batch_size):
            groups.append(
                [
                    (task, trial, offset + trial)
                    for trial in trials[start : start + args.batch_size]
                ]
            )
        offset += count
    groups = groups[args.rank :: args.shards]
    if not groups:
        raise ValueError("Evaluation shard has no trials")
    model, model_cfg = load_policy(
        args.checkpoint, args.training_config, args.grpo_config, flow_ode=args.flow_ode
    )
    if args.grpo_config:
        cfg.action_stats_path = model_cfg.action_stats_path
        cfg.action_normalization = model_cfg.action_normalization
    if args.horizon % model_cfg.num_action_chunks:
        raise ValueError("Evaluation horizon must be divisible by the action chunk")
    env = None
    try:
        with args.output.open("x", encoding="utf-8") as output:
            for pairs in groups:
                started = time.monotonic()
                if env is None or len(pairs) != env.num_envs:
                    if env is not None:
                        env.env.close()
                    cfg.total_num_envs = len(pairs)
                    env = LiberoEnv(cfg, len(pairs), 0, 1, None)
                video_paths = None
                if args.video_dir is not None:
                    video_paths = [
                        args.video_dir / f"task-{task:02d}" / f"trial-{trial:03d}.mp4"
                        for task, trial, _ in pairs
                    ]
                successes = evaluate_batch(
                    env,
                    model,
                    model_cfg,
                    pairs,
                    args.horizon,
                    grpo=args.grpo_config is not None,
                    flow_ode=args.flow_ode,
                    video_paths=video_paths,
                    video_fps=args.video_fps,
                )
                for i, ((task, trial, _), step) in enumerate(
                    zip(pairs, successes, strict=True)
                ):
                    row = {
                        "task": task,
                        "trial": trial,
                        "instruction": suite.get_task(task).language,
                        "success": step > 0,
                        "success_step": step or None,
                    }
                    if video_paths is not None:
                        row["video"] = os.path.relpath(
                            video_paths[i], args.output.parent
                        )
                    output.write(json.dumps(row) + "\n")
                output.flush()
                print(
                    f"task={pairs[0][0]} trials={pairs[0][1]}..{pairs[-1][1]} "
                    f"success={sum(step > 0 for step in successes)}/{len(pairs)} "
                    f"seconds={time.monotonic() - started:.1f}",
                    flush=True,
                )
    finally:
        if env is not None:
            env.env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--training-config", required=True, type=Path)
    parser.add_argument(
        "--grpo-config", type=Path, help="Use this GRPO rollout sampler."
    )
    parser.add_argument(
        "--flow-ode",
        action="store_true",
        help="Integrate the GRPO flow with Euler and only the initial sampling noise.",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", default=0, type=int, help="LIBERO environment seed")
    parser.add_argument("--horizon", default=480, type=int)
    parser.add_argument("--batch-size", default=6, type=int)
    parser.add_argument("--trials-per-task", type=int)
    parser.add_argument("--tasks", type=int, nargs="+", choices=range(10))
    parser.add_argument("--video-dir", type=Path)
    parser.add_argument("--video-fps", type=int, default=20)
    parser.add_argument("--rank", default=0, type=int)
    parser.add_argument("--shards", default=1, type=int)
    args = parser.parse_args()
    if (
        not 0 <= args.rank < args.shards
        or min(args.batch_size, args.horizon, args.video_fps) <= 0
    ):
        parser.error(
            "Expected positive batch size, horizon and FPS, and a valid shard rank"
        )
    if args.trials_per_task is not None and args.trials_per_task <= 0:
        parser.error("--trials-per-task must be positive")
    if args.flow_ode and args.grpo_config is None:
        parser.error("--flow-ode requires --grpo-config")
    evaluate(args)


if __name__ == "__main__":
    main()
