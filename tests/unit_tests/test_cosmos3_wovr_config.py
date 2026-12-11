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

from pathlib import Path
from unittest.mock import Mock

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from rlinf.config import validate_cfg


@pytest.fixture
def wovr_recipe(monkeypatch):
    # Exercise the normal configuration entry without starting a Ray cluster.
    monkeypatch.setattr("rlinf.config.Cluster", Mock())
    placement = Mock()
    placement.return_value.get_world_size.return_value = 1
    monkeypatch.setattr("rlinf.config.HybridComponentPlacement", placement)
    directory = Path(__file__).resolve().parents[2] / "examples/embodiment/config"
    with initialize_config_dir(config_dir=str(directory), version_base="1.1"):

        def recipe(*overrides, config_name="cosmos3_wovr"):
            return compose(config_name=config_name, overrides=list(overrides))

        yield recipe


@pytest.mark.parametrize("shared", [True, False])
def test_embodied_config_routes_cosmos_weights(wovr_recipe, shared):
    overrides = [
        "actor.model.model_path=policy",
        "actor.model.native_config_path=policy.json",
        "actor.model.sft_weights_path=online.pt",
        "actor.model.wovr.lora_enabled=true",
    ]
    if not shared:
        overrides += [
            "cosmos.share_weights=false",
            "cosmos.simulator.model_path=dynamics",
        ]
    cfg = validate_cfg(wovr_recipe(*overrides))
    assert cfg.runner.task_type == "embodied"
    assert cfg.algorithm.adv_type == "grpo"
    assert cfg.algorithm.loss_type == "actor"
    assert cfg.actor.training_backend == "fsdp"
    assert cfg.actor.model.train_dit_backbone is True
    assert cfg.actor.model.train_action_input_projection is False
    assert cfg.actor.model.train_action_output_projection is False
    assert cfg.actor.model.train_action_modality_embedding is False
    assert cfg.actor.model.train_time_embedder is False
    assert cfg.env.train.backend == "cosmos3"
    assert cfg.env.train.share_weights is shared
    assert cfg.env.train.model_cfg.wovr.lora_enabled is shared
    assert cfg.rollout.model.model_path == "policy"
    assert cfg.env.train.model_cfg.model_path == ("policy" if shared else "dynamics")
    assert cfg.env.train.model_cfg.native_config_path == (
        "policy.json" if shared else None
    )
    assert cfg.env.train.model_cfg.sft_weights_path == ("online.pt" if shared else None)
    assert cfg.env.train.model_cfg.raw_action_dim == cfg.actor.model.action_dim == 10


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (["cosmos.share_weights=false"], "require cosmos.simulator.model_path"),
        (["cosmos.simulator.model_path=other"], "Shared weights"),
        (
            [
                "weight_syncer=patch_syncer",
                "actor.model.wovr.lora_enabled=false",
                "weight_syncer.patch.init_sync.enabled=false",
            ],
            "initial patch sync",
        ),
    ],
)
def test_invalid_weight_routing_fails_before_workers_start(
    wovr_recipe, overrides, message
):
    with pytest.raises(ValueError, match=message):
        validate_cfg(wovr_recipe(*overrides))


def test_native_libero_grpo_recipe(wovr_recipe):
    cfg = validate_cfg(
        wovr_recipe(
            "actor.model.model_path=policy",
            "env.train.action_stats_path=stats.json",
            "runner.val_check_interval=1",
            "actor.model.wovr.lora_enabled=false",
            "actor.model.train_action_output_projection=true",
            "actor.model.rollout_batch_size=3",
            config_name="libero_spatial_grpo_cosmos3",
        )
    )
    assert cfg.actor.model.wovr.enabled and cfg.actor.model.action_dim == 10
    assert not cfg.actor.model.wovr.lora_enabled
    assert cfg.actor.model.train_dit_backbone is True
    assert cfg.actor.model.train_action_output_projection is True
    assert cfg.rollout.model.model_path == "policy"
    assert OmegaConf.merge(cfg.actor.model, cfg.rollout.model).rollout_batch_size == 3
    assert cfg.algorithm.adv_type == "grpo"
    assert cfg.env.train.use_fixed_reset_state_ids
    assert cfg.env.train.group_size == cfg.algorithm.group_size > 1
    assert not cfg.env.train.ignore_terminations
    assert cfg.env.eval.is_eval and cfg.env.eval.group_size == 1
    assert "cosmos" not in cfg and not cfg.reward.use_reward_model
    for env in (cfg.env.train, cfg.env.eval):
        assert env.env_type == "libero" and env.task_suite_name == "libero_spatial"
        assert env.action_stats_path == "stats.json"
        assert "model_cfg" not in env and "share_weights" not in env
    cfg.env.train.task_suite_name = "libero_goal"
    assert cfg.env.eval.task_suite_name == "libero_goal"


def test_third_person_wovr_routes_single_view_and_physics_eval(wovr_recipe):
    cfg = validate_cfg(
        wovr_recipe(
            "actor.model.sft_weights_path=online.pt",
            "env.eval.action_stats_path=stats.json",
            "runner.val_check_interval=1",
            config_name="cosmos3_wovr_edge_third",
        )
    )
    assert cfg.actor.model.camera_mode == cfg.env.train.model_cfg.camera_mode == "image"
    assert cfg.actor.model.eval_flow_ode and cfg.actor.model.noise_std == 0.3
    assert cfg.env.train.model_cfg.sft_weights_path == "online.pt"
    assert cfg.env.train.image_size == [256, 256]
    assert (
        cfg.env.train.enable_kir and cfg.env.train.reward_model.camera_view == "canvas"
    )
    assert (
        cfg.env.eval.env_type == "libero"
        and cfg.env.eval.action_stats_path == "stats.json"
    )
    assert cfg.env.eval.use_ordered_reset_state_ids


def test_third_person_wovr_rollout_uses_separate_sampler_settings(wovr_recipe):
    cfg = validate_cfg(wovr_recipe(config_name="cosmos3_wovr_edge_third_rollout"))
    policy = cfg.rollout.model
    dynamics = cfg.env.eval.model_cfg
    assert cfg.runner.only_eval and cfg.env.eval.backend == "cosmos3"
    assert (policy.num_inference_steps, policy.shift, policy.eval_flow_ode) == (
        4,
        1,
        True,
    )
    assert (dynamics.num_inference_steps, dynamics.shift) == (30, 10)
    assert dynamics.sft_weights_path == policy.sft_weights_path
    assert cfg.env.eval.video_cfg.save_video and cfg.env.eval.video_cfg.fps == 20


def test_pace_recipe_assigns_exact_base_dataset_budget(wovr_recipe, tmp_path):
    from collections import Counter

    from toolkits.cosmos3.pace_worker import pace_trials, prepare_pace_evaluation

    cfg = wovr_recipe(
        f"runner.logger.log_path={tmp_path.as_posix()}",
        config_name="cosmos3_wovr_edge_third_pace",
    )
    prepare_pace_evaluation(cfg)
    plan = pace_trials(cfg.env.eval.pace)
    assert cfg.env.eval.total_num_envs == 384
    assert cfg.rollout.model.rollout_batch_size == 48
    assert cfg.env.eval.rollout_epoch == 4
    assert len(plan) == len(set(plan)) == 1500
    assert Counter(task for task, _, _ in plan) == dict.fromkeys(range(10), 150)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("actor.model.action_dim=7", "10D policy actions"),
        ("env.train.action_stats_path=null", "env.train.action_stats_path"),
        (
            "actor.model.wovr.lora_enabled=invalid",
            "wovr.lora_enabled must be a boolean",
        ),
    ],
)
def test_invalid_native_libero_config(wovr_recipe, override, message):
    with pytest.raises(ValueError, match=message):
        validate_cfg(wovr_recipe(override, config_name="libero_spatial_grpo_cosmos3"))


@pytest.mark.parametrize(
    "override",
    [
        "runner.resume_dir=/run/checkpoints/global_step_3",
        "actor.model.wovr.lora_enabled=true",
    ],
)
def test_native_libero_rollout_starts_from_the_full_actor(wovr_recipe, override):
    cfg = validate_cfg(
        wovr_recipe(
            override,
            "weight_syncer=patch_syncer",
            "weight_syncer.patch.init_sync.enabled=false",
            "weight_syncer.patch.init_sync.prefixes=[value_head]",
            config_name="libero_spatial_grpo_cosmos3",
        )
    )
    assert cfg.weight_syncer.patch.init_sync.enabled
    assert cfg.weight_syncer.patch.init_sync.prefixes is None


def test_cosmos_simulator_batch_knobs_override_policy_independently(wovr_recipe):
    default_cfg = validate_cfg(wovr_recipe("actor.model.rollout_batch_size=4"))
    assert default_cfg.actor.model.rollout_batch_size == 4
    assert default_cfg.env.train.model_cfg.rollout_batch_size == 4
    assert default_cfg.env.train.model_cfg.get("decode_batch_size") is None

    overridden = validate_cfg(
        wovr_recipe(
            "actor.model.rollout_batch_size=4",
            "cosmos.simulator.rollout_batch_size=8",
            "cosmos.simulator.decode_batch_size=2",
        )
    )
    assert overridden.actor.model.rollout_batch_size == 4
    assert overridden.env.train.model_cfg.rollout_batch_size == 8
    assert overridden.env.train.model_cfg.decode_batch_size == 2
