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

"""WoVR rollout, replay, and native Cosmos attention checks."""

import contextlib
import copy
import json
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from rlinf.models.embodiment.cosmos3.wovr_policy import (
    Cosmos3WoVRPolicy,
    _configure_wovr_lora,
)


class TinyOmni(nn.Module):
    """Implement the external Cosmos velocity interface with a trainable network."""

    def __init__(self):
        super().__init__()
        self.net = nn.Linear(10, 10)
        with torch.no_grad():
            self.net.weight.copy_(torch.eye(10) * 0.1)
            self.net.bias.zero_()
        self.config = SimpleNamespace(
            max_action_dim=12,
            action_gen=True,
            video_temporal_causal=False,
            rectified_flow_inference_config=SimpleNamespace(num_train_timesteps=1000),
        )
        self.input_video_key = "video"
        self.input_caption_key = "ai_caption"
        self.batches = []
        self.velocity_batch_sizes = []
        self.prompt_ids = {}

    def _prepare_inference_data(self, data_batch, seed, has_negative_prompt):
        self.batches.append(data_batch)
        assert not has_negative_prompt
        plans = data_batch["sequence_plan"]
        assert (
            data_batch["mode"] == [plan.mode for plan in plans] == ["wam"] * len(seed)
        )
        assert data_batch["image_size"].shape == (len(seed), 4)
        actions = [action for [action] in data_batch["action"]]
        initial, clean, masks = [], [], []
        vision_mask = torch.tensor([1.0, 0.0, 1.0, 0.0])
        for [video], action, plan, row_seed in zip(
            data_batch["video"], actions, plans, seed, strict=True
        ):
            assert plan.video_length == video.shape[1] == action.shape[0] + 1
            assert plan.action_length == action.shape[0]
            # Two channels, each with a conditioned observation and a future latent.
            vision = torch.tensor([video[:, 0].float().mean(), 0.0, 0.25, 0.0])
            generator = torch.Generator().manual_seed(row_seed)
            initial_vision = vision + (1 - vision_mask) * torch.randn(
                4, generator=generator
            )
            initial_action = torch.randn(action.shape, generator=generator)
            initial_action[:, 10:] = 0
            initial.append(torch.cat([initial_vision, initial_action.flatten()]))
            clean.append(torch.cat([vision, torch.zeros(action.numel())]))
            masks.append(torch.cat([vision_mask, torch.zeros(action.numel())]))
        return (
            plans,
            SimpleNamespace(x0_tokens_action=actions),
            [
                [self.prompt_ids.setdefault(prompt, len(self.prompt_ids) + 1)]
                for prompt in data_batch["prompt"]
            ],
            [[0] for _ in seed],
            initial,
            clean,
            masks,
            True,
        )

    def _get_velocity(
        self,
        *,
        net,
        noise_x,
        timestep,
        text_tokens,
        sequence_plans,
        gen_data_clean,
        has_noisy_actions,
    ):
        assert has_noisy_actions
        batch_size = len(noise_x)
        assert timestep.numel() == batch_size
        assert [plan.mode for plan in sequence_plans] == ["wam"] * batch_size
        self.velocity_batch_sizes.append(batch_size)
        state = torch.stack(noise_x)
        visions = state[:, :4].reshape(batch_size, 2, 2)
        actions = state[:, 4:].reshape_as(torch.stack(gen_data_clean.x0_tokens_action))
        assert torch.count_nonzero(actions[:, :, 10:]) == 0
        native_actions = actions[:, :, :10]
        predictions = net(native_actions.to(net.weight.dtype))
        velocities = []
        for prediction, vision, action, tokens in zip(
            predictions, visions, native_actions, text_tokens, strict=True
        ):
            velocity = prediction + vision[:, 1].mean() * 0.3 + tokens[0] * 0.03
            padded = torch.nn.functional.pad(velocity, (0, 2))
            video_velocity = torch.zeros_like(vision)
            video_velocity[:, 1] = vision[:, 1] + action.mean()
            velocities.append(torch.cat([video_velocity.flatten(), padded.flatten()]))
        return velocities

    def generate_samples_from_batch(self, batch, **kwargs):
        self.batches.append(batch)
        batch_size = len(batch["video"])
        assert batch["mode"] == ["forward_dynamics"] * batch_size
        assert isinstance(kwargs["shift"], float)
        assert len(kwargs["seed"]) == batch_size
        videos = []
        for [video], [action] in zip(batch["video"], batch["action"], strict=True):
            frame = video.float() / 127.5 - 1
            frame = frame + action.mean() * 0.01 + self.net.bias[0] * 5
            videos.append(frame)
        return {"vision": videos}

    def decode(self, latent):
        if hasattr(self, "decode_batch_sizes"):
            self.decode_batch_sizes.append(latent.shape[0])
        return latent


class PackedOmni(TinyOmni):
    """Single-layer SDK double with separate text and generation streams."""

    projections = (
        "q_proj_moe_gen",
        "k_proj_moe_gen",
        "v_proj_moe_gen",
        "o_proj_moe_gen",
    )

    def __init__(self):
        super().__init__()
        attention = nn.Module()
        attention.k_proj = nn.Linear(1, 1)
        attention.v_proj = nn.Linear(1, 1)
        attention.k_norm_und_for_gen = nn.Linear(1, 1, bias=False)
        for name in self.projections:
            projection = nn.Linear(1, 1, bias=False)
            nn.init.ones_(projection.weight)
            setattr(attention, name, projection)
        attention.dispatch_attention_fn = self.dispatch
        layer = nn.Module()
        layer.self_attn = attention.requires_grad_(False)
        language = self.net.language_model = nn.Module()
        language.model = nn.Module()
        language.model.layers = nn.ModuleList([layer])
        self.tokenizer_vision_gen = nn.Linear(1, 1, bias=False).requires_grad_(False)
        self.tokenizer_vision_gen.temporal_compression_factor = 4
        self.config.joint_attn_implementation = "two_way"
        self.parallel_dims = None
        self.encodes = self.prefixes = 0

    def _encode_vision_item(self, state, *, num_views):
        assert num_views == 1
        self.encodes += 1
        value = state.float().mean().to(self.tokenizer_vision_gen.weight)
        return self.tokenizer_vision_gen(value.reshape(1, 1)).float()

    def _prepare_inference_data(self, data_batch, seed, has_negative_prompt):
        prepared = list(
            super()._prepare_inference_data(data_batch, seed, has_negative_prompt)
        )
        latents = [
            self._encode_vision_item(video, num_views=1)
            for [video] in data_batch["video"]
        ]
        prepared[1].x0_tokens_vision = latents
        prepared[1].batch_size = len(seed)
        prepared[1].is_image_batch = False
        prepared[1].num_vision_items_per_sample = None
        for state, latent in zip(prepared[4], latents, strict=True):
            state[0] = latent.item()
        prepared[2] = [list(prompt.encode()) for prompt in data_batch["prompt"]]
        return prepared

    def _can_reuse_inference_text_kv(self, plans, clean, **kwargs):
        return len(plans) == 1

    def _can_reuse_inference_pack_templates(self, plans, clean):
        return True

    @staticmethod
    def dispatch(query, key, value, mask, *, packed_key_states_normalized=None):
        keys = (
            key
            if packed_key_states_normalized is None
            else packed_key_states_normalized
        )
        lengths = query["lengths"]
        output = torch.cat(
            [
                (row @ key_row.T).softmax(-1) @ value_row
                for row, key_row, value_row in zip(
                    query["full_only_seq"].split(1),
                    keys["causal_seq"].split(lengths),
                    value["causal_seq"].split(lengths),
                    strict=True,
                )
            ]
        )
        return dict(query, full_only_seq=output), None

    def _get_velocity(self, *, text_tokens, memory=None, **kwargs):
        attention = self.net.language_model.model.layers[0].self_attn
        tokens = (
            torch.tensor(
                [token for row in text_tokens for token in row],
                dtype=self.net.weight.dtype,
            ).reshape(-1, 1)
            / 128
        )
        gen = self.net.bias[:1].expand(len(text_tokens), 1) + 1
        for name in self.projections:
            gen = getattr(attention, name)(gen)
        if getattr(memory, "kv", None) is not None:
            keys, values = memory.kv
            normalized = keys
        elif memory is not None and memory.is_gen_only():
            keys = values = tokens[:0]
            normalized = keys
        else:
            self.prefixes += 1
            keys, values = attention.k_proj(tokens), attention.v_proj(tokens)
            normalized = attention.k_norm_und_for_gen(keys)
            if memory is not None:
                memory.write_for_layer(0, (None, None, normalized[None], values[None]))
        pack = {
            "causal_seq": keys,
            "full_only_seq": gen,
            "_num_causal_tokens": len(tokens),
            "lengths": [len(row) for row in text_tokens],
        }
        output, _ = attention.dispatch_attention_fn(
            pack,
            pack,
            dict(pack, causal_seq=values),
            None,
            packed_key_states_normalized=dict(pack, causal_seq=normalized),
        )
        if not kwargs["has_noisy_actions"]:
            return [output["full_only_seq"]]
        velocities = super()._get_velocity(text_tokens=text_tokens, **kwargs)
        for velocity, row in zip(velocities, output["full_only_seq"], strict=True):
            velocity[4] += row.squeeze()
        return velocities

    def generate_samples_from_batch(self, batch, **kwargs):
        videos = super().generate_samples_from_batch(batch, **kwargs)["vision"]

        class BranchMemory:
            kv = None

            def is_gen_only(self):
                return self.kv is not None

            def write_for_layer(self, index, stored):
                self.kv = (stored[2][0], stored[3][0])

        memory = BranchMemory() if len(videos) == 1 else None
        for _ in range(2):
            (velocities,) = self._get_velocity(
                text_tokens=[list(prompt.encode()) for prompt in batch["prompt"]],
                gen_data_clean=SimpleNamespace(
                    x0_tokens_vision=videos,
                    is_image_batch=False,
                    batch_size=len(videos),
                    num_vision_items_per_sample=None,
                ),
                sequence_plans=batch["sequence_plan"],
                has_noisy_actions=False,
                memory=memory,
            )
            videos = [
                video + velocity.item()
                for video, velocity in zip(videos, velocities, strict=True)
            ]
        return {"vision": videos}


@pytest.fixture
def native_sdk(monkeypatch):
    """Supply only the external SDK data builders used by the adapter."""
    prefix = "cosmos_framework.data.generator.action.utils"
    attention = ModuleType("cosmos_framework.model.generator.mot.attention")
    attention.dispatch_attention = PackedOmni.dispatch
    monkeypatch.setitem(sys.modules, attention.__name__, attention)
    modules = {
        "action_processing": {
            "ActionProcessingRecord": lambda **kwargs: SimpleNamespace(**kwargs),
            "make_batched_action_processing_fields": lambda record, size: {
                "raw_action_dim": [torch.tensor(record.raw_action_dim)] * size
            },
            "pad_action_to_max_dim": lambda action, width: torch.nn.functional.pad(
                action, (0, width - action.shape[-1])
            ),
        },
        "domain_utils": {"get_domain_id": lambda name: 5},
        "transforms": {
            "build_sequence_plan_from_mode": lambda **kwargs: SimpleNamespace(
                **kwargs,
                condition_frame_indexes_vision=[0],
                condition_frame_indexes_action=[],
                action_start_frame_offset=0,
            )
        },
    }

    class Formatter:
        caption_key = "ai_caption"

        def __call__(self, value):
            assert value["video_num_frames"] == value["video"].shape[1]
            return value

    modules["json_formatter"] = {"ActionPromptJsonFormatter": Formatter}
    for name, attributes in modules.items():
        module = ModuleType(f"{prefix}.{name}")
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, module.__name__, module)


@pytest.fixture
def policy(native_sdk):
    return Cosmos3WoVRPolicy(
        TinyOmni(), num_action_chunks=4, num_inference_steps=3, noise_std=0.2
    )


@pytest.fixture
def prefix_policy(native_sdk):
    omni = TinyOmni()
    omni.tokenizer_vision_gen = SimpleNamespace(temporal_compression_factor=4)
    return Cosmos3WoVRPolicy(
        omni, action_horizon=16, num_action_chunks=5, num_inference_steps=3
    )


@pytest.fixture
def image():
    return np.full((16, 32, 3), 120, dtype=np.uint8)


def observations(image, batch_size=2):
    return {
        "main_images": torch.from_numpy(np.stack([image] * batch_size)),
        "wrist_images": None,
        "task_descriptions": ["move the cube \u7ea2\u8272"] * batch_size,
    }


@pytest.fixture
def distinct_observations(image):
    obs = observations(image, batch_size=5)
    for row, frame in enumerate(obs["main_images"]):
        frame.fill_(row * 10)
        obs["task_descriptions"][row] = f"move object {row}"
    return obs


def test_rollout_tensor_records_replay_with_live_gradients(policy, image):
    from rlinf.models.embodiment.base_policy import BasePolicy
    from rlinf.models.embodiment.cosmos3.closed_loop_io import augment_prompt

    assert isinstance(policy, BasePolicy)
    obs = observations(image)
    actions, result = policy.predict_action_batch(obs)
    inputs = result["forward_inputs"]
    assert actions.shape == (2, 4, 10)
    assert result["prev_logprobs"].shape == (2, 4, 10)
    assert result["prev_values"] is None
    assert all(isinstance(value, torch.Tensor) for value in inputs.values())
    assert all(not value.requires_grad for value in inputs.values())
    assert not policy.training
    torch.testing.assert_close(inputs["action"], actions.flatten(1))
    output = policy(forward_inputs=inputs, compute_entropy=True)
    torch.testing.assert_close(output["logprobs"], result["prev_logprobs"])
    assert output["entropy"].shape == (2, 4, 10)
    assert torch.isfinite(output["entropy"]).all()
    (-output["logprobs"].mean()).backward()
    assert policy.omni.net.weight.grad.abs().sum() > 0
    assert torch.isfinite(policy.omni.net.weight.grad).all()
    assert policy.omni.batches[-1]["prompt"] == [
        augment_prompt(task) for task in obs["task_descriptions"]
    ]
    obs["main_images"].fill_(255)
    assert torch.all(inputs["image"] == 120)


@pytest.mark.parametrize("train_edge_norm", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_frozen_cache_replay_is_bitwise_identical(
    native_sdk, image, train_edge_norm, dtype
):
    torch.manual_seed(47)
    omni = PackedOmni().to(dtype)
    omni.net.language_model.model.layers[0].self_attn.k_norm_und_for_gen.requires_grad_(
        train_edge_norm
    )
    original = copy.deepcopy(omni)
    original._can_reuse_inference_text_kv = None
    reference, cached = [
        Cosmos3WoVRPolicy(
            model, num_action_chunks=4, num_inference_steps=30, noise_std=0.2
        )
        for model in (original, omni)
    ]
    obs = observations(image)
    obs["main_images"][1].fill_(75)
    torch.manual_seed(12)
    actions, expected = reference.predict_action_batch(obs)
    torch.manual_seed(12)
    actual_actions, actual = cached.predict_action_batch(obs)

    def bits(tensor):
        return tensor.contiguous().view(torch.uint8)

    assert torch.equal(bits(actual_actions), bits(actions))
    assert torch.equal(bits(actual["prev_logprobs"]), bits(expected["prev_logprobs"]))
    for name in ("state_before", "state_after", "seed"):
        assert torch.equal(
            bits(actual["forward_inputs"][name]), bits(expected["forward_inputs"][name])
        )
    assert omni.prefixes == 2
    assert original.prefixes == 120
    legacy = dict(expected["forward_inputs"])
    del legacy["vision_latent"]
    for _ in range(2):
        ref_scores = reference(forward_inputs=legacy)["logprobs"]
        scores = cached(forward_inputs=actual["forward_inputs"])["logprobs"]
        assert torch.equal(bits(ref_scores), bits(scores))
        for model, result in ((reference, ref_scores), (cached, scores)):
            model.zero_grad(set_to_none=True)
            result.sum().backward()
        for base, opt in zip(original.parameters(), omni.parameters(), strict=True):
            if base.grad is None:
                assert opt.grad is None
            else:
                assert torch.equal(bits(opt.grad), bits(base.grad))
    assert omni.encodes == 2 and original.encodes == 6
    assert omni.prefixes == (6 if train_edge_norm else 4)
    if train_edge_norm:
        assert (
            omni.net.language_model.model.layers[0]
            .self_attn.k_norm_und_for_gen.weight.grad.abs()
            .sum()
            > 0
        )


@pytest.mark.skipif(
    torch.version.cuda is None or not torch.cuda.is_available(),
    reason="Cosmos attention needs NVIDIA CUDA",
)
@pytest.mark.parametrize("layout", ["singleton", "duplicate", "heterogeneous"])
@pytest.mark.parametrize(
    "training", ["inference", "generation", "train_edge_norm", "lora"]
)
def test_native_edge_two_way_prefix(training, layout):
    pytest.importorskip("cosmos_framework")
    from cosmos_framework.model.generator.mot.attention import build_packed_sequence
    from cosmos_framework.model.generator.mot.unified_mot import (
        Nemotron3DenseVLMoTConfig,
        Nemotron3DenseVLTextForCausalLM,
    )
    from cosmos_framework.model.generator.omni_mot_model import OmniMoTModel
    from cosmos_framework.model.generator.utils.data_and_condition import (
        GenerationDataClean,
    )

    config = Nemotron3DenseVLMoTConfig(
        {
            "vocab_size": 32,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 64,
        },
        qk_norm_for_text=False,
    )
    config.use_und_k_norm_for_gen = True
    torch.manual_seed(37)
    model = Nemotron3DenseVLTextForCausalLM(config).to("cuda", torch.bfloat16).eval()
    grad_enabled = training != "inference"
    for name, param in model.named_parameters():
        param.requires_grad_(
            "moe_gen" in name
            or (
                training in ("inference", "train_edge_norm")
                and "k_norm_und_for_gen" in name
            )
        )
    if training == "lora":
        net = nn.Module()
        net.language_model = model
        _configure_wovr_lora(net, {"lora_rank": 4, "lora_alpha": 8})
        with torch.no_grad():
            for name, param in model.named_parameters():
                assert param.requires_grad == ("moe_gen.lora_" in name)
                if "lora_B" in name:
                    param.normal_(std=0.02)
    lengths = [(7, 11), (4, 13)] if layout == "heterogeneous" else [(7, 11)]
    text = [
        torch.randn(size, 128, device="cuda", dtype=torch.bfloat16)
        for size, _ in lengths
    ]
    gen_rows = [
        torch.randn(size, 128, device="cuda", dtype=torch.bfloat16)
        for _, size in lengths
    ]
    clean = GenerationDataClean(
        batch_size=len(lengths), is_image_batch=True, x0_tokens_vision=gen_rows
    )
    if layout == "duplicate":
        clean = OmniMoTModel._duplicate_gen_data_clean(clean)
        text *= 2
        lengths *= 2
    gen = torch.cat(clean.x0_tokens_vision).requires_grad_()
    sample_lens = [und + noisy for und, noisy in lengths]
    positions = torch.cat([torch.arange(size, device="cuda") for size in sample_lens])
    causal = torch.cat(
        [
            torch.arange(size, device="cuda") < und
            for (und, _), size in zip(lengths, sample_lens, strict=True)
        ]
    )

    memories = []

    def forward(tokens, memory=None, **kwargs):
        memories.append(memory)
        pack, mask, metadata = build_packed_sequence(
            "two_way",
            packed_sequence=torch.cat(
                [
                    part
                    for pair in zip(
                        text, tokens.split([size for _, size in lengths]), strict=True
                    )
                    for part in pair
                ]
            ),
            attn_modes=["causal", "full"] * len(lengths),
            split_lens=[size for pair in lengths for size in pair],
            sample_lens=sample_lens,
            packed_und_token_indexes=causal.nonzero().flatten(),
            packed_gen_token_indexes=(~causal).nonzero().flatten(),
            num_heads=2,
            head_dim=64,
            num_layers=2,
            is_image_batch=True,
            full_seq_alignment=8,
            causal_seq_alignment=8,
            skip_natten_metadata=memory is not None
            and not memory.requires_natten_metadata(),
        )
        output, _ = model(pack, mask, positions, metadata, memory=memory)
        return output["full_only_seq"][: len(gen)]

    omni = TinyOmni().to("cuda")
    omni.net.language_model = model
    omni.config.joint_attn_implementation = "two_way"
    omni.config.sound_gen = False
    omni.parallel_dims = None
    omni._get_velocity = forward
    omni._can_reuse_inference_pack_templates = (
        OmniMoTModel._can_reuse_inference_pack_templates.__get__(omni)
    )
    omni._can_reuse_inference_text_kv = (
        OmniMoTModel._can_reuse_inference_text_kv.__get__(omni)
    )
    policy = Cosmos3WoVRPolicy(omni, num_action_chunks=4)
    plan = SimpleNamespace(
        condition_frame_indexes_vision=[0],
        condition_frame_indexes_action=[],
        action_start_frame_offset=1,
    )
    args = {
        "gen_data_clean": clean,
        "sequence_plans": [plan] * len(lengths),
        "text_tokens": [list(range(size)) for size, _ in lengths],
        "has_noisy_actions": True,
    }
    with torch.set_grad_enabled(grad_enabled):
        expected = forward(gen)
        policy._velocity_fn()(tokens=-gen, **args)
        actual = policy._velocity_fn()(tokens=gen, **args)
        assert memories[:2] == [None, None]
        assert (memories[2] is None) == (training == "train_edge_norm")
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        if grad_enabled:
            params = [gen, *(p for p in model.parameters() if p.requires_grad)]
            reference = torch.autograd.grad(expected.sum(), params)
            gradients = torch.autograd.grad(actual.sum(), params)
            for got, want in zip(gradients, reference, strict=True):
                assert torch.equal(
                    got.contiguous().view(torch.uint8),
                    want.contiguous().view(torch.uint8),
                )


def test_prefix_lru_dynamics_and_device_invalidation(native_sdk, image):
    from rlinf.envs.sim.world_model.backend.cosmos3 import Cosmos3Backend

    omni = PackedOmni()
    norm = omni.net.language_model.model.layers[0].self_attn.k_norm_und_for_gen
    norm.requires_grad_(True)
    original = copy.deepcopy(omni)
    original._can_reuse_inference_text_kv = None
    cached, reference = [
        Cosmos3WoVRPolicy(model, num_action_chunks=4) for model in (omni, original)
    ]
    actions = torch.zeros(4, 10)
    for prompt in ("a", "b", "c", "d", "a", "e", "a", "b"):
        np.testing.assert_array_equal(
            cached.generate_dynamics(image, prompt, actions, 7),
            reference.generate_dynamics(image, prompt, actions, 7),
        )
    assert omni.prefixes == 6
    with torch.no_grad():
        norm.weight.add_(1)
    original.load_state_dict(omni.state_dict())
    np.testing.assert_array_equal(
        cached.generate_dynamics(image, "b", actions, 7),
        reference.generate_dynamics(image, "b", actions, 7),
    )
    assert omni.prefixes == 7
    backend = object.__new__(Cosmos3Backend)
    backend.model, backend.device = cached, torch.device("cpu")
    backend.offload()
    backend.onload()
    assert not cached._text_prefixes
    cached.generate_dynamics(image, "b", actions, 7)
    assert omni.prefixes == 8
    weights = copy.deepcopy(cached.state_dict())
    cached.to("meta")
    assert not cached._text_prefixes
    cached.to_empty(device="cpu")
    cached.load_state_dict(weights)
    cached.generate_dynamics(image, "b", actions, 7)
    assert omni.prefixes == 9


def test_ineligible_layout_and_unfrozen_vae_use_serial_path(native_sdk, image):
    omni = PackedOmni()
    omni._can_reuse_inference_text_kv = lambda *args, **kwargs: False
    omni.tokenizer_vision_gen.requires_grad_(True)
    policy = Cosmos3WoVRPolicy(omni, num_action_chunks=4, num_inference_steps=2)
    _, result = policy.predict_action_batch(observations(image, 1))
    inputs = result["forward_inputs"]
    assert "vision_latent" not in inputs
    policy(forward_inputs=inputs)["logprobs"].sum().backward()
    assert omni.encodes == 2 and omni.prefixes == 6


def test_batched_latents_and_reordered_actor_replay(native_sdk, distinct_observations):
    pytest.importorskip("cosmos_framework.utils.generator.lora")
    torch.manual_seed(13)
    omni = PackedOmni()
    _configure_wovr_lora(omni.net, {"lora_rank": 2, "lora_alpha": 4})
    adapters = []
    for name, param in omni.named_parameters():
        assert param.requires_grad == ("moe_gen.lora_" in name)
        if param.requires_grad:
            adapters.append(param)
        if "lora_B" in name:
            nn.init.constant_(param, 0.1)
    assert len(adapters) == 8
    policy = Cosmos3WoVRPolicy(
        omni,
        num_action_chunks=4,
        num_inference_steps=3,
        rollout_batch_size=2,
        guidance_scale=1,
    )
    _, rollout = policy.predict_action_batch(distinct_observations)
    inputs = rollout["forward_inputs"]
    assert inputs["vision_latent"].shape == (5, 1, 1)
    assert omni.encodes == 5 and omni.prefixes == 3
    order = [2, 0, 3]
    batch = {name: tensor[order] for name, tensor in inputs.items()}
    scores = policy(forward_inputs=batch)["logprobs"]
    actual = policy(forward_inputs=batch)["logprobs"]
    assert omni.encodes == 5 and omni.prefixes == 4
    del batch["vision_latent"]
    omni._can_reuse_inference_text_kv = None
    expected = policy(forward_inputs=batch)["logprobs"]
    assert omni.encodes == 8 and omni.prefixes == 5
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(scores.view(torch.uint8), expected.view(torch.uint8))
    reference = torch.autograd.grad(expected.sum(), adapters)
    for got, want in zip(
        torch.autograd.grad(actual.sum(), adapters), reference, strict=True
    ):
        assert got.count_nonzero() and torch.equal(
            got.view(torch.uint8), want.view(torch.uint8)
        )


def test_batched_ode_keys_include_later_rows(native_sdk, image):
    omni = PackedOmni()
    reference = copy.deepcopy(omni)
    reference._can_reuse_inference_text_kv = None
    cached, baseline = [
        Cosmos3WoVRPolicy(
            model,
            num_action_chunks=4,
            num_inference_steps=3,
            camera_mode="image",
            rollout_batch_size=2,
            eval_flow_ode=True,
            guidance_scale=1,
        )
        for model in (omni, reference)
    ]
    obs = observations(image)
    obs["policy_seeds"] = torch.tensor([4, 7])
    for prompt, misses in [("short", 1), ("other", 2), ("short", 2)]:
        obs["task_descriptions"][1] = prompt
        actual, _ = cached.predict_action_batch(obs, mode="eval")
        expected, _ = baseline.predict_action_batch(obs, mode="eval")
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        assert omni.prefixes == misses
    omni.parallel_dims = SimpleNamespace(cp_enabled=True)
    cached.predict_action_batch(obs, mode="eval")
    assert omni.prefixes == 5


def test_kir_prefix_and_weight_publication(native_sdk, image):
    from rlinf.envs.sim.world_model.backend.cosmos3 import Cosmos3Backend

    omni = PackedOmni()
    reference = copy.deepcopy(omni)
    reference._can_reuse_inference_text_kv = None
    cached, baseline = [
        Cosmos3WoVRPolicy(model, num_action_chunks=4) for model in (omni, reference)
    ]
    backend = object.__new__(Cosmos3Backend)
    backend.model, backend.device, backend.weight_version = (
        cached,
        torch.device("cpu"),
        0,
    )
    actions = torch.zeros(4, 10)
    history = np.stack([image] * 5)
    for context, previous, misses in [
        (image, None, 1),
        (history, actions, 2),
        (image, None, 2),
        (history, actions, 2),
    ]:
        backend.onload()
        actual = cached.generate_dynamics(
            context, "move", actions, 13, history_actions=previous
        )
        expected = baseline.generate_dynamics(
            context, "move", actions, 13, history_actions=previous
        )
        np.testing.assert_array_equal(actual, expected)
        assert omni.prefixes == misses
    backend.on_weights_updated(1)
    cached.generate_dynamics(history, "move", actions, 13, history_actions=actions)
    assert omni.prefixes == 3


@pytest.mark.parametrize("objective", ["wam", "forward_dynamics"])
def test_sft_batch_keeps_ground_truth_targets(native_sdk, image, objective):
    omni = PackedOmni()
    omni.tokenize_text = lambda caption: [torch.tensor(list(caption.encode()))]
    policy = Cosmos3WoVRPolicy(omni, num_action_chunks=4, camera_mode="image")
    future = np.stack([image + offset for offset in range(1, 5)])
    actions = torch.arange(40).reshape(4, 10).float()
    if objective == "wam":
        sample = {
            "mode": "wam",
            "video": torch.from_numpy(np.concatenate([image[None], future])).permute(
                3, 0, 1, 2
            ),
            "ai_caption": "move",
            "action": actions,
            "conditioning_fps": 20,
            "viewpoint": "third_person",
        }
    else:
        sample = {
            "context": np.stack([image] * 5),
            "task": "move",
            "actions": actions,
            "history_actions": -actions,
            "future": future,
        }
    batch = policy.prepare_sft_batch([sample, sample])
    assert batch["mode"] == [objective] * 2
    for [video], [action], [tokens] in zip(
        batch["video"], batch["action"], batch["text_token_ids"], strict=True
    ):
        np.testing.assert_array_equal(video[:, -4:].permute(1, 2, 3, 0), future)
        assert torch.equal(action[-4:, :10], actions)
        assert tokens.numel() > 0
    assert omni.encodes == omni.prefixes == 0


def test_libero_both_cameras_are_used_for_sampling_and_replay(native_sdk):
    policy = Cosmos3WoVRPolicy(
        TinyOmni(), num_action_chunks=4, num_inference_steps=3, image_size=(16, 32)
    )
    views = torch.arange(2 * 16 * 16 * 3, dtype=torch.int32).reshape(2, 16, 16, 3)
    main = (views % 128).to(torch.uint8)
    wrist = 255 - main
    expected = torch.cat([main, wrist], dim=2)
    obs = {
        "main_images": main,
        "wrist_images": wrist,
        "task_descriptions": ["stack the cubes", "pick up the bowl"],
    }
    _, result = policy.predict_action_batch(obs)
    inputs = result["forward_inputs"]
    torch.testing.assert_close(inputs["image"], expected)
    videos = [video for batch in policy.omni.batches for [video] in batch["video"]]
    for video, canvas in zip(videos, expected, strict=True):
        torch.testing.assert_close(video[:, 0], canvas.permute(2, 0, 1))

    main.zero_()
    wrist.zero_()
    replay = policy(forward_inputs=inputs)
    torch.testing.assert_close(replay["logprobs"], result["prev_logprobs"])
    torch.testing.assert_close(inputs["image"], expected)

    obs["wrist_images"] = wrist[:1]
    with pytest.raises(ValueError, match="matching uint8 LIBERO cameras"):
        policy.predict_action_batch(obs)


def test_single_view_ode_eval_keeps_seeded_latents_and_training_logprobs(
    native_sdk, image
):
    policy = Cosmos3WoVRPolicy(
        TinyOmni(),
        action_horizon=4,
        num_action_chunks=2,
        num_inference_steps=4,
        rollout_batch_size=2,
        camera_mode="image",
        eval_flow_ode=True,
        guidance_scale=1.0,
        shift=1,
    )
    obs = observations(image, batch_size=3)
    obs["wrist_images"] = torch.zeros_like(obs["main_images"])
    torch.manual_seed(7)
    full, result = policy.predict_action_batch(
        obs, mode="eval", return_full_horizon=True
    )
    assert full.shape == (3, 4, 10)
    assert result["prev_logprobs"] is None
    assert policy.omni.batches[0]["prompt"] == obs["task_descriptions"][:2]
    torch.testing.assert_close(
        policy.omni.batches[0]["video"][0][0][:, 0],
        obs["main_images"][0].permute(2, 0, 1),
    )

    policy.noise_std = 0.3
    torch.manual_seed(7)
    prefix, _ = policy.predict_action_batch(obs, mode="eval")
    torch.testing.assert_close(prefix, full[:, :2])
    next_sample, _ = policy.predict_action_batch(obs, mode="eval")
    assert not torch.equal(next_sample, prefix)

    torch.manual_seed(7)
    exploratory, record = policy.predict_action_batch(obs, mode="train")
    assert not torch.equal(exploratory, prefix)
    replay = policy(forward_inputs=record["forward_inputs"])
    torch.testing.assert_close(replay["logprobs"], record["prev_logprobs"])

    obs["policy_seeds"] = torch.tensor([11, 12, 13])
    seeded, _ = policy.predict_action_batch(obs, mode="eval")
    torch.manual_seed(88)
    repeated, _ = policy.predict_action_batch(obs, mode="eval")
    torch.testing.assert_close(seeded, repeated)


def test_execution_prefix_matches_full_plan_and_replays(prefix_policy, image):
    full_policy = Cosmos3WoVRPolicy(
        prefix_policy.omni,
        action_horizon=16,
        num_action_chunks=16,
        num_inference_steps=3,
    )
    obs = observations(image, batch_size=1)
    torch.manual_seed(41)
    full_actions, full_record = full_policy.predict_action_batch(obs)
    torch.manual_seed(41)
    actions, record = prefix_policy.predict_action_batch(obs)

    assert full_actions.shape == (1, 16, 10)
    assert prefix_policy.omni.batches[-1]["sequence_plan"][0].video_length == 17
    torch.testing.assert_close(actions, full_actions[:, :5])
    torch.testing.assert_close(record["forward_inputs"]["action"], actions.flatten(1))
    torch.testing.assert_close(
        record["prev_logprobs"], full_record["prev_logprobs"][:, :5]
    )
    torch.testing.assert_close(
        record["forward_inputs"]["state_before"],
        full_record["forward_inputs"]["state_before"],
    )
    replay = prefix_policy(
        forward_inputs=record["forward_inputs"], compute_entropy=True
    )
    torch.testing.assert_close(replay["logprobs"], record["prev_logprobs"])
    assert replay["entropy"].shape == (1, 5, 10)


@pytest.mark.parametrize("guidance_scale", [1.0, 1.5])
def test_actor_replays_mixed_timesteps_in_one_batch(
    prefix_policy, distinct_observations, monkeypatch, guidance_scale
):
    prefix_policy.guidance_scale = guidance_scale
    calls = []
    original_velocity = prefix_policy.omni._get_velocity
    train_steps = (
        prefix_policy.omni.config.rectified_flow_inference_config.num_train_timesteps
    )

    def time_dependent_velocity(*, timestep, **kwargs):
        calls.append(timestep.flatten().clone())
        return [
            velocity * (1 + t / train_steps)
            for velocity, t in zip(
                original_velocity(timestep=timestep, **kwargs),
                timestep.flatten(),
                strict=True,
            )
        ]

    monkeypatch.setattr(prefix_policy.omni, "_get_velocity", time_dependent_velocity)
    torch.manual_seed(1140)
    _, rollout = prefix_policy.predict_action_batch(distinct_observations)
    order = torch.tensor([4, 2, 0, 3, 1])
    inputs = {key: value[order] for key, value in rollout["forward_inputs"].items()}
    steps = inputs["denoise_index"]
    assert steps.unique().numel() == prefix_policy.num_inference_steps
    calls.clear()
    # Replay with updated weights, as happens after the first optimizer step.
    with torch.no_grad():
        prefix_policy.omni.net.bias.add_(0.02)
    batched = prefix_policy(forward_inputs=inputs, compute_entropy=True)
    assert len(calls) == (1 if guidance_scale == 1 else 2)
    for times in calls:
        torch.testing.assert_close(
            times, prefix_policy._schedule()[steps] * train_steps
        )
    assert not torch.allclose(batched["logprobs"], rollout["prev_logprobs"][order])
    calls.clear()
    entropy_only = prefix_policy(
        forward_inputs=inputs, compute_entropy=True, compute_logprobs=False
    )
    assert not calls
    torch.testing.assert_close(entropy_only, {"entropy": batched["entropy"]})
    parameters = tuple(prefix_policy.omni.net.parameters())
    gradients = torch.autograd.grad(batched["logprobs"].mean(), parameters)

    singletons = [
        prefix_policy(
            forward_inputs={key: value[i : i + 1] for key, value in inputs.items()},
            compute_entropy=True,
        )
        for i in range(len(order))
    ]
    for key in ("logprobs", "entropy"):
        torch.testing.assert_close(
            batched[key], torch.cat([row[key] for row in singletons])
        )
    reference = torch.cat([row["logprobs"] for row in singletons]).mean()
    for gradient, expected in zip(
        gradients, torch.autograd.grad(reference, parameters), strict=True
    ):
        assert gradient.abs().sum() > 0
        torch.testing.assert_close(gradient, expected)


@pytest.mark.parametrize(
    ("rollout_batch_size", "guidance_scale", "return_full_horizon"),
    [(2, 1.0, False), (4, 1.5, True)],
)
def test_batched_rollout_matches_serial_and_replays(
    prefix_policy,
    distinct_observations,
    rollout_batch_size,
    guidance_scale,
    return_full_horizon,
):
    prefix_policy.guidance_scale = guidance_scale
    prefix_policy.rollout_batch_size = 1
    torch.manual_seed(1140)
    serial_actions, serial = prefix_policy.predict_action_batch(
        distinct_observations, return_full_horizon=return_full_horizon
    )

    prefix_policy.rollout_batch_size = rollout_batch_size
    prefix_policy.omni.velocity_batch_sizes.clear()
    torch.manual_seed(1140)
    actions, batched = prefix_policy.predict_action_batch(
        distinct_observations, return_full_horizon=return_full_horizon
    )
    inputs = batched["forward_inputs"]
    branches = 1 if guidance_scale == 1 else 2
    assert prefix_policy.omni.velocity_batch_sizes == [
        len(indices)
        for indices in inputs["denoise_index"].split(rollout_batch_size)
        for _ in range(prefix_policy.num_inference_steps * branches)
    ]
    torch.testing.assert_close(actions, serial_actions)
    torch.testing.assert_close(batched["prev_logprobs"], serial["prev_logprobs"])
    assert inputs["seed"].unique().numel() == 5
    assert inputs["denoise_index"].unique().numel() == prefix_policy.num_inference_steps
    torch.testing.assert_close(inputs, serial["forward_inputs"])
    replay = prefix_policy(forward_inputs=inputs)
    torch.testing.assert_close(replay["logprobs"], batched["prev_logprobs"])


def test_singleton_sdk_padding_contributes_only_the_real_row(
    prefix_policy, image, monkeypatch
):
    prefix_policy.guidance_scale = 1
    _, rollout = prefix_policy.predict_action_batch(observations(image, batch_size=1))
    inputs = rollout["forward_inputs"]
    params = tuple(prefix_policy.omni.net.parameters())
    baseline = prefix_policy(forward_inputs=inputs)["logprobs"]
    expected_grads = torch.autograd.grad(baseline.sum(), params)
    sdk_velocity = prefix_policy.omni._get_velocity
    padding = torch.tensor(9.0, requires_grad=True)

    def duplicate(clean):
        assert len(clean.x0_tokens_action) == 1
        return SimpleNamespace(x0_tokens_action=clean.x0_tokens_action * 2)

    def padded_velocity(**kwargs):
        real, extra = sdk_velocity(**kwargs)
        torch.testing.assert_close(kwargs["noise_x"][0], kwargs["noise_x"][1])
        return [real, extra * padding]

    monkeypatch.setattr(
        prefix_policy.omni, "_duplicate_gen_data_clean", duplicate, raising=False
    )
    monkeypatch.setattr(prefix_policy.omni, "_get_velocity", padded_velocity)
    actual = prefix_policy(forward_inputs=inputs)["logprobs"]
    torch.testing.assert_close(actual, baseline)
    torch.testing.assert_close(actual, rollout["prev_logprobs"])
    *param_grads, padding_grad = torch.autograd.grad(
        actual.sum(), (*params, padding), allow_unused=True
    )
    torch.testing.assert_close(param_grads, list(expected_grads))
    assert padding_grad is None


def test_wam_denoises_future_video_and_replays_its_selected_state(
    policy, image, monkeypatch
):
    policy.guidance_scale = 1
    states = []
    get_velocity = policy.omni._get_velocity

    def record_velocity(**kwargs):
        states.append(kwargs["noise_x"][0].detach().clone())
        return get_velocity(**kwargs)

    monkeypatch.setattr(policy.omni, "_get_velocity", record_velocity)
    _, rollout = policy.predict_action_batch(observations(image, batch_size=1))
    assert len(states) == policy.num_inference_steps
    vision = torch.stack(states)[:, :4].reshape(-1, 2, 2)
    observed = vision[:, :, 0]
    torch.testing.assert_close(observed, observed[0].expand_as(observed))
    assert not torch.equal(vision[0, :, 1], vision[-1, :, 1])

    inputs = rollout["forward_inputs"]
    replay = policy(forward_inputs=inputs)
    torch.testing.assert_close(states[-1], states[inputs["denoise_index"].item()])
    torch.testing.assert_close(replay["logprobs"], rollout["prev_logprobs"])
    # Changing only the saved future video must change action likelihoods.
    inputs["state_before"][0, 1] += 1
    changed = policy(forward_inputs=inputs)
    assert not torch.allclose(changed["logprobs"], rollout["prev_logprobs"])


def test_standard_grpo_update_and_weight_publication(policy, image):
    from rlinf.algorithms.advantages import compute_grpo_advantages
    from rlinf.algorithms.registry import policy_loss
    from rlinf.hybrid_engines.fsdp.optim import FP32MasterAdamW

    shared_simulator = Cosmos3WoVRPolicy(
        TinyOmni(), num_action_chunks=4, num_inference_steps=3, noise_std=0.2
    ).requires_grad_(False)
    independent_simulator = Cosmos3WoVRPolicy(
        TinyOmni(), num_action_chunks=4, num_inference_steps=3, noise_std=0.2
    ).requires_grad_(False)
    policy.bfloat16()
    shared_simulator.bfloat16()
    independent_simulator.bfloat16()
    torch.manual_seed(41)
    actions, result = policy.predict_action_batch(observations(image, 4))
    before = shared_simulator.generate_dynamics(image, "move the cube", actions[0], 8)
    independent_before = independent_simulator.generate_dynamics(
        image, "move the cube", actions[0], 8
    )
    grouped_advantages, _ = compute_grpo_advantages(
        rewards=torch.tensor([0.0, 1.0, 0.0, 1.0]),
        loss_mask=torch.ones(1, 4, dtype=torch.bool),
        group_size=4,
    )
    advantages = grouped_advantages.T.expand(4, 4)
    mask = torch.tensor([[True, True, False, False]] * 4)
    output = policy(forward_inputs=result["forward_inputs"])
    output["logprobs"].retain_grad()
    loss, metrics = policy_loss(
        loss_type="actor",
        task_type="embodied",
        logprob_type="action_level",
        reward_type="action_level",
        single_action_dim=10,
        logprobs=output["logprobs"],
        old_logprobs=result["prev_logprobs"],
        advantages=advantages,
        loss_mask=mask,
        clip_ratio_low=0.2,
        clip_ratio_high=0.2,
    )
    assert torch.isfinite(loss)
    optimizer = FP32MasterAdamW(policy.parameters(), lr=0.01)
    optimizer.zero_grad()
    loss.backward()
    assert torch.count_nonzero(output["logprobs"].grad[:, 2:]) == 0
    assert torch.count_nonzero(output["logprobs"].grad[:, :2]) > 0
    assert policy.omni.net.weight.grad.abs().sum() > 0
    assert all(np.isfinite(value) for value in metrics.values())
    optimizer.step()
    assert (
        optimizer.state[policy.omni.net.weight]["fp32_master_param"].dtype
        == torch.float32
    )
    after_logprob = policy(forward_inputs=result["forward_inputs"])["logprobs"]
    assert not torch.allclose(after_logprob, result["prev_logprobs"])
    # Standard state_dict publication updates the shared simulator copy only.
    shared_simulator.load_state_dict(policy.state_dict(), strict=True)
    after = shared_simulator.generate_dynamics(image, "move the cube", actions[0], 8)
    independent_after = independent_simulator.generate_dynamics(
        image, "move the cube", actions[0], 8
    )
    assert not np.array_equal(before, after)
    np.testing.assert_array_equal(independent_before, independent_after)
    assert all(parameter.grad is None for parameter in shared_simulator.parameters())
    assert all(
        parameter.grad is None for parameter in independent_simulator.parameters()
    )
    torch.testing.assert_close(
        shared_simulator(forward_inputs=result["forward_inputs"])["logprobs"],
        after_logprob,
    )
    assert after.shape == (5, 16, 32, 3)
    assert after.dtype == np.uint8


def test_rollout_seed_repeatability_and_distinct_exploration(policy, image):
    torch.manual_seed(18)
    actions, result = policy.predict_action_batch(observations(image))
    torch.manual_seed(18)
    again, repeated = policy.predict_action_batch(observations(image))
    torch.testing.assert_close(actions, again)
    for key, value in result["forward_inputs"].items():
        torch.testing.assert_close(value, repeated["forward_inputs"][key])
    torch.manual_seed(19)
    different, _ = policy.predict_action_batch(observations(image))
    assert not torch.equal(actions, different)


def test_actor_rejects_cast_states_and_missing_critic(policy, image):
    _, result = policy.predict_action_batch(observations(image))
    with pytest.raises(ValueError, match="no value head"):
        policy(forward_inputs=result["forward_inputs"], compute_values=True)
    result["forward_inputs"]["state_before"] = result["forward_inputs"][
        "state_before"
    ].bfloat16()
    with pytest.raises(ValueError, match="retain float32"):
        policy(forward_inputs=result["forward_inputs"])
    policy.max_prompt_bytes = 4
    with pytest.raises(ValueError, match="exceeds max_prompt_bytes"):
        policy.predict_action_batch(observations(image))


def test_to_device_moves_native_unregistered_vae(policy):
    vae_network = nn.Linear(2, 2).requires_grad_(False)
    vae = SimpleNamespace(
        model=vae_network, device="cuda:3", scale=(torch.ones(2), torch.ones(2))
    )
    policy.omni.tokenizer_vision_gen = SimpleNamespace(model=vae)
    policy.omni.tensor_kwargs = {"device": "cuda:3", "dtype": torch.bfloat16}
    policy.omni.tensor_kwargs_fp32 = {"device": "cuda:3", "dtype": torch.float32}
    policy.to("cpu")
    assert vae.device == torch.device("cpu")
    assert policy.omni.tensor_kwargs["device"] == torch.device("cpu")
    assert policy.omni.tensor_kwargs_fp32["dtype"] == torch.float32
    assert not any(name.startswith("omni.tokenizer") for name in policy.state_dict())


@pytest.mark.parametrize(
    "field,value",
    [
        ("noise_std", 0),
        ("shift", -1),
        ("num_inference_steps", 0),
        ("rollout_batch_size", 0),
    ],
)
def test_invalid_sampling_config(field, value):
    with pytest.raises(ValueError, match=field):
        Cosmos3WoVRPolicy(TinyOmni(), **{field: value})


def test_invalid_actions_fail_before_simulator(policy, image):
    with pytest.raises(ValueError, match="Expected actions"):
        policy.generate_dynamics(image, "move the cube", torch.zeros(4, 7), 0)
    with pytest.raises(ValueError, match="finite"):
        policy.generate_dynamics(
            image, "move the cube", torch.full((4, 10), float("nan")), 0
        )


def test_checkpoint_vae_and_patch_geometry_are_validated(native_sdk, image):
    omni = TinyOmni()
    omni.tokenizer_vision_gen = SimpleNamespace(
        temporal_compression_factor=4, spatial_compression_factor=16
    )
    omni.config.diffusion_expert_config = SimpleNamespace(patch_spatial=2)
    with pytest.raises(ValueError, match="temporal factor 4"):
        Cosmos3WoVRPolicy(omni, num_action_chunks=2)
    with pytest.raises(ValueError, match="action_horizon"):
        Cosmos3WoVRPolicy(omni, action_horizon=4, num_action_chunks=5)
    with pytest.raises(ValueError, match="temporal factor 4"):
        Cosmos3WoVRPolicy(omni, action_horizon=5, num_action_chunks=4)
    policy = Cosmos3WoVRPolicy(omni, num_action_chunks=4)
    with pytest.raises(ValueError, match="multiples of 32"):
        policy.predict_action_batch(observations(image))


@pytest.fixture
def native_loader(monkeypatch, tmp_path):
    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps({"model": {"config": {}}}))
    loaded = TinyOmni()
    with torch.no_grad():
        loaded.net.weight.fill_(0.4)
        loaded.net.bias.fill_(0.7)
    calls = []

    class NativeConfig:
        @classmethod
        def from_json_file(cls, path):
            return SimpleNamespace(**json.loads(config_file.read_text()))

    class NativeModel:
        @classmethod
        def from_pretrained_dcp(cls, path, **kwargs):
            calls.append((path, kwargs))
            return SimpleNamespace(model=loaded)

    native_modules = {
        "cosmos_framework.configs.base.defaults.compile": {
            "CompileConfig": lambda **kwargs: SimpleNamespace(**kwargs)
        },
        "cosmos_framework.configs.base.defaults.parallelism": {
            "ParallelismConfig": lambda **kwargs: SimpleNamespace(**kwargs)
        },
        "cosmos_framework.inference.model": {
            "Cosmos3OmniConfig": NativeConfig,
            "Cosmos3OmniModel": NativeModel,
        },
    }
    for name, attributes in native_modules.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    # The SDK double stays on CPU while the loader selects its accelerator context.
    from rlinf.scheduler import Worker

    contexts = []

    def device_context(device):
        contexts.append(device)
        return contextlib.nullcontext()

    monkeypatch.setattr(Worker.torch_platform, "device", device_context)
    monkeypatch.setattr(Worker.torch_platform, "current_device", lambda: 3)
    return loaded, calls, contexts


def test_loader_preserves_weights_and_selects_trainable_heads(
    native_loader, tmp_path, native_sdk, image
):
    from omegaconf import OmegaConf

    from rlinf.models import get_model
    from rlinf.scheduler import Worker

    loaded, calls, contexts = native_loader
    model_cfg = OmegaConf.create(
        {
            "model_type": "cosmos3",
            "precision": "bf16",
            "is_lora": False,
            "load_to_device": False,
            "wovr": {"enabled": True},
            "model_path": str(tmp_path),
            "keys_to_select": ["weight"],
            "train_dit_backbone": False,
            "rollout_batch_size": 3,
        }
    )
    policy = get_model(model_cfg)
    assert policy.rollout_batch_size == 3
    assert policy.omni.net.weight.requires_grad
    assert not policy.omni.net.bias.requires_grad
    assert torch.all(policy.omni.net.weight == 0.4)
    assert torch.all(policy.omni.net.bias == 0.7)
    assert calls[0][0] == tmp_path.resolve()
    assert contexts[0] == torch.device(Worker.torch_device_type, 3)
    assert calls[0][1]["parallelism_config"].data_parallel_shard_degree == 1
    assert calls[0][1]["parallelism_config"].data_parallel_replicate_degree == -1
    assert model_cfg.wovr.enabled
    assert not calls[0][1]["compile_config"].enabled
    with pytest.raises(ValueError, match="DiT"):
        Cosmos3WoVRPolicy.from_pretrained({**model_cfg, "train_dit_backbone": True})
    with pytest.raises(ValueError, match="No Cosmos network parameters"):
        Cosmos3WoVRPolicy.from_pretrained(
            {
                "model_path": str(tmp_path),
                "device": Worker.torch_device_type,
                "keys_to_select": ["missing"],
                "train_dit_backbone": False,
            }
        )
    loaded.config.video_temporal_causal = True
    simulator = Cosmos3WoVRPolicy.from_pretrained(
        {
            "model_path": str(tmp_path),
            "keys_to_select": ["missing"],
            "num_action_chunks": 4,
            "shift": 1,
        },
        for_simulation=True,
    )
    assert all(not parameter.requires_grad for parameter in simulator.parameters())
    video = simulator.generate_dynamics(image, "move the cube", torch.zeros(4, 10), 0)
    assert video.shape == (5, 16, 32, 3)
    with pytest.raises(ValueError, match="simulator-only"):
        simulator.predict_action_batch(observations(image))
    with pytest.raises(ValueError, match="bidirectional"):
        Cosmos3WoVRPolicy.from_pretrained(model_cfg)
    loaded.config.action_gen = False
    with pytest.raises(ValueError, match="action-conditioned simulation"):
        Cosmos3WoVRPolicy.from_pretrained(
            {"model_path": str(tmp_path)}, for_simulation=True
        )
    (tmp_path / "hf_quant_config.json").write_text("{}")
    with pytest.raises(ValueError, match="unquantized"):
        Cosmos3WoVRPolicy.from_pretrained({"model_path": str(tmp_path)})


def test_native_loader_strictly_restores_online_sft_weights(native_loader, tmp_path):
    weights = tmp_path / "full_weights.pt"
    state = {
        "omni.net.weight": torch.full((10, 10), 0.8),
        "omni.net.bias": torch.full((10,), 0.2),
        "omni.net_ema.weight": torch.zeros(10, 10),
    }
    torch.save(state, weights)
    cfg = {"model_path": str(tmp_path), "sft_weights_path": str(weights)}
    model = Cosmos3WoVRPolicy.from_pretrained(cfg, for_simulation=True)
    torch.testing.assert_close(model.omni.net.weight, state["omni.net.weight"])
    torch.testing.assert_close(model.omni.net.bias, state["omni.net.bias"])

    del state["omni.net.bias"]
    torch.save(state, weights)
    with pytest.raises(RuntimeError, match="Missing key.*bias"):
        Cosmos3WoVRPolicy.from_pretrained(cfg, for_simulation=True)


@pytest.fixture
def native_parameter_groups(native_loader):
    omni, _, _ = native_loader
    net = omni.net
    net.action2llm = nn.Linear(2, 4)
    net.llm2action = nn.Linear(4, 2)
    net.action_modality_embed = nn.Parameter(torch.zeros(4))
    net.time_embedder = nn.Linear(1, 4)
    net.vae2llm = nn.Linear(2, 4)
    net.llm2vae = nn.Linear(4, 2)
    attention = nn.ModuleDict(
        {
            "q_proj": nn.Linear(4, 4),
            "q_proj_moe_gen": nn.Linear(4, 4),
            "k_norm_und_for_gen": nn.LayerNorm(4, bias=False),
        }
    )
    net.language_model = nn.Module()
    net.language_model.model = nn.Module()
    net.language_model.model.layers = nn.ModuleList(
        [nn.ModuleDict({"self_attn": attention})]
    )
    omni.tokenizer_vision_gen = nn.Linear(2, 2)
    layer = "net.language_model.model.layers.0.self_attn"
    return {
        "dit": {
            f"{layer}.q_proj_moe_gen.weight",
            f"{layer}.q_proj_moe_gen.bias",
            f"{layer}.k_norm_und_for_gen.weight",
        },
        "input": {"net.action2llm.weight", "net.action2llm.bias"},
        "output": {"net.llm2action.weight", "net.llm2action.bias"},
        "modality": {"net.action_modality_embed"},
        "time": {"net.time_embedder.weight", "net.time_embedder.bias"},
    }


@pytest.mark.parametrize(
    ("overrides", "expected_groups"),
    [
        ({}, ["dit"]),
        ({"train_action_input_projection": True}, ["dit", "input"]),
        ({"train_action_output_projection": True}, ["dit", "output"]),
        ({"train_action_modality_embedding": True}, ["dit", "modality"]),
        ({"train_time_embedder": True}, ["dit", "time"]),
        (
            {
                "train_dit_backbone": False,
                "train_action_input_projection": True,
                "train_action_output_projection": True,
                "train_action_modality_embedding": True,
            },
            ["input", "output", "modality"],
        ),
        (
            {
                "keys_to_select": ["action2llm", "llm2action", "moe_gen"],
                "train_dit_backbone": False,
                "train_action_input_projection": False,
            },
            ["output"],
        ),
    ],
)
def test_loader_selects_only_requested_policy_parameters(
    native_parameter_groups, tmp_path, overrides, expected_groups
):
    policy = Cosmos3WoVRPolicy.from_pretrained(
        {"model_path": str(tmp_path), **overrides}
    )
    expected = set().union(*(native_parameter_groups[name] for name in expected_groups))
    trainable = {name for name, p in policy.omni.named_parameters() if p.requires_grad}
    assert trainable == expected


def test_loader_rejects_empty_actor_selection_but_freezes_simulator(
    native_parameter_groups, tmp_path
):
    cfg = {"model_path": str(tmp_path), "train_dit_backbone": False}
    with pytest.raises(ValueError, match="No trainable Cosmos parameters"):
        Cosmos3WoVRPolicy.from_pretrained(cfg)
    with pytest.raises(ValueError, match="keys_to_select"):
        Cosmos3WoVRPolicy.from_pretrained(
            {"model_path": str(tmp_path), "keys_to_select": ["missing"]}
        )
    simulator = Cosmos3WoVRPolicy.from_pretrained(
        {**cfg, "train_dit_backbone": True, "train_action_output_projection": True},
        for_simulation=True,
    )
    assert all(not p.requires_grad for p in simulator.parameters())


def test_native_time_embedder_keeps_scalar_values_and_trainable_parameters(
    native_parameter_groups, native_loader, tmp_path, monkeypatch
):
    omni, _, _ = native_loader
    embedder = omni.net.time_embedder
    original_parameters = dict(omni.named_parameters())
    linear = embedder.forward
    calls = []

    def native_embed(times):
        calls.append(times.tolist())
        return linear(times[:, None])

    monkeypatch.setattr(embedder, "forward", native_embed)
    policy = Cosmos3WoVRPolicy.from_pretrained(
        {
            "model_path": str(tmp_path),
            "train_dit_backbone": False,
            "train_time_embedder": True,
        }
    )
    parameters = dict(policy.omni.named_parameters())
    assert parameters.keys() == original_parameters.keys()
    assert all(param is original_parameters[name] for name, param in parameters.items())
    assert {
        name for name, param in parameters.items() if param.requires_grad
    } == native_parameter_groups["time"]

    times = torch.tensor([850.0, 245.0, 850.0, 0.0, 245.0])
    actual = policy.omni.net.time_embedder(times)
    assert sorted(calls) == [[0.0], [245.0], [850.0]]
    expected = torch.cat([linear(time.reshape(1, 1)) for time in times])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    weights = torch.arange(actual.numel(), dtype=actual.dtype).reshape_as(actual)
    grads = torch.autograd.grad((actual * weights).sum(), tuple(embedder.parameters()))
    reference = torch.autograd.grad(
        (expected * weights).sum(), tuple(embedder.parameters())
    )
    torch.testing.assert_close(grads, reference)
    assert all(torch.count_nonzero(grad) for grad in grads)


def test_loader_rejects_missing_requested_action_projection(
    native_parameter_groups, native_loader, tmp_path
):
    omni, _, _ = native_loader
    del omni.net.llm2action
    with pytest.raises(
        ValueError, match="Missing requested Cosmos modules.*llm2action"
    ):
        Cosmos3WoVRPolicy.from_pretrained(
            {"model_path": str(tmp_path), "train_action_output_projection": True}
        )


def test_joint_sft_packs_both_objectives_from_one_v3_dataset(tmp_path):
    from omegaconf import OmegaConf

    pytest.importorskip("cosmos_framework")
    pytest.importorskip("lerobot.datasets.video_utils")
    from rlinf.data.datasets.cosmos3 import build_cosmos3_sft_dataloader
    from rlinf.data.datasets.cosmos3.lerobot_v3_writer import Cosmos3LeRobotV3Writer

    root = tmp_path / "demo"
    rgb = np.broadcast_to(
        np.arange(10, dtype=np.uint8)[:, None, None, None] * 20, (10, 16, 16, 3)
    )
    actions = np.random.default_rng(0).uniform(0, 1, (10, 7)).astype(np.float32)
    writer = Cosmos3LeRobotV3Writer(root)
    writer.add_episode("move the bowl", actions, rgb)
    writer.finish()
    cfg = OmegaConf.create(
        {
            "actor": {
                "seed": 1140,
                "micro_batch_size": 2,
                "model": {"action_horizon": 4, "fps": 20, "image_size": [16, 16]},
            },
            "data": {
                "train_data_paths": str(root),
                "data_type": "pace",
                "pace": {"history": 4, "stride": 1, "update_probability": 0.5},
            },
        }
    )
    loader, _ = build_cosmos3_sft_dataloader(cfg, cfg.data.train_data_paths)
    omni = PackedOmni()
    omni.tokenize_text = lambda caption: [torch.tensor(list(caption.encode()))]
    policy = Cosmos3WoVRPolicy(omni, num_action_chunks=4, camera_mode="image")
    modes = set()
    for step in range(5):
        loader.set_step(step)
        samples = next(loader)
        batch = policy.prepare_sft_batch(samples)
        mode = "wam" if loader.mode == "wam" else "forward_dynamics"
        assert batch["mode"] == [mode] * 2
        modes.add(mode)
        for i, sample in enumerate(samples):
            video, action = batch["video"][i][0], batch["action"][i][0]
            context = 1 if mode == "wam" else 5
            assert video.shape == (3, context + 4, 16, 16)
            assert action.shape == (context + 3, 12)
            future = (
                sample["video"][:, 1:].permute(1, 2, 3, 0)
                if mode == "wam"
                else sample["future"]
            )
            np.testing.assert_array_equal(video[:, -4:].permute(1, 2, 3, 0), future)
            torch.testing.assert_close(
                action[-4:, :10], sample["action" if mode == "wam" else "actions"]
            )
            assert batch["text_token_ids"][i][0].numel() > 0
    assert modes == {"forward_dynamics", "wam"}


def test_merge_wovr_lora_matches_injected_linear_and_never_overwrites(tmp_path):
    pytest.importorskip("cosmos_framework")
    from cosmos_framework.utils.generator.lora import LoraInjectedLinear

    from toolkits.cosmos3.merge_wovr_lora import merge_checkpoint_file

    torch.manual_seed(0)
    base = nn.Linear(8, 6, bias=True).bfloat16()
    injected = LoraInjectedLinear(base, rank=4, alpha=8.0)
    with torch.no_grad():
        injected.lora_A.weight.normal_(std=0.1)
        injected.lora_B.weight.normal_(std=0.1)

    extra = torch.randn(6, dtype=torch.bfloat16)
    src_dir = tmp_path / "global_step_60/actor/model_state_dict"
    src_dir.mkdir(parents=True)
    src = src_dir / "full_weights.pt"
    raw = {f"omni.net.proj.{k}": v.clone() for k, v in injected.state_dict().items()}
    raw["omni.net.norm.weight"] = extra.clone()
    torch.save(raw, src)
    src_bytes = src.read_bytes()

    dst, summary = merge_checkpoint_file(src, lora_alpha=8.0)
    assert dst == src_dir / "full_weights_lora_merged.pt"
    assert src.read_bytes() == src_bytes
    assert summary["merged_adapters"] == 1
    assert summary["lora_rank"] == 4
    assert summary["input_keys"] == 5
    assert summary["output_keys"] == 3

    merged = torch.load(dst, map_location="cpu", weights_only=True)
    assert set(merged) == {
        "omni.net.proj.weight",
        "omni.net.proj.bias",
        "omni.net.norm.weight",
    }
    torch.testing.assert_close(merged["omni.net.norm.weight"], extra)

    dense = nn.Linear(8, 6, bias=True).bfloat16()
    dense.load_state_dict(
        {"weight": merged["omni.net.proj.weight"], "bias": merged["omni.net.proj.bias"]}
    )
    x = torch.randn(3, 8, dtype=torch.bfloat16)
    torch.testing.assert_close(dense(x), injected(x), rtol=2e-2, atol=2e-2)

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        merge_checkpoint_file(src, lora_alpha=8.0)
    with pytest.raises(ValueError, match="must differ"):
        merge_checkpoint_file(src, src, lora_alpha=8.0)
    with pytest.raises(ValueError, match="No native Cosmos3 LoRA"):
        merge_checkpoint_file(dst, tmp_path / "dense_again.pt", lora_alpha=8.0)


def test_generate_dynamics_batch_matches_serial_and_chunks_decode(native_sdk, image):
    omni = PackedOmni()
    omni.decode_batch_sizes = []
    reference = copy.deepcopy(omni)
    reference._can_reuse_inference_text_kv = None
    policy = Cosmos3WoVRPolicy(
        omni, num_action_chunks=4, decode_batch_size=2, for_simulation=True
    )
    baseline = Cosmos3WoVRPolicy(reference, num_action_chunks=4, for_simulation=True)

    contexts = [
        np.stack([np.clip(image.astype(int) + i * 7, 0, 255).astype(np.uint8)] * 5)
        for i in range(3)
    ]
    prompts = ["pick up cube", "place cup", "pick up cube"]
    actions = [torch.full((4, 10), float(i + 1)) for i in range(3)]
    histories = [torch.full((4, 10), float(i) * 0.5) for i in range(3)]
    seeds = [11, 22, 33]

    batched = policy.generate_dynamics_batch(
        contexts, prompts, actions, seeds, history_actions=histories
    )
    serial = np.stack(
        [
            baseline.generate_dynamics(ctx, prompt, act, seed, history_actions=hist)
            for ctx, prompt, act, seed, hist in zip(
                contexts, prompts, actions, seeds, histories, strict=True
            )
        ]
    )
    np.testing.assert_array_equal(batched, serial)
    assert len(omni.batches) == 1
    assert len(omni.batches[0]["video"]) == 3
    assert omni.decode_batch_sizes == [2, 1]
    # Multi-row prefix KV cache is populated once and reused on the second step and call.
    assert omni.prefixes == 1
    repeated = policy.generate_dynamics_batch(
        contexts, prompts, actions, seeds, history_actions=histories
    )
    np.testing.assert_array_equal(repeated, serial)
    assert omni.prefixes == 1

    with pytest.raises(ValueError, match="at least one"):
        policy.generate_dynamics_batch([], [], [], [])
    with pytest.raises(ValueError, match="prompts, actions, and seeds"):
        policy.generate_dynamics_batch(contexts, prompts[:2], actions, seeds)
    with pytest.raises(ValueError, match="uniform Cosmos context shape"):
        policy.generate_dynamics_batch(
            [image, contexts[0]],
            prompts[:2],
            actions[:2],
            seeds[:2],
            history_actions=[None, histories[0]],
        )
    with pytest.raises(ValueError, match="decode_batch_size"):
        policy.generate_dynamics_batch(
            contexts,
            prompts,
            actions,
            seeds,
            history_actions=histories,
            decode_batch_size=0,
        )


def test_official_edge_config_and_frozen_vae(tmp_path):
    pytest.importorskip("cosmos_framework")
    from safetensors.torch import save_file

    from rlinf.models.embodiment.cosmos3.edge_checkpoint import (
        load_edge_vae,
        official_edge_config,
    )

    transformer = tmp_path / "transformer"
    transformer.mkdir()
    (transformer / "config.json").write_text(
        json.dumps({"backbone_type": "cosmos3_edge_nemotron_dense"})
    )
    with pytest.raises(FileNotFoundError, match="bundled Edge VAE"):
        official_edge_config(tmp_path)
    vae_file = tmp_path / "vae/diffusion_pytorch_model.safetensors"
    vae_file.parent.mkdir()
    native = nn.Module()
    native.conv1 = nn.Linear(2, 1)
    exported = {
        "quant_conv.weight": torch.tensor([[2.0, 3.0]]),
        "quant_conv.bias": torch.tensor([4.0]),
    }
    save_file(exported, vae_file)
    config = official_edge_config(tmp_path).model["config"]
    assert config["vlm_config"]["tokenizer"]["tokenizer_type"] == str(tmp_path)
    assert config["tokenizer"]["vae_path"] is None
    assert config["action_gen"] and config["max_action_dim"] >= 10
    load_edge_vae(native, tmp_path)
    torch.testing.assert_close(native.conv1.weight, exported["quant_conv.weight"])
    torch.testing.assert_close(native.conv1.bias, exported["quant_conv.bias"])
    del exported["quant_conv.bias"]
    save_file(exported, vae_file)
    with pytest.raises(RuntimeError, match="Missing key"):
        load_edge_vae(native, tmp_path)


def test_official_wan_vae_parameter_layout():
    pytest.importorskip("cosmos_framework")
    from cosmos_framework.model.generator.tokenizers.wan2pt2_vae_4x16x16 import WanVAE_
    from diffusers import AutoencoderKLWan

    from rlinf.models.embodiment.cosmos3.edge_checkpoint import _native_vae_key

    with torch.device("meta"):
        native = WanVAE_()
        public = AutoencoderKLWan(
            base_dim=160,
            decoder_base_dim=256,
            z_dim=48,
            in_channels=12,
            out_channels=12,
            patch_size=2,
            is_residual=True,
            temperal_downsample=[False, True, True],
        )
    public_state = public.state_dict()
    mapped = {_native_vae_key(k): v.shape for k, v in public_state.items()}
    assert len(mapped) == len(public_state)
    assert mapped == {k: v.shape for k, v in native.state_dict().items()}
