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

"""Native Cosmos action diffusion with replayable Gaussian transition densities."""

from __future__ import annotations

import contextlib
import copy
import inspect
import json
import math
from collections import OrderedDict
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from threading import RLock
from typing import Any, Mapping
from weakref import WeakKeyDictionary

import numpy as np
import torch
from torch import nn

from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType
from rlinf.utils.nested_dict_process import cat_list_of_dict_tensor

_MODULE_TRAIN_FLAGS = {
    "action2llm": "train_action_input_projection",
    "llm2action": "train_action_output_projection",
    "action_modality_embed": "train_action_modality_embedding",
    "time_embedder": "train_time_embedder",
}
_DISPATCH_LOCKS = WeakKeyDictionary()
_LORA_PROJECTIONS = (
    "q_proj_moe_gen",
    "k_proj_moe_gen",
    "v_proj_moe_gen",
    "o_proj_moe_gen",
)


def _configure_wovr_lora(net: nn.Module, wovr_cfg: Mapping[str, Any]) -> None:
    """Attach native Cosmos adapters to the loaded, still-unsharded WAM backbone."""
    from cosmos_framework.utils.generator.lora import (
        LoraInjectedLinear,
        init_lora_weights_post_materialization,
    )

    rank = wovr_cfg.get("lora_rank", 16)
    alpha = wovr_cfg.get("lora_alpha", 32)
    for name, value in (("lora_rank", rank), ("lora_alpha", alpha)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")

    attention_layers = [
        module
        for module in net.language_model.modules()
        if any(hasattr(module, name) for name in _LORA_PROJECTIONS)
    ]
    if not attention_layers:
        raise ValueError("No generation Q/K/V/O projections in this Cosmos backbone")

    net.requires_grad_(False)
    for attention in attention_layers:
        for name in _LORA_PROJECTIONS:
            layer = getattr(attention, name, None)
            if not isinstance(layer, nn.Linear):
                raise ValueError(
                    f"Expected a linear Cosmos generation projection {name}"
                )
            if isinstance(layer, LoraInjectedLinear):
                if (
                    layer.lora_A.out_features != rank
                    or layer._lora_scale != alpha / rank
                ):
                    raise ValueError(
                        f"Checkpoint LoRA rank or alpha differs for {name}"
                    )
            else:
                # The native loader requires all checkpoint keys. Attach after loading
                # and materialize only A/B: to_empty on the wrapper would erase W.
                layer = LoraInjectedLinear(layer, rank, alpha)
                layer.lora_A.to_empty(device=layer.weight.device)
                layer.lora_B.to_empty(device=layer.weight.device)
                init_lora_weights_post_materialization(layer)
                setattr(attention, name, layer)
            layer.lora_A.requires_grad_(True)
            layer.lora_B.requires_grad_(True)


def _embed_distinct_timesteps(
    embed: Callable[[torch.Tensor], torch.Tensor], times: torch.Tensor
) -> torch.Tensor:
    """Use the SDK's single-timestep MLP for each distinct WAM noise level."""
    if times.numel() <= 1:
        return embed(times)
    unique, inverse = torch.unique(times, return_inverse=True)
    values = torch.cat([embed(t.reshape(1)) for t in unique.unbind()])
    return values[inverse]


def _enable_policy_gradients(net: nn.Module, model_cfg: Mapping[str, Any]) -> None:
    """Select the generation transformer and independently configured modules."""
    keys = model_cfg.get("keys_to_select", [])
    if (
        not isinstance(keys, Sequence)
        or isinstance(keys, str)
        or any(not isinstance(key, str) or not key for key in keys)
    ):
        raise ValueError(
            "keys_to_select must be a list of nonempty parameter substrings"
        )
    for flag in ("train_dit_backbone", *_MODULE_TRAIN_FLAGS.values()):
        if flag in model_cfg and not isinstance(model_cfg[flag], bool):
            raise ValueError(f"{flag} must be a boolean")

    train_dit = model_cfg.get("train_dit_backbone", True)
    missing_modules = {
        module for module, flag in _MODULE_TRAIN_FLAGS.items() if model_cfg.get(flag)
    }
    matched_keys = found_expert = has_trainable = False
    for name, parameter in net.named_parameters():
        selected = any(key in name for key in keys)
        matched_keys |= selected
        module = name.partition(".")[0]
        # Edge has an additional understanding-key norm used by generation.
        if module == "language_model" and (
            "moe_gen" in name or "k_norm_und_for_gen" in name
        ):
            enabled = train_dit
            found_expert |= "moe_gen" in name
        else:
            missing_modules.discard(module)
            flag = _MODULE_TRAIN_FLAGS.get(module)
            enabled = model_cfg.get(flag, selected) if flag else selected
        parameter.requires_grad_(enabled)
        has_trainable |= enabled

    if keys and not matched_keys:
        raise ValueError(f"No Cosmos network parameters match keys_to_select={keys}")
    if train_dit and not found_expert:
        raise ValueError(
            "No Cosmos DiT generation expert parameters found in the checkpoint"
        )
    if missing_modules:
        raise ValueError(f"Missing requested Cosmos modules: {sorted(missing_modules)}")
    if not has_trainable:
        raise ValueError(
            "No trainable Cosmos parameters selected; enable a training group or set keys_to_select"
        )


class _CachedPrefix:
    """Native MemoryState protocol: skip UND blocks, retain the ordinary attention dispatch."""

    def init(self, hidden_states, device):
        pass

    def read_for_layer(self, layer_idx):
        return None

    def is_gen_only(self):
        return True

    def requires_natten_metadata(self):
        return False


def _prefix_attention(prefix, index, dispatch, query, key, value, *args, **kwargs):
    """Restore the padded UND stream for the original dense or varlen dispatcher."""
    if index not in prefix:
        normalized = kwargs.get("packed_key_states_normalized")
        prefix[index] = (
            (key if normalized is None else normalized)["causal_seq"].detach().clone(),
            value["causal_seq"].detach().clone(),
            key["_num_causal_tokens"],
        )
        return dispatch(query, key, value, *args, **kwargs)

    keys, values, _ = prefix[index]
    empty_query = query["causal_seq"]
    query = dict(
        query, causal_seq=empty_query.new_zeros((keys.shape[0], *empty_query.shape[1:]))
    )
    key = dict(key, causal_seq=keys)
    value = dict(value, causal_seq=values)
    kwargs["packed_key_states_normalized"] = None
    output, stored = dispatch(query, key, value, *args, **kwargs)
    return dict(output, causal_seq=output["causal_seq"][:0]), stored


class Cosmos3WoVRPolicy(nn.Module, BasePolicy):
    """Train a Cosmos WAM policy and optionally use it for forward dynamics.

    WAM jointly denoises future video and actions, conditioned on the first
    frame. Each Euler step adds Gaussian exploration to the action channels.
    PPO scores this action transition conditional on the stored joint state.
    Model evaluation mode is used for both sampling and gradient recomputation
    so dropout does not change the behavior distribution.
    """

    _no_split_modules = ["MoTDecoderLayer", "PackedAttentionMoT", "Cosmos3VFMNetwork"]
    # DomainAwareLinear accesses its embedding weights without calling forward.
    _fsdp_wrap_embeddings = False

    def __init__(
        self,
        omni: nn.Module,
        *,
        num_action_chunks: int = 16,
        action_horizon: int | None = None,
        num_inference_steps: int = 30,
        rollout_batch_size: int = 1,
        decode_batch_size: int | None = None,
        raw_action_dim: int = 10,
        fps: int = 20,
        action_fps: float = 20.0,
        guidance_scale: float = 1.5,
        noise_std: float = 0.1,
        shift: float = 5.0,
        domain_name: str = "libero",
        action_view_point: str = "ego_view",
        camera_mode: str = "concat_view",
        eval_flow_ode: bool = False,
        image_size: tuple[int, int] = (192, 320),
        max_prompt_bytes: int = 4096,
        for_simulation: bool = False,
    ) -> None:
        super().__init__()
        if action_horizon is None:
            action_horizon = num_action_chunks
        for name, value in (
            ("num_action_chunks", num_action_chunks),
            ("action_horizon", action_horizon),
            ("num_inference_steps", num_inference_steps),
            ("rollout_batch_size", rollout_batch_size),
            ("fps", fps),
            ("max_prompt_bytes", max_prompt_bytes),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if decode_batch_size is not None and (
            type(decode_batch_size) is not int or decode_batch_size <= 0
        ):
            raise ValueError(
                f"decode_batch_size must be a positive integer or None, got {decode_batch_size!r}"
            )
        if num_action_chunks > action_horizon:
            raise ValueError("num_action_chunks must not exceed action_horizon")
        for name, value in (
            ("noise_std", noise_std),
            ("shift", shift),
            ("action_fps", action_fps),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive, got {value!r}")
        if not math.isfinite(guidance_scale) or guidance_scale < 0:
            raise ValueError("guidance_scale must be finite and nonnegative")
        if domain_name != "libero" or raw_action_dim != 10:
            raise ValueError("Cosmos WoVR requires native LIBERO 10D actions")
        if camera_mode not in ("image", "concat_view"):
            raise ValueError(f"Unknown Cosmos3 camera_mode {camera_mode!r}")
        if type(eval_flow_ode) is not bool:
            raise ValueError("eval_flow_ode must be a boolean")
        if int(omni.config.max_action_dim) < raw_action_dim:
            raise ValueError("Checkpoint action width is smaller than raw_action_dim")
        if not omni.config.action_gen:
            raise ValueError(
                "Checkpoint must enable action_gen: native Cosmos needs its action encoder "
                "for both policy generation and action-conditioned simulation"
            )
        if not getattr(omni.config, "vision_gen", True):
            raise ValueError(
                "Cosmos WAM and simulator checkpoints must enable vision_gen"
            )
        if not for_simulation and getattr(omni.config, "video_temporal_causal", False):
            raise ValueError("Cosmos WoVR requires a bidirectional action-policy model")
        temporal_factor = int(
            getattr(
                getattr(omni, "tokenizer_vision_gen", None),
                "temporal_compression_factor",
                1,
            )
        )
        if temporal_factor <= 0 or action_horizon % temporal_factor:
            raise ValueError(
                f"action_horizon must be divisible by the VAE temporal factor {temporal_factor}"
            )
        self.temporal_factor = temporal_factor
        spatial_factor = int(
            getattr(
                getattr(omni, "tokenizer_vision_gen", None),
                "spatial_compression_factor",
                16,
            )
        )
        patch_size = int(
            getattr(
                getattr(omni.config, "diffusion_expert_config", None),
                "patch_spatial",
                1,
            )
        )
        if spatial_factor <= 0 or patch_size <= 0:
            raise ValueError(
                "Checkpoint VAE spatial factor and patch size must be positive"
            )
        self.spatial_multiple = spatial_factor * patch_size
        self.omni = omni
        self.action_horizon = action_horizon
        self.num_action_chunks = num_action_chunks
        self.num_inference_steps = num_inference_steps
        self.rollout_batch_size = rollout_batch_size
        self.decode_batch_size = decode_batch_size
        self.raw_action_dim = raw_action_dim
        self.fps = fps
        self.action_fps = action_fps
        self.guidance_scale = guidance_scale
        self.noise_std = noise_std
        self.shift = float(shift)
        self.domain_name = domain_name
        self.action_view_point = action_view_point
        self.camera_mode = camera_mode
        self.eval_flow_ode = eval_flow_ode
        self.image_size = tuple(image_size)
        if len(self.image_size) != 2 or any(
            type(dim) is not int or dim <= 0 for dim in self.image_size
        ):
            raise ValueError("Expected positive Cosmos image_size [height,width]")
        self.max_prompt_bytes = max_prompt_bytes
        self.for_simulation = for_simulation
        self._text_prefixes = OrderedDict()
        self._prefix_weights = None
        if for_simulation:
            self.requires_grad_(False)
        self.eval()

    @property
    def device(self) -> torch.device:
        """Device on which the Cosmos network is materialized."""
        return next(self.omni.net.parameters()).device

    def _device_context(self):
        # Native Cosmos allocates some packed metadata on the current device.
        if self.device.type == "cpu":
            return contextlib.nullcontext()
        from rlinf.scheduler import Worker

        return Worker.torch_platform.device(self.device)

    def _apply(self, fn, recurse=True):
        self._text_prefixes.clear()
        result = super()._apply(fn, recurse=recurse)
        # Native inference allocates from these dictionaries after offload/onload.
        for module in self.omni.modules():
            for name in ("tensor_kwargs", "tensor_kwargs_fp32"):
                options = getattr(module, name, None)
                if isinstance(options, dict):
                    options["device"] = self.device
        # The Wan tokenizer is an ABC wrapper, outside nn.Module's recursion.
        tokenizer = getattr(self.omni, "tokenizer_vision_gen", None)
        vae = getattr(tokenizer, "model", None)
        vae_network = getattr(vae, "model", None)
        if not isinstance(tokenizer, nn.Module) and isinstance(vae_network, nn.Module):
            vae_network.to(device=self.device)
            vae.device = self.device
            vae.scale = tuple(value.to(self.device) for value in vae.scale)
            decoder = getattr(tokenizer, "_decoder_override", None)
            if isinstance(decoder, nn.Module):
                decoder.to(device=self.device)
        elif (
            not isinstance(tokenizer, nn.Module)
            and isinstance(vae, nn.Module)
            and getattr(tokenizer, "temporal_compression_factor", 1) > 1
        ):
            vae.to(device=self.device)
        return result

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        raise NotImplementedError(
            "Cosmos WoVR currently requires actor.fsdp_config.gradient_checkpointing=false"
        )

    @classmethod
    def from_pretrained(
        cls, model_cfg: Mapping[str, Any], *, for_simulation: bool = False
    ) -> Cosmos3WoVRPolicy:
        """Load native exported Cosmos weights without resetting action heads.

        ``model_path`` is a local native/HF or diffusers checkpoint directory.
        Official Edge uses the SDK's bundled architecture. ``native_config_path``
        can supply a separate native config for other Diffusers exports.
        ``sft_weights_path`` can supply RLinf's online SFT network tensors from
        ``full_weights.pt`` before any trainable LoRA layers are attached.
        ``train_dit_backbone`` enables the diffusion expert by default.
        The action projections, modality embedding and time embedding have independent
        train flags. Explicit flags take precedence over ``keys_to_select``.
        ``for_simulation`` freezes all weights and also accepts causal dynamics
        models; native action conditioning still requires ``action_gen=true``.
        """
        from cosmos_framework.configs.base.defaults.compile import CompileConfig
        from cosmos_framework.configs.base.defaults.parallelism import ParallelismConfig
        from cosmos_framework.inference.model import Cosmos3OmniConfig, Cosmos3OmniModel

        from rlinf.scheduler import Worker

        checkpoint = Path(str(model_cfg["model_path"])).expanduser().resolve()
        config_path = (
            Path(str(model_cfg.get("native_config_path") or checkpoint / "config.json"))
            .expanduser()
            .resolve()
        )
        if not checkpoint.is_dir() or not config_path.is_file():
            raise FileNotFoundError(
                f"Expected checkpoint directory {checkpoint} and native config {config_path}"
            )
        if (checkpoint / "hf_quant_config.json").exists():
            raise ValueError("Cosmos WoVR requires unquantized trainable weights")
        config = Cosmos3OmniConfig.from_json_file(str(config_path))
        official_edge = not config.model and not model_cfg.get("native_config_path")
        if official_edge:
            from rlinf.models.embodiment.cosmos3.edge_checkpoint import (
                official_edge_config,
            )

            config = official_edge_config(checkpoint)
        elif not config.model:
            raise ValueError(f"Expected a native Cosmos model config in {config_path}")
        requested_device = model_cfg.get("device")
        device = (
            torch.device(requested_device)
            if requested_device is not None
            else torch.device(
                Worker.torch_device_type, Worker.torch_platform.current_device()
            )
        )
        if device.type != Worker.torch_device_type:
            raise ValueError(
                f"Requested device {device} differs from accelerator {Worker.torch_device_type}"
            )
        with Worker.torch_platform.device(device):
            loaded = Cosmos3OmniModel.from_pretrained_dcp(
                checkpoint,
                config=config,
                parallelism_config=ParallelismConfig(
                    enable_inference_mode=True,
                    data_parallel_shard_degree=1,
                    data_parallel_replicate_degree=-1,
                    context_parallel_shard_degree=1,
                    cfg_parallel_shard_degree=1,
                ),
                compile_config=CompileConfig(enabled=False, use_cuda_graphs=False),
            )
        omni = loaded.model
        if official_edge:
            from rlinf.models.embodiment.cosmos3.edge_checkpoint import load_edge_vae

            load_edge_vae(omni.tokenizer_vision_gen.model.model, checkpoint)
        from rlinf.models.embodiment.cosmos3 import (
            _promote_scalar_params_to_1d,
            load_online_sft_weights,
        )

        _promote_scalar_params_to_1d(omni)
        if sft_path := model_cfg.get("sft_weights_path"):
            load_online_sft_weights(omni.net, sft_path)
        omni.requires_grad_(False)
        wovr_cfg = model_cfg.get("wovr", {})
        if wovr_cfg.get("lora_enabled", False):
            if model_cfg.get("is_lora", False):
                raise ValueError("Choose native wovr.lora_enabled or generic is_lora")
            _configure_wovr_lora(omni.net, wovr_cfg)
        elif not for_simulation:
            _enable_policy_gradients(omni.net, model_cfg)
        if not for_simulation:
            # Uniform rollout timesteps use a one-row MLP in the native SDK.
            # Apply the same kernel to mixed actor timesteps, with gradients and
            # original parameter names preserved for FSDP and weight sync.
            time_embedder = getattr(omni.net, "time_embedder", None)
            if time_embedder is not None:
                time_embedder.forward = partial(
                    _embed_distinct_timesteps, time_embedder.forward
                )
        options = {
            key: model_cfg[key]
            for key in (
                "num_action_chunks",
                "action_horizon",
                "num_inference_steps",
                "rollout_batch_size",
                "decode_batch_size",
                "raw_action_dim",
                "fps",
                "action_fps",
                "guidance_scale",
                "noise_std",
                "shift",
                "domain_name",
                "action_view_point",
                "camera_mode",
                "eval_flow_ode",
                "image_size",
                "max_prompt_bytes",
            )
            if key in model_cfg
        }
        return cls(omni, for_simulation=for_simulation, **options)

    def prepare_sft_batch(self, samples: list[dict]) -> dict[str, Any]:
        """Pack PACE forward-dynamics or LIBERO WAM samples for native SFT."""
        batches = []
        for sample in samples:
            if sample.get("mode") == "wam":
                video = sample["video"].detach().cpu().permute(1, 2, 3, 0).numpy()
                batch = self._build_batch(
                    video[:1],
                    sample["ai_caption"],
                    sample["action"],
                    future_frames=video[1:],
                    mode="wam",
                    fps=int(sample["conditioning_fps"]),
                    viewpoint=sample["viewpoint"],
                )
            else:
                history = sample["history_actions"]
                batch = self._build_batch(
                    sample["context"],
                    sample["task"],
                    sample["actions"],
                    history_actions=history if len(history) else None,
                    future_frames=sample["future"],
                )
            with torch.no_grad():
                tokens = self.omni.tokenize_text(batch[self.omni.input_caption_key][0])
            batch["text_token_ids"] = [[tokens[0]]]
            batches.append(batch)
        return batches[0] if len(batches) == 1 else cat_list_of_dict_tensor(batches)

    def _build_batch(
        self,
        image: np.ndarray,
        prompt: str,
        actions: torch.Tensor | None = None,
        *,
        history_actions: torch.Tensor | None = None,
        future_frames: np.ndarray | None = None,
        mode: str | None = None,
        fps: int | None = None,
        viewpoint: str | None = None,
    ) -> dict[str, Any]:
        from cosmos_framework.data.generator.action.utils.action_processing import (
            ActionProcessingRecord,
            make_batched_action_processing_fields,
            pad_action_to_max_dim,
        )
        from cosmos_framework.data.generator.action.utils.domain_utils import (
            get_domain_id,
        )
        from cosmos_framework.data.generator.action.utils.json_formatter import (
            ActionPromptJsonFormatter,
        )
        from cosmos_framework.data.generator.action.utils.transforms import (
            build_sequence_plan_from_mode,
        )

        context = np.asarray(image)
        if context.ndim == 3:
            context = context[None]
        if context.dtype != np.uint8 or context.ndim != 4 or context.shape[-1] != 3:
            raise ValueError("Expected RGB uint8 context [frames,height,width,3]")
        context_length, height, width, _ = context.shape
        if (
            min(height, width) <= 0
            or height % self.spatial_multiple
            or width % self.spatial_multiple
        ):
            raise ValueError(
                f"Cosmos canvas dimensions must be positive multiples of {self.spatial_multiple}"
            )
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Expected a nonempty task prompt")
        mode = mode or ("forward_dynamics" if actions is not None else "wam")
        dynamics = mode == "forward_dynamics"
        if history_actions is None:
            if context_length != 1:
                raise ValueError("Multi-frame Cosmos context requires history actions")
        else:
            if not dynamics or context_length != 1 + self.temporal_factor:
                raise ValueError(
                    "Cosmos dynamics require one reference plus a VAE block"
                )
            history_actions = torch.as_tensor(history_actions).detach().float().cpu()
            if history_actions.shape != (context_length - 1, self.raw_action_dim):
                raise ValueError(
                    "Expected one native Cosmos action per context transition"
                )
        frames = self.action_horizon + context_length
        prefix = torch.from_numpy(context.copy()).permute(3, 0, 1, 2)
        if future_frames is None:
            target = prefix[:, -1:].expand(-1, self.action_horizon, -1, -1)
        else:
            expected = (self.action_horizon, height, width, 3)
            if (
                actions is None
                or future_frames.shape != expected
                or future_frames.dtype != np.uint8
            ):
                raise ValueError(
                    f"Expected RGB targets of shape {expected} and aligned actions"
                )
            target = torch.from_numpy(future_frames.copy()).permute(3, 0, 1, 2)
        video = torch.cat((prefix, target), dim=1)
        if actions is None:
            actions = torch.zeros(self.action_horizon, self.raw_action_dim)
        actions = torch.as_tensor(actions).detach().float().cpu()
        if actions.shape != (self.action_horizon, self.raw_action_dim):
            raise ValueError(
                f"Expected actions {(self.action_horizon, self.raw_action_dim)}, got {actions.shape}"
            )
        if history_actions is not None:
            actions = torch.cat((history_actions, actions))
        if not torch.isfinite(actions).all():
            raise ValueError("Actions must be finite")
        padded_actions = pad_action_to_max_dim(actions, self.omni.config.max_action_dim)
        size = torch.tensor([height, width, height, width], dtype=torch.long)
        conditioning_fps = torch.tensor(self.fps if fps is None else fps)
        formatter = ActionPromptJsonFormatter()
        caption = formatter(
            {
                "viewpoint": viewpoint or self.action_view_point,
                "ai_caption": prompt,
                "video": video,
                "video_num_frames": frames,
                "action": padded_actions,
                "conditioning_fps": conditioning_fps,
                "image_size": size,
            }
        )[formatter.caption_key]
        record = ActionProcessingRecord(
            raw_action_dim=self.raw_action_dim, action_normalizer=None
        )
        plan = build_sequence_plan_from_mode(
            mode=mode, video_length=frames, action_length=len(actions), has_text=True
        )
        if history_actions is not None:
            plan.condition_frame_indexes_vision = [0, 1]
        return {
            self.omni.input_video_key: [[video]],
            self.omni.input_caption_key: [
                json.dumps(caption) if isinstance(caption, dict) else caption
            ],
            "action": [[padded_actions]],
            **make_batched_action_processing_fields(record, 1),
            "mode": [mode],
            "prompt": [prompt],
            "conditioning_fps": [conditioning_fps],
            "conditioning_fps_action": [
                torch.tensor(self.action_fps if fps is None else float(fps))
            ],
            "image_size": size.unsqueeze(0).to(self.device),
            "domain_id": [torch.tensor(get_domain_id(self.domain_name))],
            "sequence_plan": [plan],
        }

    @torch.no_grad()
    def _prepare(
        self,
        images: np.ndarray,
        prompts: list[str],
        seeds: list[int],
        *,
        record: dict[str, torch.Tensor] | None = None,
        vision_latent: torch.Tensor | None = None,
    ) -> tuple:
        if self.for_simulation:
            raise ValueError(
                "A simulator-only Cosmos model cannot sample or score policy actions"
            )
        samples = [
            self._build_batch(image, prompt)
            for image, prompt in zip(images, prompts, strict=True)
        ]
        # Concatenate the outer batch axis, preserving each sample's list of streams.
        batch = samples[0] if len(samples) == 1 else cat_list_of_dict_tensor(samples)
        omni = self.omni
        encode = getattr(omni, "_encode_vision_item", None)
        tokenizer = getattr(omni, "tokenizer_vision_gen", None)
        vae = (
            tokenizer
            if isinstance(tokenizer, nn.Module)
            else getattr(tokenizer, "model", None)
        )
        if not isinstance(vae, nn.Module):
            vae = getattr(vae, "model", None)
        captured = []
        encoded_rows = 0
        if (
            (vision_latent is not None or record is not None)
            and callable(encode)
            and getattr(tokenizer, "temporal_compression_factor", 1) > 1
            and not getattr(tokenizer, "_keep_encoder_cache", False)
            and isinstance(vae, nn.Module)
            and not vae.training
            and not any(parameter.requires_grad for parameter in vae.parameters())
        ):
            omni = copy.copy(omni)

            def encode_item(state, *, num_views):
                nonlocal encoded_rows
                row = encoded_rows
                encoded_rows += 1
                if vision_latent is not None and row < len(seeds):
                    return vision_latent[row].detach().to(self.device)
                latent = encode(state, num_views=num_views)
                if record is not None:
                    captured.append(latent.detach().cpu())
                return latent

            omni._encode_vision_item = encode_item
        with self._device_context():
            prepared = omni._prepare_inference_data(
                batch, seed=seeds, has_negative_prompt=False
            )
        if (
            vision_latent is not None
            and omni is not self.omni
            and encoded_rows != len(seeds)
        ):
            return self._prepare(images, prompts, seeds)
        if (
            captured
            and len(captured) == len(seeds)
            and all(latent.shape == captured[0].shape for latent in captured)
        ):
            record["vision_latent"] = torch.stack(captured)
        plans, clean, _, _, noise, _, masks, has_actions = prepared
        if len(plans) != len(seeds) or not has_actions or len(noise) != len(seeds):
            raise ValueError("Expected one Cosmos action-policy sample per observation")
        if clean.x0_tokens_action is None or len(clean.x0_tokens_action) != len(seeds):
            raise ValueError("Cosmos policy sample is missing action tokens")
        shape = (self.action_horizon, self.omni.config.max_action_dim)
        for tokens in clean.x0_tokens_action:
            if tokens.shape != shape:
                raise ValueError(f"Unexpected Cosmos action token shape {tokens.shape}")
        action_size = math.prod(shape)
        vision_mask, action_mask = torch.stack(masks).split(
            [noise[0].numel() - action_size, action_size], dim=-1
        )
        if not ((vision_mask == 1).any(dim=1) & (vision_mask == 0).any(dim=1)).all():
            raise ValueError(
                "Cosmos WAM requires both observed and future vision tokens"
            )
        if not torch.all(action_mask == 0):
            raise ValueError("Cosmos WoVR policy must predict every action token")
        return prepared

    def _action_view(self, state: torch.Tensor) -> torch.Tensor:
        """Native LIBERO channels in a packed Cosmos [vision | padded action] state."""
        width = self.omni.config.max_action_dim
        actions = state[..., -self.action_horizon * width :]
        return actions.unflatten(-1, (self.action_horizon, width))[
            ..., : self.raw_action_dim
        ]

    def _schedule(self) -> torch.Tensor:
        time = torch.linspace(1.0, 0.0, self.num_inference_steps + 1)
        return self.shift * time / (1 + (self.shift - 1) * time)

    def _velocity_fn(self):
        """Reuse frozen UND projections without changing the packed GEN attention kernel.

        The SDK's request-local memory owns its CFG branches. For a multi-row
        policy batch we cache the whole two-way pack instead, never transplanting
        per-row memory across different attention segments.
        """
        omni = self.omni
        predict = omni._get_velocity
        eligible = getattr(omni, "_can_reuse_inference_text_kv", None)
        can_pack = getattr(omni, "_can_reuse_inference_pack_templates", None)
        language = getattr(omni.net, "language_model", None)
        layers = getattr(getattr(language, "model", None), "layers", None)
        if (
            not callable(eligible)
            or not callable(can_pack)
            or not layers
            or "memory" not in inspect.signature(predict).parameters
        ):
            return predict
        try:
            from cosmos_framework.model.generator.mot.attention import (
                dispatch_attention,
            )
        except ImportError:
            return predict
        attentions = [getattr(layer, "self_attn", None) for layer in layers]
        attentions = [
            getattr(attn, "_fsdp_wrapped_module", attn) for attn in attentions
        ]
        if any(
            getattr(attn, "dispatch_attention_fn", None) is not dispatch_attention
            for attn in attentions
        ):
            return predict
        if (
            torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        ):
            from rlinf.hybrid_engines.fsdp import FSDP, FSDPModule

            for layer, attention in zip(layers, attentions, strict=True):
                if any(
                    isinstance(module, (FSDP, FSDPModule))
                    for module in layer.modules()
                    if module not in (layer, layer.self_attn, attention)
                ):
                    return predict
        parameters = [
            param
            for name, param in language.named_parameters()
            if "moe_gen" not in name
        ]
        tensors = parameters + list(language.buffers())
        if (
            torch.is_grad_enabled() and any(param.requires_grad for param in parameters)
        ) or any(tensor.is_inference() for tensor in tensors):
            self._text_prefixes.clear()
            return predict
        signature = [
            (id(tensor), tensor._version, tensor.dtype, tensor.device)
            for tensor in tensors
        ]
        if signature != self._prefix_weights:
            self._text_prefixes.clear()
            self._prefix_weights = signature

        def cached(**kwargs):
            memory = kwargs.get("memory")
            clean = kwargs["gen_data_clean"]
            plans = kwargs["sequence_plans"]
            if memory is not None and (
                len(plans) != 1
                or memory.is_gen_only()
                or getattr(memory, "prefill", False)
                or getattr(memory, "_prepare", None) is not None
            ):
                return predict(**kwargs)
            reuse_pack = can_pack(plans, clean)
            if len(plans) == 1:
                supported = eligible(
                    plans,
                    clean,
                    reuse_pack_templates=reuse_pack,
                    has_velocity_postprocess=False,
                )
            else:
                supported = (
                    reuse_pack
                    and clean.batch_size == len(plans)
                    and getattr(omni.config, "joint_attn_implementation", None)
                    == "two_way"
                    and not getattr(omni.parallel_dims, "cp_enabled", False)
                    and clean.num_vision_items_per_sample is None
                )
            if not supported:
                return predict(**kwargs)
            device_type = self.device.type
            key = (
                tuple(tuple(tokens) for tokens in kwargs["text_tokens"]),
                kwargs.get("skip_text_tokens", False),
                kwargs["has_noisy_actions"],
                clean.is_image_batch,
                tuple(latent.shape for latent in clean.x0_tokens_vision),
                tuple(
                    (
                        tuple(plan.condition_frame_indexes_vision),
                        tuple(plan.condition_frame_indexes_action),
                        plan.action_start_frame_offset,
                    )
                    for plan in plans
                ),
                self.action_horizon,
                self.fps,
                self.action_fps,
                torch.is_grad_enabled(),
                torch.is_inference_mode_enabled(),
                torch.get_float32_matmul_precision(),
                torch.get_autocast_dtype(device_type)
                if torch.is_autocast_enabled(device_type)
                else None,
            )
            prefix = self._text_prefixes.get(key)
            hit = prefix is not None
            if not hit:
                prefix = {}
            with contextlib.ExitStack() as stack:
                for index, attention in enumerate(attentions):
                    dispatch = attention.dispatch_attention_fn
                    stack.callback(
                        setattr, attention, "dispatch_attention_fn", dispatch
                    )
                    attention.dispatch_attention_fn = partial(
                        _prefix_attention, prefix, index, dispatch
                    )
                if hit:
                    kwargs["memory"] = _CachedPrefix()
                result = predict(**kwargs)
            if hit:
                self._text_prefixes.move_to_end(key)
                if memory is not None:
                    for index, (keys, values, length) in prefix.items():
                        memory.write_for_layer(
                            index,
                            (None, None, keys[None, :length], values[None, :length]),
                        )
            elif len(prefix) == len(layers):
                self._text_prefixes[key] = prefix
                if len(self._text_prefixes) > 4:
                    self._text_prefixes.popitem(last=False)
            return result

        return cached

    def _velocity(
        self,
        prepared: tuple,
        states: torch.Tensor,
        sigma: float | torch.Tensor,
        velocity_fn=None,
    ) -> torch.Tensor:
        plans, clean, tokens, uncond_tokens, _, _, _, has_actions = prepared
        batch_size = len(plans)
        # Native BF16 kernels can round a singleton differently from a packed
        # sequence. A second independent attention segment keeps tail batches
        # on the multi-sample path. Only the real row contributes to the loss.
        if batch_size == 1 and hasattr(self.omni, "_duplicate_gen_data_clean"):
            clean = self.omni._duplicate_gen_data_clean(clean)
            plans, tokens, uncond_tokens = plans * 2, tokens * 2, uncond_tokens * 2
            states = states.expand(2, -1)
        sigma = torch.as_tensor(sigma, dtype=torch.float32, device=self.device)
        timestep = sigma.expand(len(plans)).reshape(-1, 1) * (
            self.omni.config.rectified_flow_inference_config.num_train_timesteps
        )

        velocity_fn = velocity_fn or self._velocity_fn()

        def predict(text: list[list[int]]) -> torch.Tensor:
            with (
                self._device_context(),
                _DISPATCH_LOCKS.setdefault(self.omni.net, RLock()),
            ):
                result = velocity_fn(
                    net=self.omni.net,
                    noise_x=list(states.unbind()),
                    timestep=timestep,
                    text_tokens=text,
                    sequence_plans=plans,
                    gen_data_clean=clean,
                    has_noisy_actions=has_actions,
                )
            if batch_size == 1:
                return result[0].float().unsqueeze(0)
            return torch.stack(result).float()

        conditional = predict(tokens)
        if self.guidance_scale == 1:
            return conditional
        unconditional = predict(uncond_tokens)
        return unconditional + self.guidance_scale * (conditional - unconditional)

    @torch.no_grad()
    def sample_flow_ode(
        self, images: np.ndarray, prompts: list[str], seeds: list[int]
    ) -> torch.Tensor:
        """Integrate the WAM velocity from seeded latents with the WoVR time grid."""
        prepared = self._prepare(images, prompts, seeds)
        state = torch.stack(prepared[4])
        schedule = self._schedule().tolist()
        velocity_fn = self._velocity_fn()
        for sigma, next_sigma in zip(schedule[:-1], schedule[1:], strict=True):
            state = state - (sigma - next_sigma) * self._velocity(
                prepared, state, sigma, velocity_fn
            )
        if not torch.isfinite(state).all():
            raise FloatingPointError("Cosmos WAM generated nonfinite video or actions")
        return self._action_view(state).cpu().contiguous()

    @torch.no_grad()
    def _sample_transitions(
        self,
        images: np.ndarray,
        prompts: list[str],
        seeds: list[int],
        selected_steps: list[int],
    ) -> dict[str, torch.Tensor]:
        """Run each WAM step for the batch and retain one transition per sample."""
        record = {}
        prepared = self._prepare(images, prompts, seeds, record=record)
        state = torch.stack(prepared[4])
        # Each sample retains its exploration stream when the rollout batch size changes.
        generators = [
            torch.Generator(device=self.device).manual_seed(seed + 1) for seed in seeds
        ]
        schedule = self._schedule().tolist()
        before = torch.empty_like(state)
        after = state.new_empty(
            (len(seeds), self.num_action_chunks, self.raw_action_dim)
        )
        logprobs = torch.empty_like(after)
        velocity_fn = self._velocity_fn()
        for step, (sigma, next_sigma) in enumerate(
            zip(schedule[:-1], schedule[1:], strict=True)
        ):
            rows = [
                row for row, selected in enumerate(selected_steps) if selected == step
            ]
            if rows:
                before[rows] = state[rows]
            dt = sigma - next_sigma
            # The SDK zeros velocities for the observed frame and action padding.
            state = state - dt * self._velocity(prepared, state, sigma, velocity_fn)
            mean = self._action_view(state)
            std = self.noise_std * math.sqrt(dt)
            noise = torch.stack(
                [
                    torch.randn(
                        mean.shape[1:],
                        device=self.device,
                        dtype=torch.float32,
                        generator=generator,
                    )
                    for generator in generators
                ]
            )
            action = mean + std * noise
            if rows:
                executed = action[rows, : self.num_action_chunks]
                after[rows] = executed
                logprobs[rows] = torch.distributions.Normal(
                    mean[rows, : self.num_action_chunks], std
                ).log_prob(executed)
            mean.copy_(action)
        if not torch.isfinite(state).all():
            raise FloatingPointError("Cosmos WAM generated nonfinite video or actions")
        return {
            **record,
            "actions": self._action_view(state).cpu().contiguous(),
            "state_before": before.cpu(),
            "state_after": after.cpu(),
            "prev_logprobs": logprobs.cpu(),
        }

    def forward(self, forward_type=ForwardType.DEFAULT, **kwargs):
        return BasePolicy.forward(self, forward_type=forward_type, **kwargs)

    def default_forward(
        self,
        forward_inputs: dict[str, torch.Tensor],
        compute_logprobs: bool = True,
        compute_entropy: bool = False,
        compute_values: bool = False,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        """Replay one stored Gaussian transition per sample for RLinf's RL loss.

        Log densities are [batch,num_action_chunks,10]. Standard ``action_level`` loss
        preprocessing sums channels and applies the environment's horizon mask.
        The density is conditional on the stored video and action latents.
        """
        if compute_values:
            raise ValueError("Cosmos WoVR has no value head; use GRPO advantages")
        self.eval()
        required = {
            "image",
            "prompt_bytes",
            "prompt_length",
            "seed",
            "denoise_index",
            "state_before",
            "state_after",
            "action",
        }
        if "vision_latent" in forward_inputs:
            required.add("vision_latent")
        if required - forward_inputs.keys():
            raise ValueError(
                f"Missing Cosmos forward inputs: {required - forward_inputs.keys()}"
            )
        if any(not isinstance(forward_inputs[key], torch.Tensor) for key in required):
            raise TypeError("Cosmos forward inputs must contain only tensors")
        batch_size = forward_inputs["image"].shape[0]
        if batch_size == 0 or any(
            forward_inputs[key].shape[0] != batch_size for key in required
        ):
            raise ValueError(
                "Cosmos forward inputs must have the same nonempty batch axis"
            )
        expected = (batch_size, self.num_action_chunks, self.raw_action_dim)
        if forward_inputs["state_after"].shape != expected:
            raise ValueError(f"Expected state_after shape {expected}")
        if forward_inputs["state_before"].ndim != 2:
            raise ValueError(
                "Expected state_before to contain a flat WAM state per sample"
            )
        for key in ("state_before", "state_after"):
            if forward_inputs[key].dtype != torch.float32:
                raise ValueError(
                    "Denoising states must retain float32; disable FSDP cast_forward_inputs"
                )
        if forward_inputs["prompt_bytes"].shape != (batch_size, self.max_prompt_bytes):
            raise ValueError("Cosmos prompt byte width differs from max_prompt_bytes")
        steps = forward_inputs["denoise_index"].reshape(batch_size).to(self.device)
        if ((steps < 0) | (steps >= self.num_inference_steps)).any():
            raise ValueError("denoise_index must address a stored transition")
        # Match the sampler's Python-float interval and scale before FP32 arithmetic.
        schedule = self._schedule().to(device=self.device, dtype=torch.float64)
        sigma = schedule[steps]
        dt = (sigma - schedule[steps + 1]).view(-1, 1, 1)
        std = (self.noise_std * dt.sqrt()).float()
        result = {}
        if compute_logprobs:
            lengths = forward_inputs["prompt_length"].reshape(batch_size).tolist()
            if not all(0 < length <= self.max_prompt_bytes for length in lengths):
                raise ValueError("Invalid Cosmos prompt length")
            encoded = forward_inputs["prompt_bytes"].detach().cpu().numpy()
            prompts = [
                row[:length].tobytes().decode("utf-8")
                for row, length in zip(encoded, lengths, strict=True)
            ]
            prepared = self._prepare(
                forward_inputs["image"].detach().cpu().numpy(),
                prompts,
                forward_inputs["seed"].reshape(batch_size).tolist(),
                vision_latent=forward_inputs.get("vision_latent"),
            )
            before = forward_inputs["state_before"].detach().to(self.device)
            after = forward_inputs["state_after"].detach().to(self.device)
            if any(state.numel() != before.shape[1] for state in prepared[4]):
                raise ValueError(
                    "Stored WAM state shape differs from the prepared sample"
                )
            velocity = self._velocity(prepared, before, sigma.float())
            mean = self._action_view(before) - dt.float() * self._action_view(velocity)
            result["logprobs"] = torch.distributions.Normal(
                mean[:, : self.num_action_chunks], std
            ).log_prob(after)
        if compute_entropy:
            result["entropy"] = (
                torch.distributions.Normal(0.0, std).entropy().expand(expected)
            )
        return result

    @torch.no_grad()
    def predict_action_batch(
        self,
        env_obs: dict[str, Any],
        mode: str = "train",
        *,
        return_full_horizon: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Sample actions and tensor-only transition records for rollout workers.

        Uniformly selecting a denoising step gives an unbiased estimate of the
        mean transition-factor surrogate used by the standard clipped RL loss.
        Seeds and selected steps are carried to the actor for exact replay.
        The Cosmos forward-dynamics simulator conditions on the full plan;
        LIBERO and GRPO consume its first num_action_chunks actions.
        """
        from rlinf.models.embodiment.cosmos3.closed_loop_io import (
            augment_prompt,
            prepare_libero_canvases,
        )

        if mode not in ("train", "eval"):
            raise ValueError(f"Expected train or eval mode, got {mode!r}")
        images = torch.as_tensor(env_obs["main_images"]).detach().cpu()
        tasks = env_obs["task_descriptions"]
        if images.ndim != 4 or images.shape[-1] != 3 or images.dtype != torch.uint8:
            raise ValueError("Expected main_images uint8 [batch,height,width,3]")
        batch_size = images.shape[0]
        if batch_size == 0 or len(tasks) != batch_size:
            raise ValueError(
                "Expected one task description for each nonempty observation"
            )
        # WorldModelEnv already supplies a composed canvas. LiberoEnv supplies
        # separate cameras; save their composed pixels for exact actor replay.
        if (
            self.camera_mode == "concat_view"
            and env_obs.get("wrist_images") is not None
        ):
            wrist = torch.as_tensor(env_obs["wrist_images"]).detach().cpu()
            height, width = self.image_size
            images = torch.from_numpy(
                prepare_libero_canvases(images.numpy(), wrist.numpy(), width, height)
            )
        prompts = [augment_prompt(task, camera_mode=self.camera_mode) for task in tasks]
        seeds = (
            env_obs.get("policy_seeds")
            if mode == "eval" and self.eval_flow_ode
            else None
        )
        if seeds is None:
            seeds = torch.randint(0, 2**31 - 1, (batch_size,), dtype=torch.long)
        elif (
            not isinstance(seeds, torch.Tensor)
            or seeds.shape != (batch_size,)
            or seeds.dtype != torch.int64
            or ((seeds < 0) | (seeds >= 2**31)).any()
        ):
            raise ValueError(
                "Expected one nonnegative 31-bit policy seed per environment"
            )
        self.eval()
        if mode == "eval" and self.eval_flow_ode:
            batches = []
            for start in range(0, batch_size, self.rollout_batch_size):
                rows = slice(start, start + self.rollout_batch_size)
                batches.append(
                    self.sample_flow_ode(
                        images[rows].numpy(), prompts[rows], seeds[rows].tolist()
                    )
                )
            actions = torch.cat(batches)
            if not return_full_horizon:
                actions = actions[:, : self.num_action_chunks].contiguous()
            return actions, {
                "prev_logprobs": None,
                "prev_values": None,
                "forward_inputs": {},
            }
        encoded = [prompt.encode("utf-8") for prompt in prompts]
        if any(len(value) > self.max_prompt_bytes for value in encoded):
            raise ValueError(
                "Task prompt exceeds max_prompt_bytes; increase it on actor and rollout"
            )
        prompt_bytes = torch.zeros(
            (batch_size, self.max_prompt_bytes), dtype=torch.uint8
        )
        prompt_length = torch.tensor(
            [len(value) for value in encoded], dtype=torch.long
        )
        for row, value in enumerate(encoded):
            prompt_bytes[row, : len(value)] = torch.tensor(
                list(value), dtype=torch.uint8
            )
        indices = torch.randint(
            self.num_inference_steps, (batch_size,), dtype=torch.long
        )
        batches = []
        for start in range(0, batch_size, self.rollout_batch_size):
            rows = slice(start, start + self.rollout_batch_size)
            batches.append(
                self._sample_transitions(
                    images[rows].numpy(),
                    prompts[rows],
                    seeds[rows].tolist(),
                    indices[rows].tolist(),
                )
            )
        latents = [batch.pop("vision_latent", None) for batch in batches]
        vision = {}
        if latents[0] is not None and all(
            latent is not None
            and latent.shape[1:] == latents[0].shape[1:]
            and latent.dtype == latents[0].dtype
            for latent in latents
        ):
            vision["vision_latent"] = (
                latents[0] if len(latents) == 1 else torch.cat(latents)
            )
        rollout = batches[0] if len(batches) == 1 else cat_list_of_dict_tensor(batches)
        actions = rollout["actions"]
        executed = actions[:, : self.num_action_chunks].contiguous()
        return actions if return_full_horizon else executed, {
            "prev_logprobs": rollout["prev_logprobs"],
            "prev_values": None,
            "forward_inputs": {
                "image": images.clone(),
                **vision,
                "prompt_bytes": prompt_bytes,
                "prompt_length": prompt_length,
                "seed": seeds,
                "denoise_index": indices,
                "state_before": rollout["state_before"],
                "state_after": rollout["state_after"],
                "action": executed.flatten(1),
            },
        }

    @torch.no_grad()
    def generate_dynamics_batch(
        self,
        images: Sequence[np.ndarray],
        prompts: Sequence[str],
        actions: Sequence[torch.Tensor | np.ndarray],
        seeds: Sequence[int],
        *,
        history_actions: Sequence[torch.Tensor | None] | None = None,
        decode_batch_size: int | None = None,
    ) -> np.ndarray:
        """Generate a batch of uint8 clips [B,T,H,W,3] with context and future frames."""
        batch_size = len(images)
        if batch_size == 0:
            raise ValueError("Expected at least one Cosmos dynamics sample")
        if (
            len(prompts) != batch_size
            or len(actions) != batch_size
            or len(seeds) != batch_size
        ):
            raise ValueError(
                f"Expected {batch_size} prompts, actions, and seeds, "
                f"got {len(prompts)}, {len(actions)}, {len(seeds)}"
            )
        if history_actions is None:
            histories: list[torch.Tensor | None] = [None] * batch_size
        else:
            if len(history_actions) != batch_size:
                raise ValueError(
                    f"Expected {batch_size} history_actions entries, got {len(history_actions)}"
                )
            histories = list(history_actions)
        chunk_size = (
            self.decode_batch_size if decode_batch_size is None else decode_batch_size
        )
        if chunk_size is not None and (type(chunk_size) is not int or chunk_size <= 0):
            raise ValueError(
                f"decode_batch_size must be a positive integer or None, got {chunk_size!r}"
            )

        self.eval()
        samples = []
        expected_context: tuple[int, int, int] | None = None
        for image, prompt, action, history in zip(
            images, prompts, actions, histories, strict=True
        ):
            sample = self._build_batch(
                image, prompt, torch.as_tensor(action), history_actions=history
            )
            context = np.asarray(image)
            context_shape = (
                (1, *context.shape[:2])
                if context.ndim == 3
                else (len(context), *context.shape[1:3])
            )
            if expected_context is None:
                expected_context = context_shape
            elif context_shape != expected_context:
                raise ValueError(
                    f"Expected uniform Cosmos context shape {expected_context}, got {context_shape}"
                )
            samples.append(sample)
        batch = samples[0] if batch_size == 1 else cat_list_of_dict_tensor(samples)

        omni = self.omni
        if callable(getattr(omni, "_can_reuse_inference_text_kv", None)):
            velocity_fn = self._velocity_fn()
            if velocity_fn != omni._get_velocity:
                omni = copy.copy(omni)
                omni._get_velocity = velocity_fn
        with self._device_context(), _DISPATCH_LOCKS.setdefault(self.omni.net, RLock()):
            generated = omni.generate_samples_from_batch(
                batch,
                net=self.omni.net,
                guidance=self.guidance_scale,
                seed=[int(seed) for seed in seeds],
                num_steps=self.num_inference_steps,
                shift=self.shift,
            )
        latents = generated.get("vision", [])
        if len(latents) != batch_size:
            raise ValueError(
                f"Expected {batch_size} generated Cosmos video latents, got {len(latents)}"
            )
        normalized = []
        for latent in latents:
            if latent.ndim == 4:
                latent = latent.unsqueeze(0)
            if latent.ndim != 5 or latent.shape[0] != 1:
                raise ValueError(
                    f"Expected 4D or singleton 5D Cosmos video latent, got {tuple(latent.shape)}"
                )
            normalized.append(latent)

        context_length, height, width = expected_context
        expected_frames = self.action_horizon + context_length
        decode_chunk = batch_size if chunk_size is None else min(chunk_size, batch_size)
        clips = []
        with self._device_context():
            for start in range(0, batch_size, decode_chunk):
                chunk = normalized[start : start + decode_chunk]
                chunk_latent = chunk[0] if len(chunk) == 1 else torch.cat(chunk, dim=0)
                video = self.omni.decode(chunk_latent).float()
                expected = (len(chunk), 3, expected_frames, height, width)
                if tuple(video.shape) != expected or not torch.isfinite(video).all():
                    raise ValueError(
                        f"Expected finite decoded video {expected}, got {video.shape}"
                    )
                clips.append(
                    ((video.permute(0, 2, 3, 4, 1).clamp(-1, 1) + 1) * 127.5)
                    .round()
                    .to(torch.uint8)
                    .cpu()
                    .numpy()
                )
        return clips[0] if len(clips) == 1 else np.concatenate(clips, axis=0)

    @torch.no_grad()
    def generate_dynamics(
        self,
        image: np.ndarray,
        prompt: str,
        actions: torch.Tensor | np.ndarray,
        seed: int,
        *,
        history_actions: torch.Tensor | None = None,
    ) -> np.ndarray:
        """Generate a uint8 clip, including the context prefix and future frames."""
        return self.generate_dynamics_batch(
            [image],
            [prompt],
            [actions],
            [seed],
            history_actions=[history_actions],
        )[0]
