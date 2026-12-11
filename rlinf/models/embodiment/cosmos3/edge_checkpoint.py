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

"""Load the bundled components of the official Cosmos3-Edge Diffusers release."""

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from cosmos_framework.inference.model import Cosmos3OmniConfig


def official_edge_config(checkpoint: Path) -> "Cosmos3OmniConfig":
    """Construct the SDK architecture with the snapshot's local processor and VAE."""
    from cosmos_framework.inference.common.config import (
        CONFIG_DIR,
        deserialize_config_dict,
    )
    from cosmos_framework.inference.model import Cosmos3OmniConfig

    transformer_path = checkpoint / "transformer/config.json"
    if (
        not transformer_path.is_file()
        or json.loads(transformer_path.read_text()).get("backbone_type")
        != "cosmos3_edge_nemotron_dense"
    ):
        raise ValueError(
            f"Expected a native Cosmos config or official Edge snapshot at {checkpoint}"
        )
    if not (checkpoint / "vae/diffusion_pytorch_model.safetensors").is_file():
        raise FileNotFoundError(f"Expected the bundled Edge VAE under {checkpoint}/vae")
    model = deserialize_config_dict(CONFIG_DIR / "model/Cosmos3-Edge.yaml")["model"]
    tokenizer = model["config"]["vlm_config"]["tokenizer"]
    tokenizer.pop("repository")
    tokenizer.pop("revision", None)
    tokenizer["tokenizer_type"] = str(checkpoint)
    # The SDK allocates the native Wan module. Its bundled weights are loaded below.
    model["config"]["tokenizer"].update(bucket_name="", vae_path=None)
    return Cosmos3OmniConfig(model=model)


def _native_vae_key(key: str) -> str:
    """Map the official Wan 2.2 Diffusers parameter name to the Cosmos SDK name."""
    key = key.replace("post_quant_conv.", "conv2.").replace("quant_conv.", "conv1.")
    key = key.replace(".conv_in.", ".conv1.").replace(".conv_out.", ".head.2.")
    key = key.replace(".norm_out.", ".head.0.")
    key = key.replace(".mid_block.resnets.0.", ".middle.0.")
    key = key.replace(".mid_block.attentions.0.", ".middle.1.")
    key = key.replace(".mid_block.resnets.1.", ".middle.2.")
    for direction, sampler_index in (("down", 2), ("up", 3)):
        blocks = direction + "samples"
        key = re.sub(
            rf"\.{direction}_blocks\.(\d+)\.resnets\.", rf".{blocks}.\1.{blocks}.", key
        )
        key = re.sub(
            rf"\.{direction}_blocks\.(\d+)\.{direction}sampler\.",
            rf".{blocks}.\1.{blocks}.{sampler_index}.",
            key,
        )
    key = key.replace(".conv_shortcut.", ".shortcut.")
    # Only residual submodules have these numbered norms and convolutions.
    key = re.sub(r"(\.\d+)\.norm1\.", r"\1.residual.0.", key)
    key = re.sub(r"(\.\d+)\.conv1\.", r"\1.residual.2.", key)
    key = re.sub(r"(\.\d+)\.norm2\.", r"\1.residual.3.", key)
    return re.sub(r"(\.\d+)\.conv2\.", r"\1.residual.6.", key)


def load_edge_vae(vae: torch.nn.Module, checkpoint: Path) -> None:
    """Load every frozen VAE parameter from the local Edge snapshot."""
    from safetensors.torch import load_file

    tensors = load_file(str(checkpoint / "vae/diffusion_pytorch_model.safetensors"))
    state = {_native_vae_key(key): tensor for key, tensor in tensors.items()}
    if len(state) != len(tensors):
        raise ValueError("Multiple Edge VAE tensors mapped to the same parameter")
    vae.load_state_dict(state, strict=True)
