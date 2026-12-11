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

"""Merge native Cosmos3 WoVR LoRA adapters into dense base weights.

Reads a WoVR checkpoint (``full_weights.pt`` containing ``LoraInjectedLinear``
``lora_A.weight`` / ``lora_B.weight`` pairs), folds each adapter into its base
``weight`` tensor, and writes a new dense checkpoint compatible with
``load_online_sft_weights(..., strict=True)`` without touching the source file.
"""

from __future__ import annotations

import argparse
import math
import os
from collections.abc import Mapping
from pathlib import Path

import torch

from rlinf.utils.logging import get_logger

_LORA_A_SUFFIX = ".lora_A.weight"
_LORA_B_SUFFIX = ".lora_B.weight"
_DEFAULT_WEIGHTS_REL = Path("actor/model_state_dict/full_weights.pt")


def resolve_input_weights(source: Path) -> Path:
    """Resolve a checkpoint directory or ``full_weights.pt`` file."""
    path = source.expanduser().resolve(strict=True)
    if path.is_file():
        return path
    candidate = path / _DEFAULT_WEIGHTS_REL
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(
        f"Expected a weights file or checkpoint directory containing {_DEFAULT_WEIGHTS_REL}, got {path}"
    )


def default_output_path(input_weights: Path) -> Path:
    """Return ``<stem>_lora_merged<suffix>`` in the same directory as ``input_weights``."""
    return input_weights.with_name(
        f"{input_weights.stem}_lora_merged{input_weights.suffix}"
    )


@torch.no_grad()
def merge_wovr_lora_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    *,
    lora_alpha: float = 32.0,
    lora_rank: int | None = None,
    use_rslora: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, float | int]]:
    """Fold native Cosmos3 ``LoraInjectedLinear`` pairs into base weights.

    Returns a new state dict without ``lora_A.weight`` / ``lora_B.weight`` keys
    and a summary dict. Does not mutate tensors in ``state_dict``.
    """
    if not math.isfinite(lora_alpha) or lora_alpha <= 0:
        raise ValueError(f"lora_alpha must be finite and positive, got {lora_alpha!r}")
    if lora_rank is not None and (type(lora_rank) is not int or lora_rank <= 0):
        raise ValueError(f"lora_rank must be a positive integer, got {lora_rank!r}")

    lora_a_prefixes = {
        key[: -len(_LORA_A_SUFFIX)]
        for key in state_dict
        if key.endswith(_LORA_A_SUFFIX)
    }
    lora_b_prefixes = {
        key[: -len(_LORA_B_SUFFIX)]
        for key in state_dict
        if key.endswith(_LORA_B_SUFFIX)
    }
    if lora_a_prefixes != lora_b_prefixes:
        only_a = sorted(lora_a_prefixes - lora_b_prefixes)
        only_b = sorted(lora_b_prefixes - lora_a_prefixes)
        raise ValueError(
            f"Unpaired LoRA weights: only lora_A={only_a[:5]}, only lora_B={only_b[:5]}"
        )
    if not lora_a_prefixes:
        raise ValueError(
            "No native Cosmos3 LoRA weights (*.lora_A.weight / *.lora_B.weight) found"
        )

    other_lora_keys = [
        key
        for key in state_dict
        if ".lora_" in key
        and not key.endswith(_LORA_A_SUFFIX)
        and not key.endswith(_LORA_B_SUFFIX)
    ]
    if other_lora_keys:
        raise ValueError(f"Unsupported LoRA keys in checkpoint: {other_lora_keys[:5]}")

    inferred_rank: int | None = None
    scale = 0.0
    max_abs_delta = 0.0
    merged: dict[str, torch.Tensor] = {}

    for key, tensor in state_dict.items():
        if key.endswith(_LORA_A_SUFFIX) or key.endswith(_LORA_B_SUFFIX):
            continue
        merged[key] = tensor

    for prefix in sorted(lora_a_prefixes):
        base_key = f"{prefix}.weight"
        if base_key not in merged:
            raise KeyError(
                f"Missing base weight {base_key!r} for LoRA adapter {prefix!r}"
            )

        base = merged[base_key]
        lora_a = state_dict[f"{prefix}{_LORA_A_SUFFIX}"]
        lora_b = state_dict[f"{prefix}{_LORA_B_SUFFIX}"]
        if base.ndim != 2 or lora_a.ndim != 2 or lora_b.ndim != 2:
            raise ValueError(
                f"Expected 2D tensors for {prefix}: base={tuple(base.shape)}, "
                f"lora_A={tuple(lora_a.shape)}, lora_B={tuple(lora_b.shape)}"
            )
        rank = int(lora_a.shape[0])
        if lora_b.shape[1] != rank:
            raise ValueError(
                f"Rank mismatch for {prefix}: lora_A={tuple(lora_a.shape)}, "
                f"lora_B={tuple(lora_b.shape)}"
            )
        if lora_rank is not None and rank != lora_rank:
            raise ValueError(
                f"Expected lora_rank={lora_rank} for {prefix}, found {rank}"
            )
        if inferred_rank is None:
            inferred_rank = rank
            denominator = math.sqrt(rank) if use_rslora else float(rank)
            scale = float(lora_alpha) / denominator
        elif rank != inferred_rank:
            raise ValueError(
                f"Inconsistent LoRA rank for {prefix}: expected {inferred_rank}, found {rank}"
            )
        if lora_b.shape[0] != base.shape[0] or lora_a.shape[1] != base.shape[1]:
            raise ValueError(
                f"Shape mismatch for {prefix}: base={tuple(base.shape)}, "
                f"lora_B@lora_A=({lora_b.shape[0]}, {lora_a.shape[1]})"
            )

        delta = (lora_b.float() @ lora_a.float()) * scale
        max_abs_delta = max(max_abs_delta, float(delta.abs().max().item()))
        merged[base_key] = (base.float() + delta).to(dtype=base.dtype).contiguous()

    summary: dict[str, float | int] = {
        "input_keys": len(state_dict),
        "output_keys": len(merged),
        "merged_adapters": len(lora_a_prefixes),
        "lora_rank": int(inferred_rank or 0),
        "lora_alpha": float(lora_alpha),
        "lora_scale": float(scale),
        "max_abs_delta": max_abs_delta,
    }
    return merged, summary


def merge_checkpoint_file(
    input_path: Path,
    output_path: Path | None = None,
    *,
    lora_alpha: float = 32.0,
    lora_rank: int | None = None,
    use_rslora: bool = False,
) -> tuple[Path, dict[str, float | int]]:
    """Load ``input_path``, merge LoRA adapters, and save to a new file."""
    logger = get_logger()
    src = resolve_input_weights(input_path)
    dst = (
        output_path.expanduser().resolve()
        if output_path is not None
        else default_output_path(src)
    )
    if dst == src:
        raise ValueError(f"Output path must differ from input weights: {dst}")
    if dst.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing file: {dst}. Remove it or pass a new --output path."
        )
    dst.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Loading WoVR LoRA checkpoint from %s", src)
    state_dict = torch.load(src, map_location="cpu", weights_only=True)
    if not isinstance(state_dict, Mapping):
        raise TypeError(
            f"Expected a state_dict mapping in {src}, got {type(state_dict).__name__}"
        )

    merged, summary = merge_wovr_lora_state_dict(
        state_dict,
        lora_alpha=lora_alpha,
        lora_rank=lora_rank,
        use_rslora=use_rslora,
    )

    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    try:
        torch.save(merged, tmp)
        try:
            os.link(tmp, dst)
        except FileExistsError:
            raise FileExistsError(
                f"Refusing to overwrite existing file: {dst}."
            ) from None
        except OSError:
            if dst.exists():
                raise FileExistsError(
                    f"Refusing to overwrite existing file: {dst}."
                ) from None
            tmp.rename(dst)
    finally:
        if tmp.exists():
            tmp.unlink()

    logger.info(
        "Merged %d LoRA adapters (rank=%d, alpha=%g, scale=%g, max_abs_delta=%.4e): "
        "%d -> %d keys saved to %s",
        summary["merged_adapters"],
        summary["lora_rank"],
        summary["lora_alpha"],
        summary["lora_scale"],
        summary["max_abs_delta"],
        summary["input_keys"],
        summary["output_keys"],
        dst,
    )
    return dst, summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Merge native Cosmos3 WoVR LoRA weights into a new dense checkpoint "
            "without modifying or overwriting existing files."
        )
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Path to full_weights.pt or a global_step_* checkpoint directory.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help=(
            "Output .pt path. Defaults to <input_stem>_lora_merged<input_suffix> "
            "in the same directory as the input weights."
        ),
    )
    parser.add_argument(
        "--lora-alpha",
        type=float,
        default=32.0,
        help="LoRA alpha used during WoVR training (default: 32.0).",
    )
    parser.add_argument(
        "--lora-rank",
        type=int,
        default=None,
        help="Optional LoRA rank check; inferred from lora_A.weight if omitted.",
    )
    parser.add_argument(
        "--use-rslora",
        action="store_true",
        help="Use rsLoRA scaling (alpha / sqrt(rank)) instead of alpha / rank.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    merge_checkpoint_file(
        args.input,
        args.output,
        lora_alpha=args.lora_alpha,
        lora_rank=args.lora_rank,
        use_rslora=args.use_rslora,
    )


if __name__ == "__main__":
    main()
