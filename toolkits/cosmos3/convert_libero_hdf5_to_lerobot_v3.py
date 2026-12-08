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

"""Convert official post-step LIBERO HDF5 demos to Cosmos3 LeRobot v3."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def _images(dataset: h5py.Dataset, size: int | None) -> np.ndarray:
    frames = dataset[:][:, ::-1, ::-1]
    if size is None or frames.shape[1:3] == (size, size):
        return frames
    return np.stack(
        [
            np.asarray(
                Image.fromarray(frame).resize((size, size), Image.Resampling.BILINEAR)
            )
            for frame in frames
        ]
    )


def convert(
    inputs: Sequence[Path],
    output_dir: Path,
    *,
    action_stats_path: Path | None = None,
    fps: int = 20,
    image_size: int | None = None,
    include_wrist: bool = True,
    overwrite: bool = False,
) -> None:
    """Convert a sequence of official demo files and publish the completed directory."""
    from rlinf.data.datasets.cosmos3.lerobot_v3_writer import Cosmos3LeRobotV3Writer

    output_dir = output_dir.absolute()
    if not inputs or len({p.resolve() for p in inputs}) != len(inputs):
        raise ValueError("Expected at least one distinct input HDF5 file")
    if image_size is not None and image_size <= 0:
        raise ValueError(f"Expected a positive image size, got {image_size}")
    if output_dir.is_symlink() or any(
        p.resolve().is_relative_to(output_dir.resolve()) for p in inputs
    ):
        raise ValueError(
            f"Expected a separate dataset output directory, got {output_dir}"
        )
    if output_dir.exists() and not (
        overwrite and (output_dir / "meta/info.json").is_file()
    ):
        raise FileExistsError(
            f"Expected a new output directory or --overwrite on an existing dataset: {output_dir}"
        )
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=f".{output_dir.name}-", dir=output_dir.parent
    ) as staging:
        root = Path(staging) / "dataset"
        writer = Cosmos3LeRobotV3Writer(
            root, action_stats_path=action_stats_path, fps=fps
        )
        for path in inputs:
            with h5py.File(path, "r") as source:
                data = source["data"]
                convention = data.attrs.get("macros_image_convention", "opengl")
                if convention != "opengl":
                    raise ValueError(
                        f"Expected official OpenGL images in {path}, got {convention!r}"
                    )
                task = json.loads(data.attrs["problem_info"])["language_instruction"]
                logger.info("Converting %d episodes from %s", len(data), path)
                for name in sorted(
                    data, key=lambda key: int(key.removeprefix("demo_"))
                ):
                    episode = data[name]
                    actions = episode["actions"][:].astype(np.float32)
                    obs = episode["obs"]
                    n = len(actions)
                    if (
                        len(obs["agentview_rgb"]) != n
                        or actions.shape != (n, 7)
                        or not np.isin(actions[:, -1], [-1, 1]).all()
                    ):
                        raise ValueError(
                            f"Expected signed LIBERO controls in {path}:{name}"
                        )
                    if not np.array_equal(episode["dones"][:], np.arange(n) == n - 1):
                        raise ValueError(
                            f"Expected a single final done in {path}:{name}"
                        )
                    # LIBERO's recorder appends obs after env.step(actions[t]).
                    actions[:, -1] *= -1  # LIBERO uses negative commands to open.
                    wrist = (
                        _images(obs["eye_in_hand_rgb"], image_size)
                        if include_wrist and "eye_in_hand_rgb" in obs
                        else None
                    )
                    writer.add_episode(
                        task,
                        actions[1:],
                        _images(obs["agentview_rgb"], image_size),
                        wrist_images=wrist,
                    )
        writer.finish()
        backup = Path(staging) / "previous"
        if output_dir.exists():
            if not overwrite:
                raise FileExistsError(output_dir)
            output_dir.rename(backup)
        try:
            root.rename(output_dir)
        except OSError:
            if backup.exists():
                backup.rename(output_dir)
            raise
        logger.info(
            "Wrote %d episodes and %d frames to %s",
            len(writer.episodes),
            writer.total_frames,
            output_dir,
        )


def main() -> None:
    """Run the HDF5 converter."""
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input-dir", type=Path)
    inputs.add_argument("--input-files", type=Path, nargs="+")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--action-stats-path", type=Path)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument(
        "--image-size",
        type=int,
        help="Resize each view to this square size (default: native)",
    )
    parser.add_argument(
        "--include-wrist", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        force=True, level=logging.INFO, format="%(asctime)s %(message)s"
    )
    paths = (
        sorted(args.input_dir.glob("*.hdf5")) if args.input_dir else args.input_files
    )
    convert(
        paths,
        args.output_dir,
        action_stats_path=args.action_stats_path,
        fps=args.fps,
        image_size=args.image_size,
        include_wrist=args.include_wrist,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    main()
