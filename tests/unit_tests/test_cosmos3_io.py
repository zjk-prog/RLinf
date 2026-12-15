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

"""Observation and action boundaries used by the Cosmos3 closed loop."""

import base64
import io
import json
from pathlib import Path

import pytest

from rlinf.models.embodiment.cosmos3.closed_loop_io import (
    augment_prompt,
    image_to_data_uri,
    load_lerobot_observation,
    prepare_canvas,
    read_video_frames,
    save_video,
    validate_native_actions,
)

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")


@pytest.fixture
def lerobot_dataset(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    (tmp_path / "meta").mkdir()
    (tmp_path / "data/chunk-001").mkdir(parents=True)
    (tmp_path / "meta/info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v2.0",
                "chunks_size": 1000,
                "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
                "fps": 10,
            }
        )
    )
    (tmp_path / "meta/tasks.jsonl").write_text(
        json.dumps({"task_index": 99, "task": "another task"})
        + "\n"
        + json.dumps({"task_index": 30, "task": "put the bowl on the plate"})
        + "\n"
    )

    def encoded(color):
        buffer = io.BytesIO()
        Image.new("RGB", (16, 16), color).save(buffer, format="PNG")
        return {"bytes": buffer.getvalue(), "path": "unused.png"}

    rows = [
        {
            "image": encoded("blue"),
            "wrist_image": encoded("white"),
            "task_index": 99,
            "episode_index": 1261,
            "frame_index": 2,
            "actions": "recorded actions must not be read",
        },
        {
            "image": encoded("red"),
            "wrist_image": encoded("green"),
            "task_index": 30,
            "episode_index": 1261,
            "frame_index": 6,
            "actions": "recorded actions must not be read",
        },
    ]
    path = tmp_path / "data/chunk-001/episode_001261.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    return tmp_path


def test_load_observation_selects_frame_identifier_and_task_mapping(lerobot_dataset):
    external, wrist, metadata = load_lerobot_observation(lerobot_dataset, 1261, 6)

    assert external.getpixel((0, 0)) == (255, 0, 0)
    assert wrist.getpixel((0, 0)) == (0, 128, 0)
    assert metadata["frame_index"] == 6
    assert metadata["episode_index"] == 1261
    assert metadata["task_index"] == 30
    assert metadata["instruction"] == "put the bowl on the plate"
    assert metadata["source_fps"] == 10


def test_load_observation_rejects_missing_frame(lerobot_dataset):
    with pytest.raises(ValueError, match="Expected one row.*found 0"):
        load_lerobot_observation(lerobot_dataset, 1261, 0)


def test_spatial_sft_selects_native_embodied_evaluation():
    from hydra import compose, initialize_config_dir

    repo = Path(__file__).resolve().parents[2]
    with initialize_config_dir(
        version_base="1.1", config_dir=str(repo / "examples/sft/config")
    ):
        sft = compose(config_name="libero_spatial_sft_cosmos3_edge")
    assert sft.cluster.component_placement.actor == "all"
    assert sft.cluster.component_placement["env,rollout"] == "all"
    assert sft.runner.val_check_interval == sft.runner.save_interval == 1000
    assert sft.runner.max_steps == 10000 and sft.runner.max_epochs == -1
    assert sft.rollout.model.eval_flow_ode and sft.rollout.enable_offload
    assert Path(sft.actor.model.model_path).is_absolute()
    assert sft.actor.model.model_path == sft.rollout.model.model_path
    assert sft.data.pace.action_stats_path == sft.env.eval.action_stats_path
    env = sft.env.eval
    assert (env.env_type, env.task_suite_name) == ("libero", "libero_spatial")
    assert env.is_eval and env.auto_reset and env.use_ordered_reset_state_ids
    assert env.total_num_envs == 64
    assert env.total_num_envs // 4 == sft.rollout.model.rollout_batch_size
    assert env.max_steps_per_rollout_epoch == env.max_episode_steps == 240
    assert env.rollout_epoch == (500 + env.total_num_envs - 1) // env.total_num_envs
    assert (
        sft.actor.model.action_view_point
        == sft.rollout.model.action_view_point
        == "third_person_view"
    )
    assert list(sft.rollout.model.image_size) == [
        env.init_params.camera_heights,
        env.init_params.camera_widths,
    ]
    assert sft.actor.model.action_horizon == sft.rollout.model.num_action_chunks == 16


def test_batch_sft_eval_discovers_checkpoints_and_counts_each_task(tmp_path):
    from toolkits.cosmos3.evaluate_sft_checkpoints import (
        WEIGHTS,
        checkpoint_paths,
        summarize,
    )

    for step in (10, 2):
        weights = tmp_path / "checkpoints" / f"global_step_{step}" / WEIGHTS
        weights.parent.mkdir(parents=True)
        weights.touch()
    assert [path.name for path in checkpoint_paths([tmp_path / "checkpoints"])] == [
        "global_step_2",
        "global_step_10",
    ]
    for task in (0, 1):
        video = f"videos/task-{task:02d}/trial-000.mp4"
        output = tmp_path / video
        output.parent.mkdir(parents=True)
        output.write_bytes(b"video placeholder")
        row = {
            "task": task,
            "trial": 0,
            "instruction": f"task {task}",
            "success": task == 1,
            "success_step": 5 if task == 1 else None,
            "video": video,
        }
        (tmp_path / f"rank-{task}.jsonl").write_text(json.dumps(row) + "\n")
    report = summarize(tmp_path, 2, [0, 1], 1, 16)
    assert report["success_rate"] == 0.5
    assert [task["success_rate"] for task in report["tasks"]] == [0.0, 1.0]
    (tmp_path / "videos/task-01/trial-000.mp4").unlink()
    with pytest.raises(ValueError, match="Missing rollout video"):
        summarize(tmp_path, 2, [0, 1], 1, 16)


def test_pace_lerobot_roundtrip_preserves_actions_and_ground_truth_frames(tmp_path):
    from omegaconf import OmegaConf

    pytest.importorskip("lerobot.datasets.lerobot_dataset")
    pq = pytest.importorskip("pyarrow.parquet")
    from rlinf.data.datasets.cosmos3 import build_cosmos3_sft_dataloader
    from toolkits.cosmos3.pace_dataset import (
        ACTION_REPRESENTATION,
        PaceWindows,
        action_stats_digest,
    )

    stats = tmp_path / "stats.json"
    stats.write_text("{}")
    digest = action_stats_digest(stats)
    root = tmp_path / "lerobot/shard-000"
    import pyarrow as pa

    (root / "meta").mkdir(parents=True)
    (root / "meta/info.json").write_text(
        json.dumps(
            {
                "fps": 20,
                "features": {"observation.images.image": {"shape": [16, 16, 3]}},
            }
        )
    )
    frames = np.stack([np.full((16, 16, 3), t, dtype=np.uint8) for t in range(9)])
    actions = np.arange(80, dtype=np.float32).reshape(8, 10)
    controls = np.arange(56, dtype=np.float32).reshape(8, 7)
    parquet = "episode_000000.parquet"
    rows = []
    for i, frame in enumerate(frames):
        buffer = io.BytesIO()
        Image.fromarray(frame).save(buffer, format="PNG")
        rows.append(
            {
                "frame_index": i,
                "observation.images.image": {"bytes": buffer.getvalue()},
                "action": actions[i].tolist() if i < 8 else [0.0] * 10,
                "control": controls[i].tolist() if i < 8 else [0.0] * 7,
                "action_valid": i < 8,
            }
        )
    pq.write_table(pa.Table.from_pylist(rows), root / parquet)
    (root / "pace.json").write_text(
        json.dumps(
            {
                "source": "libero_physics",
                "action_representation": ACTION_REPRESENTATION,
                "action_stats_sha256": digest,
                "episodes": [
                    {"parquet": str(parquet), "task": "move the bowl", "steps": 8}
                ],
            }
        )
    )
    table = pq.read_table(root / parquet, columns=["control", "action_valid"])
    np.testing.assert_array_equal(table["control"].to_pylist()[:8], controls)
    assert table["action_valid"].to_pylist() == [True] * 8 + [False]
    windows = PaceWindows([root], 4, 4, (16, 16), 20, 1, digest)
    assert len(windows) == 5
    np.testing.assert_array_equal(windows[0]["context"][:, 0, 0, 0], [0] * 5)
    sample = windows[4]
    np.testing.assert_array_equal(sample["context"], frames[:5])
    np.testing.assert_array_equal(sample["future"], frames[5:])
    np.testing.assert_array_equal(sample["history_actions"].numpy(), actions[:4])
    np.testing.assert_array_equal(sample["actions"].numpy(), actions[4:])
    with pytest.raises(ValueError, match="Incompatible PACE"):
        PaceWindows([root], 4, 4, (16, 16), 20, 1, "other-stats")

    (root.parent / "collection.json").write_text(
        json.dumps({"episodes": 1, "shards": [str(root)]})
    )
    cfg = OmegaConf.create(
        {
            "data": {
                "data_type": "pace",
                "pace": {"history": 4, "stride": 1, "action_stats_path": str(stats)},
            },
            "actor": {
                "seed": 1140,
                "micro_batch_size": 1,
                "model": {"action_horizon": 4, "image_size": [16, 16], "fps": 20},
            },
        }
    )
    rank_samples = []
    for rank in range(2):
        loader, metadata = build_cosmos3_sft_dataloader(
            cfg, str(root.parent), world_size=2, rank=rank
        )
        assert metadata["num_samples"] == 5
        loader.sampler.set_epoch(2)
        iterator = iter(loader)
        first = next(iterator)[0]["actions"][0, 0].item()
        state = loader.state_dict()
        second = next(iterator)[0]["actions"][0, 0].item()
        resumed, _ = build_cosmos3_sft_dataloader(
            cfg, [str(root)], world_size=2, rank=rank
        )
        resumed.load_state_dict(state)
        assert next(iter(resumed))[0]["actions"][0, 0].item() == second
        assert resumed.sampler.epoch == 2
        rank_samples.append({first, second})
    assert len(rank_samples[0] | rank_samples[1]) == 4


def test_pace_wam_uses_one_objective_per_step_and_restores_each_stream():
    from torchdata.stateful_dataloader import StatefulDataLoader

    from rlinf.data.datasets.cosmos3.dataloader import PaceWamLoader

    def loader(rank):
        streams = {
            mode: StatefulDataLoader([f"{mode}-{rank}-{i}" for i in range(12)])
            for mode in ("pace", "wam")
        }
        return PaceWamLoader(streams, probability=0.5, seed=1140)

    first, second = loader(0), loader(1)
    modes = set()
    for step in range(5):
        for stream in (first, second):
            stream.set_step(step)
        assert first.mode == second.mode
        modes.add(first.mode)
        for _ in range(2):
            assert next(first)[0].startswith(f"{first.mode}-0-")
            assert next(second)[0].startswith(f"{first.mode}-1-")
    assert modes == {"pace", "wam"}

    restored = loader(0)
    restored.load_state_dict(first.state_dict())
    for step in (0, 1):
        first.set_step(step)
        restored.set_step(step)
        assert next(restored) == next(first)


def test_pace_worker_records_terminal_frame_and_excludes_padding(tmp_path):
    import torch
    from omegaconf import OmegaConf

    from rlinf.data.datasets.cosmos3.lerobot_v3_dataset import Cosmos3LeRobotV3Dataset
    from rlinf.data.schema.embodied_types import EnvOutput
    from toolkits.cosmos3.pace_worker import PaceStage, verify_pace_evaluation

    pytest.importorskip("lerobot.datasets.lerobot_dataset")
    pq = pytest.importorskip("pyarrow.parquet")
    stats = tmp_path / "stats.json"
    stats.write_text(json.dumps({"global_raw": {"q01": [-1] * 10, "q99": [1] * 10}}))
    cfg = OmegaConf.create(
        {
            "actor": {"seed": 1140},
            "runner": {},
            "rollout": {
                "model": {
                    "num_inference_steps": 4,
                    "shift": 1,
                    "guidance_scale": 1,
                    "fps": 20,
                    "image_size": [16, 16],
                    "sft_weights_path": "actor.pt",
                }
            },
            "env": {
                "eval": {
                    "action_stats_path": str(stats),
                    "total_num_envs": 2,
                    "rollout_epoch": 1,
                    "pace": {
                        "output_dir": str(tmp_path / "data"),
                        "tasks": [0],
                        "seeds": [1],
                        "trials_per_task": 1,
                    },
                }
            },
        }
    )

    class Physics:
        trial_id_bins = [50]
        task_ids = [0, 0]
        trial_ids = [0, 0]

        @staticmethod
        def frames(value):
            return {
                "main_images": torch.full((2, 16, 16, 3), value, dtype=torch.uint8),
                "task_descriptions": ["move the bowl"] * 2,
            }

        def reset(self, *, reset_state_ids, seed):
            assert reset_state_ids.tolist() == [0, 0]
            assert seed == [1, 1]
            return self.frames(5), {}

        def chunk_step(self, actions):
            done = torch.ones(2, 2, dtype=torch.bool)
            return (
                [self.frames(42), self.frames(255)],
                torch.zeros(2, 2),
                done,
                ~done,
                [{}, {}],
            )

    stage = PaceStage(cfg, Physics(), [(0, 1, 0)], 0, 2)
    obs, _ = stage.reset(0)
    initial = EnvOutput(obs=obs).to_dict()["obs"]["policy_seeds"].clone()
    raw = np.arange(40, dtype=np.float32).reshape(2, 2, 10)
    actions = np.arange(28, dtype=np.float32).reshape(2, 2, 7)
    actions[..., -1] = -1
    obs_list, _, done, _, _ = stage.step_chunk(raw, actions)
    assert done.any(dim=1).tolist() == [True, False]
    assert not torch.equal(obs_list[-1]["policy_seeds"], initial)
    stage.finish()
    summary = json.loads(verify_pace_evaluation(cfg).read_text())
    assert summary["episodes_per_task"] == {"0": 1}
    rows = pq.read_table(stage.root / stage.episodes[0]["parquet"]).to_pylist()
    assert [row["action_valid"] for row in rows] == [True, False]
    assert rows[0]["cosmos_action"] == raw[0, 0].tolist()
    assert rows[0]["action"] == [*actions[0, 0, :6], 1.0]
    assert actions[0, 0, -1] == -1
    sample = Cosmos3LeRobotV3Dataset(
        stage.root, mode="forward_dynamics", horizon=1, image_size=16
    )[0]
    np.testing.assert_array_equal(sample["actions"][0], raw[0, 0])
    np.testing.assert_allclose(sample["context"], 5, atol=2)
    np.testing.assert_allclose(sample["future"], 42, atol=2)


def test_wovr_keyframe_uses_closed_loop_pixels_and_raw_task(lerobot_dataset):
    import torch
    from omegaconf import OmegaConf

    from rlinf.data.datasets.cosmos3_keyframes import Cosmos3KeyframeDataset

    cfg = OmegaConf.create(
        {
            "root": str(lerobot_dataset),
            "keyframes": [{"episode_index": 1261, "frame_index": 6}],
        }
    )
    dataset = Cosmos3KeyframeDataset(cfg, [16, 32])
    assert len(dataset) == 1
    sample = dataset[0]
    assert sample["task"] == "put the bowl on the plate"
    external, wrist, _ = load_lerobot_observation(lerobot_dataset, 1261, 6)
    expected, _ = prepare_canvas(external, wrist, 32, 16)
    image = sample["start_items"][0]["image"]
    assert image.dtype == torch.float32
    np.testing.assert_array_equal(image.permute(1, 2, 0).numpy() * 255, expected)


def test_load_observation_decodes_dataset_relative_image_paths(lerobot_dataset):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    Image.new("RGB", (8, 8), "yellow").save(lerobot_dataset / "external.png")
    Image.new("RGB", (8, 8), "blue").save(lerobot_dataset / "wrist.png")
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "image": {"bytes": None, "path": "external.png"},
                    "wrist_image": {"bytes": None, "path": "wrist.png"},
                    "task_index": 30,
                    "episode_index": 1261,
                    "frame_index": 0,
                }
            ]
        ),
        lerobot_dataset / "data/chunk-001/episode_001261.parquet",
    )

    external, wrist, _ = load_lerobot_observation(lerobot_dataset, 1261, 0)

    assert external.getpixel((0, 0)) == (255, 255, 0)
    assert wrist.getpixel((0, 0)) == (0, 0, 255)


def test_canvas_preserves_camera_order_and_reports_resize_padding():
    external = Image.new("RGB", (256, 256), "red")
    wrist = Image.new("RGB", (256, 256), "blue")

    canvas, metadata = prepare_canvas(external, wrist, 320, 192)

    assert canvas.size == (320, 192)
    assert canvas.getpixel((40, 80)) == (255, 0, 0)
    assert canvas.getpixel((240, 80)) == (0, 0, 255)
    assert metadata["resized_size"] == [320, 160]
    assert metadata["padding_bottom"] == 32
    assert metadata["padding_right"] == 0
    assert metadata["padding_mode"] == "reflect"
    assert metadata["camera_order"] == ["external", "wrist"]


def test_canvas_rejects_missing_matching_camera_view():
    with pytest.raises(ValueError, match="Expected matching camera sizes"):
        prepare_canvas(Image.new("RGB", (8, 8)), Image.new("RGB", (4, 4)), 32, 16)


def test_png_data_uri_preserves_canvas_pixels():
    original = Image.fromarray(np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3))
    prefix, encoded = image_to_data_uri(original).split(",", 1)
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as decoded:
        np.testing.assert_array_equal(np.asarray(decoded), np.asarray(original))
    assert prefix == "data:image/png;base64"


def test_prompt_names_both_camera_positions():
    prompt = augment_prompt("put the bowl on the plate")
    assert prompt.startswith("put the bowl on the plate.")
    assert "left half shows the third-person view" in prompt
    assert "right half shows the wrist-mounted camera" in prompt


def test_native_actions_preserve_normalized_values_without_clipping():
    values = np.linspace(-2.0, 2.0, 20, dtype=np.float32).reshape(2, 10)
    np.testing.assert_array_equal(
        validate_native_actions(values.tolist(), 2, 10), values
    )


def test_libero_executes_seven_d_actions_and_preserves_cosmos_policy_samples(tmp_path):
    import torch

    from rlinf.envs.action_utils import prepare_actions

    stats = tmp_path / "stats.json"
    stats.write_text(
        json.dumps(
            {"global_raw": {"q01": [-2] * 3 + [-1] * 6 + [0], "q99": [2] * 3 + [1] * 7}}
        )
    )
    native = torch.tensor(
        [[[1, 0, -1, 0, 1, 0, -1, 0, 0, -1], [0, -1, 1, 1, 0, 0, 0, 1, 0, 1]]],
        dtype=torch.float32,
    )
    replay = native.clone()
    physical = prepare_actions(
        native, "libero", "cosmos3", 2, 10, env_cfg={"action_stats_path": str(stats)}
    )
    expected = np.array([[[2, 0, -2, 0, 0, np.pi / 2, 1], [0, -2, 2, 0, 0, 0, -1]]])
    np.testing.assert_allclose(physical, expected, atol=1e-6)
    torch.testing.assert_close(native, replay)

    # The SGLang rollout already returns continuous 7-D actions.
    continuous = physical.copy()
    continuous[..., -1] = [0, 1]
    np.testing.assert_allclose(
        prepare_actions(continuous, "libero", "cosmos3", 2, 7), expected, atol=1e-6
    )


def test_libero_native_actions_require_checkpoint_statistics():
    from rlinf.envs.action_utils import prepare_actions

    with pytest.raises(ValueError, match="action_stats_path"):
        prepare_actions(np.zeros((1, 2, 10)), "libero", "cosmos3", 2, 10)


@pytest.mark.parametrize("shape", [(1, 2, 10), (2, 64), (2, 7), (0, 10)])
def test_native_actions_reject_unexpected_layout(shape):
    with pytest.raises(ValueError, match="Expected action shape"):
        validate_native_actions(np.zeros(shape), 2, 10)


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_native_actions_reject_nonfinite_values(invalid):
    values = np.zeros((2, 10), dtype=np.float32)
    values[1, 3] = invalid
    with pytest.raises(ValueError, match="Expected finite model actions"):
        validate_native_actions(values, 2, 10)


def test_video_round_trip_keeps_frame_count_and_dimensions(tmp_path):
    pytest.importorskip("imageio.v2")
    pytest.importorskip("imageio_ffmpeg")
    frames = np.zeros((3, 18, 30, 3), dtype=np.uint8)
    frames[1] = 100
    frames[2] = 200
    path = tmp_path / "rollout.mp4"

    save_video(path, frames, 20)
    decoded = read_video_frames(path)

    assert decoded.shape == frames.shape
    assert decoded.dtype == np.uint8
    assert decoded[2].mean() > decoded[1].mean() > decoded[0].mean()


def test_canonical_libero_v3_windows_and_action_resolution(tmp_path):
    import torch

    pytest.importorskip("cosmos_framework")
    pytest.importorskip("lerobot.datasets.video_utils")
    import pyarrow.parquet as pq

    from rlinf.data.datasets.cosmos3.dataloader import _build_sdk_libero_dataset
    from rlinf.data.datasets.cosmos3.lerobot_v3_dataset import Cosmos3LeRobotV3Dataset
    from rlinf.data.datasets.cosmos3.lerobot_v3_writer import Cosmos3LeRobotV3Writer

    roots = [tmp_path / "shard-000", tmp_path / "shard-001"]
    frames = np.broadcast_to(
        np.arange(10, dtype=np.uint8)[:, None, None, None] * 20, (10, 16, 16, 3)
    )
    actions = np.random.default_rng(2).uniform(-0.3, 0.3, (10, 7)).astype("float32")
    actions[:, -1] = [-1, 1, 0.25, 0, -0.5] * 2
    valid = np.arange(10) < 9
    for i, root in enumerate(roots):
        writer = Cosmos3LeRobotV3Writer(root)
        writer.add_episode(
            f"task {i}",
            actions,
            frames,
            wrist_images=255 - frames,
            extra_columns={"is_success": ~valid, "action_valid": valid},
        )
        writer.finish()
    config = {"horizon": 4, "image_size": 16, "camera_mode": "concat_view"}
    wam = Cosmos3LeRobotV3Dataset(
        roots,
        mode="wam",
        split="train",
        val_ratio=0,
        action_stats_path=tmp_path / "unused.json",
        **config,
    )
    fallback = Cosmos3LeRobotV3Dataset(
        roots, mode="wam", prefer_cosmos_action=False, **config
    )
    assert len(wam) == 12
    ref = _build_sdk_libero_dataset(
        root=str(roots[0]),
        chunk_length=4,
        image_size=16,
        split="full",
        iterable_shuffle=True,
    )._dataset._dataset
    for index in (0, 5):
        sample = wam[index]
        assert sample["viewpoint"] == "concat_view"
        assert sample["video"].dtype == torch.uint8
        assert sample["video"].shape == (3, 5, 16, 32)
        assert sample["conditioning_fps"] == 20
        np.testing.assert_array_equal(
            sample["action"][:, -1], actions[index : index + 4, -1]
        )
        torch.testing.assert_close(sample["action"], fallback[index]["action"])
        torch.testing.assert_close(sample["action"], ref[index]["action"])
        torch.testing.assert_close(sample["video"], ref[index]["video"])
    assert wam[6]["ai_caption"] == "task 1"

    from omegaconf import OmegaConf

    from rlinf.data.datasets.cosmos3_keyframes import Cosmos3KeyframeDataset

    (tmp_path / "collection.json").write_text(
        json.dumps({"shards": [str(p) for p in roots]})
    )
    entries = [
        {"shard": p.name, "episode_index": 0, "frame_index": 5, "history_length": 4}
        for p in roots
    ]
    reset_cfg = OmegaConf.create({"root": str(tmp_path), "keyframes": entries})
    resets = Cosmos3KeyframeDataset(reset_cfg, (16, 32), condition_frame_length=5)
    assert [resets[i]["task"] for i in range(2)] == ["task 0", "task 1"]
    del reset_cfg.keyframes[0]["shard"]
    with pytest.raises(ValueError, match="requires a shard"):
        Cosmos3KeyframeDataset(reset_cfg, (16, 32), condition_frame_length=5)
    for history in [0, 4]:
        wm = Cosmos3LeRobotV3Dataset(
            roots, mode="forward_dynamics", history=history, **config
        )
        for start in [0, 1, 5]:
            sample = wm[start]
            ids = (
                [0, *(max(0, t + 1) for t in range(start - history, start))]
                if history
                else [start]
            )
            assert sample["history_actions"].shape == (history, 10)
            if history:
                for t, action in zip(
                    range(start - history, start),
                    sample["history_actions"],
                    strict=True,
                ):
                    expected = wam[t]["action"][0] if t >= 0 else torch.zeros(10)
                    torch.testing.assert_close(action, expected)
            torch.testing.assert_close(sample["actions"], wam[start]["action"])
            canvas = wam[start]["video"].permute(1, 2, 3, 0)
            np.testing.assert_array_equal(sample["future"], canvas[1:])
            np.testing.assert_allclose(
                sample["context"][:, 0, 0, 0], np.array(ids) * 20, atol=2
            )
            np.testing.assert_allclose(
                sample["context"][:, 0, -1, 0], 255 - np.array(ids) * 20, atol=2
            )
    train, val = (
        Cosmos3LeRobotV3Dataset(
            roots, mode="wam", split=s, val_ratio=0.5, stride=2, **config
        )
        for s in ("train", "val")
    )
    assert len(train) == len(val) == 3
    assert train[0]["ai_caption"] != val[0]["ai_caption"]
    path = next(roots[0].glob("data/*/*.parquet"))
    table = pq.read_table(path)
    pq.write_table(table.drop(["cosmos_action", "action_valid"]), path)
    missing = Cosmos3LeRobotV3Dataset(roots[0], mode="wam", **config)
    assert len(missing) == 6
    torch.testing.assert_close(missing[5]["action"], wam[5]["action"])
    # Existing LIBERO suites store [0, 1] openness and have no signed channel name.
    old_path = next(roots[1].glob("data/*/*.parquet"))
    old_table = pq.read_table(old_path).drop(["cosmos_action"])
    unsigned = actions.copy()
    unsigned[:, -1] = (unsigned[:, -1] + 1) / 2
    pq.write_table(
        old_table.set_column(
            old_table.schema.get_field_index("action"), "action", [unsigned.tolist()]
        ),
        old_path,
    )
    info_path = roots[1] / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["features"]["action"]["names"] = None
    info_path.write_text(json.dumps(info))
    old_reader = Cosmos3LeRobotV3Dataset(roots[1], mode="wam", **config)
    torch.testing.assert_close(old_reader[0]["action"], wam[0]["action"])
    # Invalid transitions also exclude windows that would use them in the history.
    table = table.set_column(
        table.schema.get_field_index("action_valid"),
        "action_valid",
        [[False] + [True] * 8 + [False]],
    )
    pq.write_table(table, path)
    with_history = Cosmos3LeRobotV3Dataset(
        roots[0], mode="forward_dynamics", history=4, **config
    )
    assert len(with_history) == 1
    torch.testing.assert_close(with_history[0]["actions"], wam[5]["action"])


def test_official_hdf5_converter_aligns_post_step_frames(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    pytest.importorskip("cosmos_framework")
    pytest.importorskip("lerobot.datasets.video_utils")
    import h5py
    import pyarrow.parquet as pq

    from rlinf.data.datasets.cosmos3.lerobot_v3_dataset import Cosmos3LeRobotV3Dataset
    from toolkits.cosmos3.convert_libero_hdf5_to_lerobot_v3 import convert

    path = tmp_path / "demo.hdf5"
    root = tmp_path / "converted"
    frames = np.zeros((6, 32, 32, 3), dtype=np.uint8)
    frames[:, :16, :16] = 200
    controls = np.arange(42, dtype=np.float32).reshape(6, 7) / 100
    controls[:, -1] = [-1, 1, -1, 1, -1, 1]
    with h5py.File(path, "w") as f:
        data = f.create_group("data")
        data.attrs["problem_info"] = json.dumps({"language_instruction": "move"})
        data.attrs["macros_image_convention"] = "opengl"
        episode = data.create_group("demo_0")
        episode["obs/agentview_rgb"] = frames
        episode["obs/eye_in_hand_rgb"] = 255 - frames
        episode["actions"] = controls
        episode["dones"] = [0, 0, 0, 0, 0, 1]
    script = (
        Path(__file__).resolve().parents[2]
        / "toolkits/cosmos3/convert_libero_hdf5_to_lerobot_v3.py"
    )
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--input-dir",
            str(tmp_path),
            "--output-dir",
            str(root),
            "--image-size",
            "16",
        ],
        cwd=tmp_path,
        check=True,
    )
    with pytest.raises(FileExistsError):
        convert([path], root)
    table = pq.read_table(next(root.glob("data/*/*.parquet")))
    expected = controls[1:].copy()
    expected[:, -1] = [-1, 1, -1, 1, -1]
    np.testing.assert_array_equal(
        np.array(table["cosmos_action"].to_pylist())[:-1, -1], expected[:, -1]
    )
    np.testing.assert_array_equal(table["action"].to_pylist()[:-1], expected)
    assert table["action_valid"].to_pylist() == [True] * 5 + [False]
    for camera, lo, hi in [("image", 0, 200), ("wrist_image", 255, 55)]:
        dataset = Cosmos3LeRobotV3Dataset(
            root, mode="wam", horizon=4, camera_mode=camera, image_size=16
        )
        sample = dataset[1]
        np.testing.assert_allclose(sample["video"][:, 0, 2, 2], lo, atol=3)
        np.testing.assert_allclose(sample["video"][:, 0, 13, 13], hi, atol=3)
    convert([path], root, include_wrist=False, overwrite=True)
    assert len(list(root.rglob("*.mp4"))) == 1


def test_v3_reads_episode_offsets_in_shared_video_and_parquet(tmp_path):
    """Two episodes can reference different ranges of the same v3 files."""
    pytest.importorskip("cosmos_framework")
    pytest.importorskip("lerobot.datasets.video_utils")
    import pyarrow as pa
    import pyarrow.parquet as pq

    from rlinf.data.datasets.cosmos3.lerobot_v3_dataset import Cosmos3LeRobotV3Dataset
    from rlinf.data.datasets.cosmos3.lerobot_v3_writer import (
        IMAGE,
        WRIST,
        Cosmos3LeRobotV3Writer,
    )

    root = tmp_path / "v3"
    writer = Cosmos3LeRobotV3Writer(root)
    values = np.arange(12, dtype=np.uint8) * 16
    rgb = np.broadcast_to(values[:, None, None, None], (12, 16, 16, 3))
    controls = np.zeros((12, 7), np.float32)
    controls[:, 0] = np.arange(12) / 12
    writer.add_episode("move", controls, rgb, wrist_images=255 - rgb)
    writer.finish()
    parquet = next(root.glob("data/*/*.parquet"))
    table = pq.read_table(parquet)
    for name, values in {
        "frame_index": np.arange(12) % 6,
        "timestamp": (np.arange(12) % 6) / 20,
        "episode_index": np.arange(12) // 6,
    }.items():
        table = table.set_column(
            table.schema.get_field_index(name), name, pa.array(values)
        )
    pq.write_table(table, parquet)
    meta = next(root.glob("meta/episodes/*/*.parquet"))
    episode = pq.read_table(meta).to_pylist()[0]
    rows = []
    for i in range(2):
        row = dict(
            episode,
            episode_index=i,
            length=6,
            dataset_from_index=i * 6,
            dataset_to_index=(i + 1) * 6,
        )
        for key in (IMAGE, WRIST):
            row[f"videos/{key}/from_timestamp"] = i * 6 / 20
            row[f"videos/{key}/to_timestamp"] = (i + 1) * 6 / 20
        rows.append(row)
    pq.write_table(pa.Table.from_pylist(rows), meta)
    info_file = root / "meta/info.json"
    info = json.loads(info_file.read_text())
    info.update(total_episodes=2, splits={"train": "0:2"})
    info_file.write_text(json.dumps(info))

    ds = Cosmos3LeRobotV3Dataset(
        root,
        mode="forward_dynamics",
        horizon=4,
        history=4,
        image_size=(16, 32),
        camera_mode="concat_view",
    )
    from omegaconf import OmegaConf

    from rlinf.data.datasets.cosmos3_keyframes import Cosmos3KeyframeDataset

    resets = Cosmos3KeyframeDataset(
        OmegaConf.create(
            {
                "root": str(root),
                "keyframes": [
                    {"episode_index": 1, "frame_index": 4, "history_length": 4}
                ],
            }
        ),
        (16, 32),
        condition_frame_length=5,
    )
    kir = resets[0]
    np.testing.assert_allclose(
        kir["start_items"][0]["image"][0, 0, 0] * 255, 96, atol=2
    )
    np.testing.assert_allclose(
        [item["image"][0, 0, 0].item() * 255 for item in kir["target_items"]],
        [112, 128, 144, 160],
        atol=2,
    )
    np.testing.assert_array_equal(
        [item["action"].tolist() for item in kir["target_items"]],
        table["cosmos_action"].to_pylist()[6:10],
    )

    assert len(ds) == 4
    sample = ds[3]
    assert sample["future"].shape == (4, 16, 32, 3)
    np.testing.assert_allclose(
        sample["context"][:, 0, 0, 0], [96, 96, 96, 96, 112], atol=2
    )
    np.testing.assert_allclose(
        sample["future"][:, 0, 0, 0], [128, 144, 160, 176], atol=2
    )
    np.testing.assert_allclose(
        sample["actions"], table["cosmos_action"].to_pylist()[7:11]
    )


def test_v3_writer_preserves_explicit_cosmos_actions(tmp_path):
    """Rollout writers can store raw normalized 10D actions alongside 7D controls."""
    pytest.importorskip("cosmos_framework")
    pytest.importorskip("lerobot.datasets.video_utils")
    import pyarrow.parquet as pq
    import torch

    from rlinf.data.datasets.cosmos3.lerobot_v3_dataset import Cosmos3LeRobotV3Dataset
    from rlinf.data.datasets.cosmos3.lerobot_v3_writer import Cosmos3LeRobotV3Writer

    root = tmp_path / "rollout"
    writer = Cosmos3LeRobotV3Writer(root)
    rgb = np.zeros((6, 16, 16, 3), dtype=np.uint8)
    controls = np.zeros((5, 7), dtype=np.float32)
    controls[:, -1] = [-1, 1, -1, 1, -1]
    raw_10d = np.arange(50, dtype=np.float32).reshape(5, 10) / 25.0 - 0.5
    with pytest.raises(ValueError, match="finite 10D cosmos_actions"):
        writer.add_episode("move", controls, rgb, cosmos_actions=raw_10d[:4])
    bad_10d = raw_10d.copy()
    bad_10d[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite 10D cosmos_actions"):
        writer.add_episode("move", controls, rgb, cosmos_actions=bad_10d)
    writer.add_episode("move", controls, rgb, cosmos_actions=raw_10d)
    writer.finish()

    table = pq.read_table(next(root.glob("data/*/*.parquet")))
    stored_10d = np.asarray(table["cosmos_action"].to_pylist(), dtype=np.float32)
    np.testing.assert_array_equal(stored_10d[:-1], raw_10d)
    np.testing.assert_array_equal(stored_10d[-1], np.zeros(10, dtype=np.float32))
    assert table["action_valid"].to_pylist() == [True] * 5 + [False]

    direct = Cosmos3LeRobotV3Dataset(
        root, mode="forward_dynamics", horizon=4, history=0, image_size=16
    )
    fallback = Cosmos3LeRobotV3Dataset(
        root,
        mode="forward_dynamics",
        horizon=4,
        history=0,
        image_size=16,
        prefer_cosmos_action=False,
    )
    torch.testing.assert_close(direct[0]["actions"], torch.from_numpy(raw_10d[:4]))
    assert not torch.allclose(direct[0]["actions"], fallback[0]["actions"])


def test_wam_success_only_filters_pace_rollouts_while_keeping_expert_datasets(tmp_path):
    """wam_success_only drops failed PACE episodes without affecting expert roots."""
    pytest.importorskip("cosmos_framework")
    pytest.importorskip("lerobot.datasets.video_utils")
    from omegaconf import OmegaConf

    from rlinf.config import validate_sft_cfg
    from rlinf.data.datasets.cosmos3 import build_cosmos3_sft_dataloader
    from rlinf.data.datasets.cosmos3.lerobot_v3_dataset import Cosmos3LeRobotV3Dataset
    from rlinf.data.datasets.cosmos3.lerobot_v3_writer import (
        Cosmos3LeRobotV3Writer,
        action_stats_file,
    )
    from toolkits.cosmos3.pace_dataset import action_stats_digest

    def write_v3(root: Path, tasks: list[str]) -> None:
        writer = Cosmos3LeRobotV3Writer(root)
        rgb = np.zeros((6, 16, 16, 3), dtype=np.uint8)
        controls = np.zeros((5, 7), dtype=np.float32)
        for task in tasks:
            writer.add_episode(task, controls, rgb)
        writer.finish()

    expert = tmp_path / "expert"
    rollout = tmp_path / "rollout"
    write_v3(expert, ["expert task"])
    write_v3(rollout, ["rollout pass", "rollout fail"])
    manifest = {
        "action_stats_sha256": action_stats_digest(action_stats_file(None)),
        "episodes": [
            {"episode_index": 0, "success": True},
            {"episode_index": 1, "success": False},
        ],
    }
    (rollout / "pace.json").write_text(json.dumps(manifest))

    unfiltered = Cosmos3LeRobotV3Dataset(
        [expert, rollout], mode="wam", horizon=4, image_size=16, success_only=False
    )
    filtered = Cosmos3LeRobotV3Dataset(
        [expert, rollout], mode="wam", horizon=4, image_size=16, success_only=True
    )
    assert sorted(ep.task for ep, _ in unfiltered.episodes) == [
        "expert task",
        "rollout fail",
        "rollout pass",
    ]
    assert sorted(ep.task for ep, _ in filtered.episodes) == [
        "expert task",
        "rollout pass",
    ]

    cfg = OmegaConf.create(
        {
            "actor": {
                "seed": 1140,
                "micro_batch_size": 1,
                "global_batch_size": 1,
                "model": {
                    "model_type": "cosmos3",
                    "model_path": str(tmp_path),
                    "action_horizon": 4,
                    "fps": 20,
                    "image_size": [16, 16],
                },
            },
            "runner": {},
            "data": {
                "data_type": "pace",
                "train_data_paths": str(rollout),
                "split": "train",
                "val_ratio": 0.0,
                "pace": {
                    "wam_data_paths": [str(expert), str(rollout)],
                    "wam_success_only": True,
                    "update_probability": 0.5,
                    "history": 0,
                    "stride": 1,
                },
            },
        }
    )
    validate_sft_cfg(cfg)
    loader, _ = build_cosmos3_sft_dataloader(cfg, cfg.data.train_data_paths)
    assert sorted(ep.task for ep, _ in loader.loaders["pace"].dataset.episodes) == [
        "rollout fail",
        "rollout pass",
    ]
    assert sorted(ep.task for ep, _ in loader.loaders["wam"].dataset.episodes) == [
        "expert task",
        "rollout pass",
    ]

    bad_cfg = cfg.copy()
    bad_cfg.data.pace.wam_success_only = "yes"
    with pytest.raises(ValueError, match="wam_success_only must be a boolean"):
        validate_sft_cfg(bad_cfg)

    (rollout / "pace.json").write_text(
        json.dumps(
            {
                "action_stats_sha256": manifest["action_stats_sha256"],
                "episodes": [{"episode_index": 0, "success": True}],
            }
        )
    )
    with pytest.raises(ValueError, match="Missing success labels"):
        Cosmos3LeRobotV3Dataset(
            rollout, mode="wam", horizon=4, image_size=16, success_only=True
        )
