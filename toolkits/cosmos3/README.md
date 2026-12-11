# Cosmos3 Tools

Use [`eval_cosmos3_closed_loop.py`](../../examples/embodiment/eval_cosmos3_closed_loop.py) for SGLang inference and [`train_embodied_agent.py`](../../examples/embodiment/train_embodied_agent.py) for native WoVR training. Both entries use `cosmos.share_weights` to select shared or independent policy and simulator weights.

`SGLangEmbodiedWorker` generates native normalized 10D actions. `EnvWorker` runs `Cosmos3Env`, which sends those exact actions to the simulator's SGLang server for forward dynamics. `EmbodiedEvalRunner` feeds the final generated image back to the policy. This inference-only evaluation follows the existing rollout model configuration. The native training workflow is described below.

Both evaluation roles use `InferenceHTTPClient` for HTTP transport. `Cosmos3Client` requests decoded tensors from `/rollout/generate`; feedback uses raw frames without MP4 conversion. Each worker owns its client instance. Generation has no automatic retries.

The default uses one environment, one rollout stage, and one GPU. It starts from LIBERO-Spatial episode 1261, frame 0, then runs three chunks of 16 actions. Only the initial external/wrist images and instruction come from the dataset. Useful behavior depends on the checkpoint; the base Nano checkpoint is used first to exercise the pipeline.

From the RLinf checkout, prepare a virtual environment within the current workspace:

```bash
uv venv ../.venv --python 3.11
SGLANG_BUILD_RUST_EXTS=none uv --no-config pip install --python ../.venv/bin/python \
  -r examples/embodiment/requirements-cosmos3.txt
```

The requirements pin SGLang 0.5.19 at revision `0bcd822377da7b5718e674eaf9c870d349424dd1` and Torch 2.13.0. `--no-config` prevents RLinf's general dependency overrides from changing this runtime. Reuse the workspace environment if already created.

For a CUDA 13 build on an NVIDIA data center GPU with driver 570, use [`run_with_cuda_compat.sh`](../../examples/embodiment/run_with_cuda_compat.sh) to load project-local CUDA compatibility libraries. On Ubuntu 22.04 x86-64, prepare the verified package from [NVIDIA's repository](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/) from the RLinf checkout:

```bash
mkdir -p ../.cuda-compat/13.0
curl -fL \
  https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-compat-13-0_580.196.07-1ubuntu1_amd64.deb \
  -o ../.cuda-compat/13.0/cuda-compat-13-0.deb
printf '%s  %s\n' \
  b0ee4fb1f439e919ca5c5fd7c5cff3e8b8afdbdb0b5ee38f7c09c047ea41a035 \
  ../.cuda-compat/13.0/cuda-compat-13-0.deb | sha256sum -c -
dpkg-deb -x ../.cuda-compat/13.0/cuda-compat-13-0.deb ../.cuda-compat/13.0
```

This checks the package checksum and extracts the libraries into the workspace. Reuse this directory if already prepared. The wrapper defaults to `../.cuda-compat/13.0/usr/local/cuda-13.0/compat`, resolved relative to the checkout. Set `COSMOS3_CUDA_COMPAT_DIR` to the exact library directory for another layout. It prepends that directory to `LD_LIBRARY_PATH` for its command and child processes on driver 570; on drivers >=580 it preserves the existing library path. Other driver branches are rejected. See NVIDIA's [forward compatibility requirements](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html) for supported hardware and package combinations.

Configure checkpoint, dataset, and output paths in the YAML. Select an available physical GPU through `cluster.component_placement`; the default `env,rollout: 0` uses GPU 0. For GPU 5, set `env,rollout: 5`. RLinf discovers physical devices through NVML, so `CUDA_VISIBLE_DEVICES` alone does not select worker placement. Run a local single-node smoke test with prepared local assets:

```bash
env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
  RAY_ADDRESS=local PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 \
  XDG_CACHE_HOME="$PWD/../.cache" \
  CUDA_CACHE_PATH="$PWD/../.cache/cuda" TRITON_CACHE_DIR="$PWD/../.cache/triton" \
  bash examples/embodiment/run_with_cuda_compat.sh ../.venv/bin/python \
  examples/embodiment/eval_cosmos3_closed_loop.py \
  runner.logger.log_path=/shared/cosmos3/run-001
```

`RAY_ADDRESS=local` creates an independent Ray session for this single-node test. Removing proxy variables lets the server health check connect directly. These settings belong to the launch command; the CUDA wrapper only configures library loading. For Ray temporary data on shared storage, set `RAY_TMPDIR` to a short path or short symlink to that storage, because Unix socket paths have a length limit.

By default, `cosmos.share_weights=true` launches one model instance for both roles from `rollout.model.model_path`. A caller-owned server can be used with `rollout.sglang.launch_server=false` and `rollout.sglang.server_urls='[http://host:30000]'`; it is left running. The entry checks the advertised checkpoint path. Use ordinary inference mode and leave action normalization statistics unset.

For independent weights, set `cosmos.share_weights=false`, choose `cosmos.simulator.model_path`, and add a `simulator` component placement for its server, for example GPU `1` while `env,rollout` uses GPU `0`. Other simulator serving settings inherit `rollout.sglang` and can be overridden under `cosmos.simulator.sglang`; checkpoint, launch mode, URLs, and worker names are independently configured. An external simulator uses `cosmos.simulator.sglang.launch_server=false` and its own `cosmos.simulator.sglang.server_urls`. Each role's checkpoint is checked separately. Cleanup stops only servers launched by the entry, including after failed warmup. Shared mode requires `cosmos.simulator.model_path=null` and empty simulator server URLs. The LIBERO comparison entry currently requires shared mode.

Set `env.eval.debug.save_artifacts=true` to record a run, using a new artifact directory. Under `<log_path>/artifacts`, inspect `config.json`, `server.json`, and `episode_000/`. `server.json` identifies sharing mode and both role servers. Each `cycle_000/`-style directory retains the input canvas, `actions_native.npy`, dynamics request/response, predicted video, next image, and status. The episode's `closed_loop.mp4` omits repeated conditioning frames. Rewards are interface placeholders; metrics report generated length/chunk count, not task success. Artifact recording is disabled by default.

For one cycle, override both `env.eval.max_episode_steps=16` and `env.eval.max_steps_per_rollout_epoch=16`. For submitted compute tasks, use the same entry, shared paths, and a fixed code snapshot. In a multi-node Ray allocation, use its cluster address instead of `RAY_ADDRESS=local`. Choose compatibility libraries on each execution node before starting Ray there; do not propagate a driver-570 override blindly to nodes with newer drivers. On a shared host, inspect and stop only your run's processes before reusing its GPU.

CPU tests exercise real worker inference/step methods against a fake HTTP service, including exact action handoff and three-cycle image feedback. A real Nano run on an A800 with driver `570.172.08`, compatibility libraries `580.196.07`, Torch `2.13.0+cu130`, and SGLang `0.5.19` also completed three cycles: 48 action steps and a 49-frame stitched video. Artifact checks confirmed finite `(16, 10)` actions per cycle, exact action transfer, and exact image feedback between cycles. This validates inference and feedback wiring; task quality requires a separate evaluation.

## Native WoVR training

Run the standard embodied trainer with `cosmos3_wovr` after setting the Cosmos checkpoint, LeRobot keyframes and reward checkpoint in the [training configuration](../../examples/embodiment/config/cosmos3_wovr.yaml).

```bash
bash examples/embodiment/run_embodiment.sh cosmos3_wovr
```

The default configuration places the FSDP actor, rollout worker and world-model environment on GPUs 0, 1 and 2 respectively. Shared mode publishes actor weights to the rollout and simulator replicas. For a frozen independent simulator, set `cosmos.share_weights=false` and `cosmos.simulator.model_path`. Use `runner.resume_dir` to restore a standard embodied checkpoint.

The [English guide](../../docs/source-en/rst_source/evaluations/guides/cosmos3_sglang.rst) and [Chinese guide](../../docs/source-zh/rst_source/evaluations/guides/cosmos3_sglang.rst) include the native SDK revision, asset requirements and commands for both weight modes.

### Third-person Cosmos3 Edge

On baidu-h800, launch the [single-view recipe](../../examples/embodiment/config/cosmos3_wovr_edge_third.yaml) from the RLinf checkout:

```bash
bash examples/embodiment/run_cosmos3_wovr.sh --config-name cosmos3_wovr_edge_third
```

For LeRobot v3 resets, set `env.train.dataset.root` to a v3 dataset directory or a PACE collection root. For a collection, add the shard directory name (for example, `"shard": "shard-001"`) to each manifest entry. Episode IDs are local to the shard and frame indices are local to the episode. With `frame_index: 84` and `history_length: 4`, Cosmos conditions on frame 0 and frames 81–84 with the actions from rows 80–83. At the start of an episode, missing history repeats frame 0 with zero actions. Curated v2 resets already store each local frame's incoming action.

The recipe initializes the actor, rollout, and shared simulator from the online tensors in the step-3000 SFT checkpoint. `actor.model.model_path` supplies the native config and processor. Set `COSMOS3_EDGE_THIRD_SFT_WEIGHTS` to select another compatible `full_weights.pt`. The actor attaches native LoRA after the restore. Initial resets, KIR history, generated observations, and the reward classifier use the full 256×256 third-person view.

Set `runner.val_check_interval` to a positive number of updates to enable periodic evaluation in LIBERO physics. The evaluation uses Euler Flow ODE with four steps and shift 1. Training retains per-step action exploration for GRPO. Set `COSMOS3_EDGE_THIRD_ACTION_STATS` to override the checkpoint's LIBERO action statistics.

### Batch SFT checkpoint evaluation

From the baidu-h800 RLinf checkout, pass checkpoint directories or a parent containing `global_step_*` directories:

```bash
python="$PWD/../.baidu-h800-grpo/runtime/venv/bin/python"
"$python" -m toolkits.cosmos3.evaluate_sft_checkpoints \
  /path/to/checkpoints/global_step_2000 /path/to/checkpoints/global_step_3000 \
  --gpus 0 1 2 3 4 5 6 7 --output ../runs/spatial-sft-eval
```

The script reads each SFT run's `tensorboard/config.yaml` for the camera mode and action statistics. It evaluates single-view Cosmos3 Edge online weights in LIBERO Spatial with Euler Flow ODE, four denoising steps, and shift 1. By default, each checkpoint uses 50 official reset states per task and a 480-step limit. `--tasks`, `--trials-per-task`, and `--horizon` can select a smaller run. `--batch-size` sets the number of LIBERO environments per GPU. Supply `--training-config` when the checkpoints have been copied away from their original run structure.

Each checkpoint has `results.json` and one MP4 per episode under `videos/task-NN/`. Videos contain the initial observation and all following frames up to success or the horizon. `summary.csv` accumulates overall and per-task rates after each checkpoint finishes. If a checkpoint fails, the script preserves its shard logs, evaluates the remaining checkpoints, and returns a nonzero exit code.

### PACE on LIBERO Spatial

The PACE collector runs the single-view policy in LIBERO physics. Each new shard is a LeRobot v3 dataset. Each row stores the observation before the action, the original normalized 10D policy output in `cosmos_action`, and the 7D controller action in `action` with the gripper converted to +1 open and −1 closed. The last observation has `action_valid=false`. The manifest records the policy checkpoint, reset, and action statistics. The SFT stage reads these episodes with a reference frame and four history frames and supervises the next video chunk with `forward_dynamics`.

Run from the existing RLinf checkout on baidu-h800:

```bash
bash examples/embodiment/run_cosmos3_wovr_pace.sh
```

The launcher prints the PID, run directory, and path to `collect.log`. Pass Hydra overrides as script arguments to change placement, parallelism, or the dataset budget.

After collection, set `run` to the printed run directory and launch the RLinf FSDP SFT worker:

```bash
bash examples/sft/run_cosmos3_pace_sft.sh "data.train_data_paths=$run/lerobot"
```

On eight H800s, the collection recipe runs 384 LIBERO environments across RLinf workers, with 48 environments and a policy batch of 48 per GPU. It collects 150 trajectories per task. `lerobot/collection.json` verifies the task, seed, and reset IDs across all rank shards. To collect on fewer GPUs, set both `cluster.component_placement.env` and `cluster.component_placement.rollout` and choose a divisible `env.eval.total_num_envs`.

The SFT recipe uses all visible GPUs and defaults to a global batch of eight. Set `cluster.component_placement.actor` to select cards. The global batch must be divisible by the per-GPU microbatch times the number of actor ranks. Each checkpoint includes the training state and an export under `actor/model_state_dict/full_weights.pt`.

For offline joint SFT from the official Edge release, put the local model in
`Cosmos3-Edge/` and the converted demonstrations in
`datasets/LIBERO_LeRobot_v3/libero_spatial/` alongside the repository. Activate
the environment and run the foreground job from the repository root:

```bash
source .venv/bin/activate
bash examples/sft/run_vla_sft.sh libero_spatial_sft_cosmos3_edge
```

The Edge recipe loads the bundled transformer, processor and Wan VAE from
`actor.model.model_path`. It defaults to `actor.model.sft_weights_path: null`
and uses 70% of optimizer steps for dynamics and 30% for WAM in expectation.
On four GPUs it trains with 16 samples per GPU and a global batch of 64.
The SFT runner trains for 10,000 optimizer steps. Every 1,000 steps it saves a
checkpoint and evaluates WAM task success in LIBERO physics using `env.eval`
and `rollout` from the same YAML. Across four GPUs, 64 parallel environments cover the 500 official
Spatial resets in eight rounds, with a 240-step limit per episode. Evaluation
metrics go to the training logger. Video recording is disabled by default.
To start a new run
from an RLinf SFT export, keep the same base directory and set
`actor.model.sft_weights_path` to the export's `actor/model_state_dict/full_weights.pt`.
To resume the same optimizer and step, set `runner.resume_dir` to its
`checkpoints/global_step_N` directory.

Set `data.pace.update_probability` to sample the training objective once per optimizer step. It defaults to 1 for PACE forward dynamics. For example, `data.pace.update_probability=0.7` selects PACE with probability 0.7 and LIBERO WAM with probability 0.3. All ranks and accumulation microbatches use the selected objective. For joint training on LeRobot v3, set `data.train_data_paths` to a suite directory or list of suites. Both objectives use those episodes. When training forward dynamics on legacy PACE shards, set `data.pace.wam_data_paths` to the separate LIBERO v3 demonstrations. A probability of 0 uses LIBERO WAM only. With `p < 1`, the `train/pace_update` metric is 1 on a PACE step and 0 on a WAM step.

Convert official 20 FPS LIBERO demos with `python -m toolkits.cosmos3.convert_libero_hdf5_to_lerobot_v3 --input-dir <hdf5-dir> --output-dir <new-v3-root>`. Each episode stores upright RGB video, 7D `action` (translation, axis-angle, signed gripper in [−1, 1], with +1 open and −1 closed), and 10D `cosmos_action` (translation, the first two rotation-matrix columns, gripper, normalized with the bundled LIBERO `global_raw` quantiles). The last 7D channel is named `gripper_open_signed` in the v3 feature metadata. The Cosmos3 loaders in RLinf preserve its scale. Older LIBERO v3 roots without that field name use [0, 1] openness. The reader uses `cosmos_action` when present and derives it from `action` otherwise. The last image is available as a prediction target and has `action_valid=False`.

For new rollouts, create a `Cosmos3LeRobotV3Writer` in a new output directory, call `add_episode(task, actions, images, cosmos_actions=native_actions, wrist_images=wrist_images)` for each episode, and call `finish()` once. Supply upright RGB observations, one more observation than actions, and 7D controls with signed gripper in [−1, 1], with +1 open and −1 closed. Negate the executed LIBERO gripper command before passing the 7D actions to the writer. Pass `cosmos_actions` to preserve the policy's raw normalized 10D outputs directly, or omit it to derive them from the 7D controls. The writer stores both action representations and marks the terminal row. Each episode has one frame parquet and one MP4 per available camera. [Writer API](../../rlinf/data/datasets/cosmos3/lerobot_v3_writer.py)

To refresh the simulator after GRPO, run the same collection recipe with `actor.model.wovr.lora_enabled=true`, `runner.ckpt_path` set to the GRPO actor's `full_weights.pt`, and `env.eval.pace.seeds='[3,4]'`. Set `actor.model.sft_weights_path` in the SFT recipe to initialize from `WM_Base`.

Set `cosmos.share_weights=false` in the WoVR trainer, `cosmos.simulator.model_path` to the native Edge model directory supplying the architecture and processor, and `cosmos.simulator.sft_weights_path` to the PACE output. The independent simulator uses the resulting online weights during the next policy-training stage.

## GRPO in LIBERO-Spatial

To use LIBERO physics and task-success rewards, set `actor.model.model_path` and `env.train.action_stats_path` in the [LIBERO training configuration](../../examples/embodiment/config/libero_spatial_grpo_cosmos3.yaml), then run:

```bash
bash examples/embodiment/run_embodiment.sh libero_spatial_grpo_cosmos3
```

The default placement uses GPU 0 for the actor and GPU 1 for rollout and LIBERO rendering. Install the native Cosmos SDK and the LIBERO environment with `requirements/install.sh embodied --model cosmos3 --env libero` using the SDK revision in the guides above.
