# MolmoAct2 Local Setup

This is the setup path verified on this machine (`presto`, Debian 11, NVIDIA
driver `560.35.05`, RTX A6000 GPUs). The YAM and DROID servers, checkpoint
loads, dummy inference, and ManiSkill evals all worked.

## 1. Clone The Repo

The upstream repo currently has at least one missing Git LFS test artifact. If a
normal clone fails during checkout, clone with LFS smudge disabled:

```bash
cd /home/aneeshe/projects
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/allenai/molmoact2.git
cd molmoact2
```

If the clone already partially succeeded, this can usually finish the checkout:

```bash
cd /home/aneeshe/projects/molmoact2
GIT_LFS_SKIP_SMUDGE=1 git restore --source=HEAD :/
git add -A
git restore --staged EVA_DROID YAM lerobot 2>/dev/null || true
```

The missing LFS artifact is in test data and is not needed for the YAM sim/server
path.

## 2. Install `uv`

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"
uv --version
```

If `uv` is not on `PATH`, call it directly as `/home/aneeshe/.local/bin/uv`.

## 3. Create The Python Environment

From the repo root:

```bash
cd /home/aneeshe/projects/molmoact2
uv sync
```

This creates `.venv/` and installs CUDA PyTorch, SAPIEN, ManiSkill, FastAPI, and
the MolmoAct2 server dependencies. On this machine it selected CPython 3.12,
which worked.

Quick CUDA check:

```bash
uv run python - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
print("device_count", torch.cuda.device_count())
print("device0", torch.cuda.get_device_name(0))
PY
```

## 4. Check Vulkan, SAPIEN, And ManiSkill

These are the important low-level checks. On the previous machine, this is where
things failed.

```bash
vulkaninfo --summary
```

```bash
uv run python - <<'PY'
import sapien
print("sapien", getattr(sapien, "__version__", "unknown"))
print("cpu", sapien.Device("cpu"))
print("cuda:0", sapien.Device("cuda:0"))
PY
```

```bash
CUDA_VISIBLE_DEVICES=0 uv run python - <<'PY'
import mani_skill, gymnasium as gym
import mani_skill.envs
print("mani_skill", getattr(mani_skill, "__version__", "unknown"))
env = gym.make("PickCube-v1", obs_mode="state", render_mode="rgb_array", num_envs=1)
obs, info = env.reset(seed=0)
print("PickCube reset OK")
env.close()
PY
```

## 5. Download Simulation Assets

Download MolmoAct2's custom robot assets:

```bash
uv run python sim_eval/scripts/download_assets.py
```

Download the standard ManiSkill YCB object pack used by the put-everything-in-box
tasks:

```bash
uv run python -m mani_skill.utils.download_asset ycb -y
```

Smoke-test the actual MolmoAct2 sim environments:

```bash
CUDA_VISIBLE_DEVICES=0 uv run python - <<'PY'
import gymnasium as gym
from sim_eval.tasks import *  # noqa: F401,F403

for env_id in ["BimanualYAMPutEverythingInBox-v1", "DroidPutEverythingInBox-v1"]:
    print("making", env_id)
    env = gym.make(
        env_id,
        obs_mode="rgb",
        control_mode="pd_joint_pos",
        render_mode="rgb_array",
        max_episode_steps=5,
        reward_mode="none",
        sensor_configs=dict(shader_pack="rt-fast"),
        sim_config=dict(sim_freq=150, control_freq=30),
    )
    obs, info = env.reset(seed=0)
    print(env_id, "sensors =", list((obs.get("sensor_data") or {}).keys()))
    frame = env.render()
    print(env_id, "render =", getattr(frame, "shape", None), getattr(frame, "dtype", None))
    env.close()
PY
```

Expected YAM sensors include:

```text
base_camera, top_cam, left_cam, right_cam
```

## 6. Download Checkpoints

The YAM checkpoint is about 21 GB in the Hugging Face cache.

```bash
export HF_HUB_ENABLE_HF_TRANSFER=1
uv run hf download allenai/MolmoAct2-BimanualYAM
```

The DROID checkpoint is a similar size:

```bash
export HF_HUB_ENABLE_HF_TRANSFER=1
uv run hf download allenai/MolmoAct2-DROID
```

The verified snapshots landed under:

```text
~/.cache/huggingface/hub/models--allenai--MolmoAct2-BimanualYAM
~/.cache/huggingface/hub/models--allenai--MolmoAct2-DROID
```

## 7. Start The YAM Server

Pick an idle GPU first:

```bash
nvidia-smi --query-gpu=index,name,memory.used,memory.free --format=csv,noheader
```

Example using physical GPU 1 and binding locally:

```bash
CUDA_VISIBLE_DEVICES=1 uv run python examples/yam/host_server_yam.py \
  --host 127.0.0.1 \
  --port 8202 \
  --dtype bfloat16
```

For LAN access, bind to all interfaces:

```bash
CUDA_VISIBLE_DEVICES=1 uv run python examples/yam/host_server_yam.py \
  --host 0.0.0.0 \
  --port 8202 \
  --dtype bfloat16
```

Useful startup flags:

```bash
--no-warmup    # skip the startup dummy inference
--cuda-graph   # faster action expert, uses more VRAM
```

On this machine, bf16 server load used about 11 GB VRAM before inference.

## 8. YAM Health Check

In another shell:

```bash
curl -s http://127.0.0.1:8202/act
```

Expected shape of the response:

```json
{
  "status": "ok",
  "repo_id": "allenai/MolmoAct2-BimanualYAM",
  "norm_tag": "yam_dual_molmoact2",
  "dtype": "torch.bfloat16",
  "num_cameras": 3,
  "state_dim": 14
}
```

## 9. Dummy Inference Smoke Test

```bash
uv run python - <<'PY'
import json_numpy
import numpy as np
import requests

json_numpy.patch()
img = np.zeros((180, 320, 3), dtype=np.uint8)
payload = {
    "top_cam": img,
    "left_cam": img,
    "right_cam": img,
    "instruction": "put everything into the box",
    "state": np.zeros(14, dtype=np.float32),
    "num_steps": 1,
}
r = requests.post("http://127.0.0.1:8202/act", data=json_numpy.dumps(payload), timeout=180)
print("status", r.status_code)
print(r.text[:500])
if r.ok:
    data = json_numpy.loads(r.text)
    actions = data["actions"]
    print("actions_shape", actions.shape, "dtype", actions.dtype, "dt_ms", data["dt_ms"])
PY
```

Verified result on this machine:

```text
status 200
actions_shape (30, 14) dtype float32
```

## 10. YAM End-To-End Sim Eval

Keep the YAM server running, then:

```bash
CUDA_VISIBLE_DEVICES=0 uv run python -m sim_eval.run_eval \
  --policy-type remote-yam \
  --remote-url http://127.0.0.1:8202/act \
  -e BimanualYAMPutEverythingInBox-v1 \
  -n 1 \
  --max-episode-steps 1 \
  --n-action-steps 1 \
  --no-save-video \
  --output-dir /home/aneeshe/projects/molmoact2/sim_eval/outputs/smoke
```

This exercises ManiSkill, the YAM observation adapter, the HTTP client, and the
live MolmoAct2 server. The verified run wrote:

```text
/home/aneeshe/projects/molmoact2/sim_eval/outputs/smoke_20260614/20260614_211137/results.json
```

For a real out-of-the-box YAM rollout, use a longer horizon. A 400-step run can
fail simply because it stops too early. The verified successful run used the
default YAM action-chunk behavior with `--max-episode-steps 2000` and succeeded
after 1029 steps:

```bash
CUDA_VISIBLE_DEVICES=2 uv run python -m sim_eval.run_eval \
  --policy-type remote-yam \
  --remote-url http://127.0.0.1:8202/act \
  -e BimanualYAMPutEverythingInBox-v1 \
  -n 1 \
  --max-episode-steps 2000 \
  --output-dir /home/aneeshe/projects/molmoact2/sim_eval/outputs/yam_long
```

Verified output:

```text
/home/aneeshe/projects/molmoact2/sim_eval/outputs/yam_long_20260614/20260614_214443/results.json
/home/aneeshe/projects/molmoact2/sim_eval/outputs/yam_long_20260614/20260614_214443/videos/BimanualYAMPutEverythingInBox-v1/ep000.mp4
```

Result:

```text
success=true
steps=1029
video=1280x720, 30 FPS, 34.33s
```

## 11. DROID / Franka Sim Eval

Start the DROID server:

```bash
CUDA_VISIBLE_DEVICES=1 uv run python examples/droid/host_server_droid.py \
  --host 127.0.0.1 \
  --port 8000 \
  --dtype bfloat16
```

If the DROID server fails with:

```text
MolmoAct2ForConditionalGeneration.predict_action() got an unexpected keyword argument 'action_mode'
```

use the local compatibility fix in this checkout: the server should pass
`inference_action_mode="continuous"` instead of `action_mode="continuous"`.

Health check:

```bash
curl -s http://127.0.0.1:8000/act
```

Run the Franka/DROID task:

```bash
CUDA_VISIBLE_DEVICES=2 uv run python -m sim_eval.run_eval \
  --policy-type remote-droid \
  --remote-url http://127.0.0.1:8000/act \
  -e DroidPutEverythingInBox-v1 \
  -n 1 \
  --max-episode-steps 2000 \
  --output-dir /home/aneeshe/projects/molmoact2/sim_eval/outputs/droid_long
```

Verified output:

```text
/home/aneeshe/projects/molmoact2/sim_eval/outputs/droid_long_20260614/20260614_215019/results.json
/home/aneeshe/projects/molmoact2/sim_eval/outputs/droid_long_20260614/20260614_215019/videos/DroidPutEverythingInBox-v1/ep000.mp4
```

Result:

```text
success=true
steps=377
video=1280x720, 30 FPS, 12.60s
```

## 12. Copy Videos From SSH

From your local machine:

```bash
scp <user>@<host>:/home/aneeshe/projects/molmoact2/sim_eval/outputs/yam_long_20260614/20260614_214443/videos/BimanualYAMPutEverythingInBox-v1/ep000.mp4 .
scp <user>@<host>:/home/aneeshe/projects/molmoact2/sim_eval/outputs/droid_long_20260614/20260614_215019/videos/DroidPutEverythingInBox-v1/ep000.mp4 .
```

## Known Good Summary

These checks passed on this machine:

```text
vulkaninfo --summary                 OK
sapien.Device("cpu")                 OK
sapien.Device("cuda:0")              OK
ManiSkill PickCube-v1 reset          OK
BimanualYAMPutEverythingInBox reset  OK
DroidPutEverythingInBox reset        OK
YAM server /act health               OK
YAM dummy POST /act                  OK, actions shape (30, 14)
One-step remote-yam sim eval         OK
YAM 2000-step rollout                OK, success at 1029 steps
DROID server /act health             OK
DROID 2000-step rollout              OK, success at 377 steps
```

After testing, stop the server with `Ctrl-C` so the GPU is released.
