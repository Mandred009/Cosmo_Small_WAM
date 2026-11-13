# Cosmo

A small PyTorch world-model project for learning the components from scratch:
a spatial VAE, an image diffusion transformer (DiT), and an action-conditioned
next-frame predictor. LIBERO supplies the simulation environment for collecting
random-play trajectories and testing the training pipeline.

The project currently supports data collection and model training. Reverse
diffusion sampling, multi-step rollout evaluation, and action generation are
not implemented yet. The world model predicts the next frame conditioned on
proposed actions; it does not choose actions itself.

## Setup

Use Python 3.11 and run the commands from this repository's root:

```bash
conda create -n cosmo python=3.11 pip -y
conda activate cosmo
python -m pip install -r requirements.txt
```

If `cosmo` already exists, activate it and install the requirements. For a CUDA
setup requiring a specific PyTorch build, install that build first; the
requirements accept an existing compatible installation. LIBERO's simulation
dependencies require NumPy 1.x, which is constrained in `requirements.txt`.

For simulation, also install LIBERO from a source checkout containing its assets:

```bash
# Existing checkout on this machine:
python -m pip install -e ~/openpi/third_party/libero

# Alternatively, clone and install it at a location you choose:
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git /path/to/LIBERO
python -m pip install -e /path/to/LIBERO
```

Use `--libero-root /path/to/LIBERO` with `play_libero.py` for a custom checkout.
`eval_sim.py` imports LIBERO directly. LIBERO's top-level `libero/` folder has no
`__init__.py`, so an editable install is not importable; put the checkout on the venv's
path instead:

```bash
echo /path/to/LIBERO > .venv/lib/python3.11/site-packages/libero_checkout.pth
```
No policy server or downloaded demonstrations are needed to collect random play.

## Project files

| File | Purpose |
| --- | --- |
| `config.yaml` | VAE, DiT, diffusion, and world-model settings |
| `play_libero.py` | View simulation, collect random play, or replay demos |
| `convert_libero.py` | Convert LIBERO demos to episode files |
| `diffusion.py` | DDIM sampling used for world-model previews |
| `eval_rollout.py` | Closed-loop (autoregressive) rollout evaluation of a trained world model |
| `wam.py`, `train_wam.py` | World-action model: joint diffusion of next frame, next state and an action chunk |
| `eval_wam.py` | WAM evaluation: closed-loop rollout with predicted state, and policy action error |
| `eval_sim.py` | Closed-loop WAM policy evaluation in the LIBERO simulator (success rate) |
| `collect_play.py` | Goal-directed random play in LIBERO scenes (world-model training data) |
| `eval_dream.py` | Synthetic-data quality: WAM dreams whole episodes, replayed in the simulator for fidelity and validity |
| `benchmark_sim.py` | Full LIBERO benchmark over a run's tasks, one process per suite, per-suite summary |
| `embed_instructions.py` | Frozen language-model embeddings of task instructions (language conditioning) |
| `experiment.md`, `experiments/` | Experiment guideline, per-experiment configs and notes |
| `load_data.py` | Load episode images as tensors for VAE training |
| `vae_model.py`, `train_vae.py` | Spatial VAE and reconstruction/KL training |
| `dit_model.py`, `train_dit.py` | Single-frame latent diffusion baseline |
| `wm_model.py`, `train_wm.py` | History/action-conditioned next-frame diffusion |
| `utils.py` | YAML configuration loader |
| `requirements.txt` | Python dependencies for training and simulation |

With the default configuration, the VAE maps `[B, 3, 256, 256]` images to
`[B, 64, 16, 16]` latents. DiT uses 2x2 latent patches, giving 64 tokens per
frame. The world model compresses four history latents, concatenates that
context with the noisy target, and conditions its blocks on timestep, task,
actions, and current robot state.

## Workflow

```bash
conda activate cosmo
python play_libero.py --headless --num-demos 10 --steps 200 --out data/random_play
python load_data.py --batch-size 4
python train_vae.py --output-dir runs/vae_spatial
python train_wm.py
```

Use `python train_dit.py` for the single-frame diffusion baseline; its weights
are not a prerequisite for world-model training. Both diffusion trainers use
the spatial VAE checkpoint selected by `dit.train.vae_checkpoint` (overridable
under `wam.train`). See the sections below for short test runs and file formats.

## LIBERO viewer

Run from this directory with the environment already prepared:

```bash
conda activate cosmo
python play_libero.py
```

The window shows workspace and wrist cameras side by side. Press **Q** or
**Escape** to exit. The default controller makes exploratory motions; it is
not a trained policy and is not expected to solve the task.

Choose a task or record a headless preview:

```bash
python play_libero.py --suite libero_goal --task 2
python play_libero.py --headless --steps 100 --video videos/libero.mp4
```

Replay an existing LIBERO demonstration by restoring its simulator states:

```bash
python play_libero.py --suite libero_spatial --task 0 \
    --demo /path/to/matching_task_demo.hdf5 --episode 0
```

The demonstration must match the selected task. No dataset download or policy
server is required for exploratory motion. Demonstration replay requires an
original LIBERO HDF5 file containing `data/demo_N/states`.

The script uses the LIBERO source at `~/openpi/third_party/libero`. Override
with `--libero-root /path/to/LIBERO` if needed. Its path configuration is kept
in the project's `.libero/` directory. Headless rendering defaults to EGL;
set `MUJOCO_GL=osmesa` if your machine requires software rendering and has OSMesa
installed. Desktop viewing defaults to GLFW.

## Collect random-play episodes for VAE testing

```bash
conda activate cosmo
python play_libero.py --headless --num-demos 10 --steps 200 --size 256 --out data/random_play
```

This saves 10 episodes for the selected task, including unsuccessful episodes.
Each episode resets the simulator and uses seed `--seed + episode_index`.
Omit `--headless` to watch collection. Pressing Q saves the current partial
episode and stops collection. Existing episode files are never overwritten;
use a new `--seed` on subsequent runs to collect different trajectories.

Files are compressed NumPy archives under
`data/random_play/<suite>/<task>/episode_00000.npz`. For T transitions:

| Key | Shape / meaning |
| --- | --- |
| `agentview_rgb`, `eye_in_hand_rgb` | `(T+1, H, W, 3)`, upright RGB uint8 |
| `actions` | `(T, 7)`, controller inputs |
| `joint_pos`, `gripper_qpos`, `eef_pos`, `eef_quat` | Proprioception at all T+1 observations |
| `states` | Flattened simulator state at all T+1 observations |
| `rewards`, `dones`, `truncated`, `successes` | Per-transition signals; collection cutoff is marked as truncated |
| `timestamps` | `(T+1,)`, simulation seconds at 20 Hz |
| `seed`, `control_hz`, `suite`, `task`, `prompt`, `source`, `schema_version` | Episode metadata |

`actions[t]` maps observation `t` to observation `t+1`. Collection always runs
at 20 Hz; `--fps` only controls viewer pacing and video playback. With the
default 256px resolution, 200 steps store about 75 MiB of uncompressed RGB
per episode before compression; only one episode is buffered in memory.

Load frames for the VAE without needing a policy or demonstration download:

```python
from pathlib import Path
import numpy as np
import torch

path = next(Path('data/random_play').rglob('episode_*.npz'))
with np.load(path, allow_pickle=False) as episode:
    # A small minibatch, RGB in [0, 1], channels first.
    frames = episode['agentview_rgb'][:4].copy()
images = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
```

Hold out whole episodes for validation. Random motion is intended for testing
the data/training pipeline and does not guarantee diverse object interactions.

## Convert LIBERO demonstrations

`convert_libero.py` reads the openpi LeRobot dataset `physical-intelligence/libero`
(1693 demos, 40 tasks, 256px) from the Hugging Face cache, or from `--src`, and writes
one task's episodes in the format above. It requires `pyarrow`.

```bash
python convert_libero.py --list-tasks
python convert_libero.py --task 10        # "put the bowl on the plate", 49 episodes
```

Training on the converted demos is set up as experiment exp001; see `experiment.md`.

Differences from random play:

- No `joint_pos` or `states`: the dataset stores end-effector pose. Set `wam.model.proprio_source: eef_pose` in the experiment config; the state is then eef position, axis-angle
  and gripper width (7 values). `eef_quat` is reconstructed from the stored axis-angle.
- Frames are mirrored horizontally to undo the dataset's 180-degree rotation, matching
  `play_libero.py`. Pass `--keep-orientation` to keep the dataset's orientation.
- The dataset records at 10 Hz with no-op actions removed; random play uses 20 Hz.
  Actions are the same OSC_POSE controller inputs.
- N recorded rows give N observations and N-1 actions; the last transition is marked
  `truncated` and no episode is marked `done`.

## Load frames for VAE training

```bash
python load_data.py --batch-size 4
```

`load_data.py` reads all selected camera frames into RAM as uint8, then converts
each requested image to a channels-first float tensor in `[0, 1]`. It keeps
the recorded image resolution. This simple loader is intended for small local
tests. Use `--camera eye_in_hand_rgb` to load the wrist camera instead.

Use it in a training script:

```python
from torch.utils.data import DataLoader
from load_data import PlayDataset

dataset = PlayDataset('data/random_play')
loader = DataLoader(dataset, batch_size=4, shuffle=True)

for images in loader:
    images = images.to(device)
    mean, log_var, reconstructed = vae_model(images)
    # Compute reconstruction + KL loss, then backpropagate.
```

For validation, place held-out episodes in a separate directory and create
another dataset for that directory; do not randomly split frames from the same
episode between training and validation.

## Train the VAE

```bash
conda activate cosmo
python train_vae.py
```

The training script reads `config.yaml`, automatically selects CUDA when
available, and splits whole episodes into training and validation sets. The
default loss is pixel-mean MSE plus `0.001 * KL`, where KL is summed over latent
dimensions and averaged over the batch. Validation reconstructs from the latent
mean for repeatable comparisons; training samples the latent distribution.
`ReduceLROnPlateau` adjusts the learning rate using the validation loss.

Results are saved in `runs/vae/`:

- `last.pt`: latest checkpoint, including model, optimizer, scheduler, and data split.
- `best.pt`: checkpoint with the lowest validation loss in this run.
- `reconstructions.png`: latest validation originals (left) and reconstructions (right).
- `tensorboard/<timestamp>/`: a separate TensorBoard log for each training run.

View training/validation loss, MSE, KL, learning rate, and reconstruction images:

```bash
conda activate cosmo
tensorboard --logdir runs/vae/tensorboard
```

Open `http://localhost:6006`. Metrics and images are logged after each epoch.
For a different `--output-dir`, point TensorBoard to its `tensorboard` subfolder.

Use a separate `--output-dir` for a new experiment to keep prior results.
For a quick pipeline check, limit both training and validation to two batches:

```bash
python train_vae.py --epochs 1 --max-batches 2 --device cpu --output-dir runs/vae_test
```

Run without `--max-batches` to train on all frames. This remains a small-data
loader that holds the selected camera images in RAM.

## Train latent diffusion

Use a trained spatial VAE, then run DiT training:

```bash
conda activate cosmo
python train_vae.py --output-dir runs/vae_spatial
python train_dit.py
```

`dit.train.vae_checkpoint` in `config.yaml` selects the frozen VAE. The older
vector-bottleneck checkpoints cannot be used. Override the path with
`--vae-checkpoint /path/to/best.pt` if needed.

The script splits episodes, encodes frames once into CPU-cached latents, and
normalizes them using training-set statistics. Each training batch samples a
diffusion timestep and Gaussian noise, adds noise to the clean latents, then
trains DiT using noise-prediction MSE. Validation reuses fixed random noise and
timesteps for comparable epoch losses. Every frame currently uses the configured
`label_id`; this is a single-frame, single-task experiment without action conditioning.

Checkpoints in `runs/dit/` include the DiT weights, optimizer, noise schedule,
and latent normalization statistics needed for sampling. Reverse sampling is a
separate step; this script trains noise prediction only. The actual VAE weights
remain in the referenced VAE checkpoint, so retain that file as well.

```bash
# Small test: encode only two batches per split and train for one epoch.
python train_dit.py --epochs 1 --max-batches 2 --device cpu --output-dir runs/dit_test
tensorboard --logdir runs/dit/tensorboard
```

Run without `--max-batches` for the full dataset. Use a different output directory
for each experiment to preserve previous checkpoints.

## Train the action-conditioned world model

```bash
conda activate cosmo
python train_wm.py
# Quick end-to-end check:
python train_wm.py --epochs 1 --max-batches 2 --device cpu --output-dir runs/wm_test
tensorboard --logdir runs/wm/tensorboard
```

`train_wm.py` uses `wm_model.py`, with the DiT model/training/diffusion defaults
and the history/action/state dimensions under `wam.model` in `config.yaml`.
Training/diffusion settings can be overridden under `wam.train` and
`wam.diffusion`. The default output directory is `runs/wm`.

Each example uses K ordered history frames and predicts the next frame:

```text
history:        observations[s : s+K]
actions:        actions[s : s+K]
current state:  proprioception[s+K-1]
target:         observation[s+K]
```

The final action causes the transition from the latest history frame to the
target. Windows stay within episodes and do not cross termination/truncation
boundaries. Proprioception contains seven joint positions and gripper opening
width, computed as `sum(abs(gripper_qpos))` because the two finger coordinates
have opposite signs.

Only the target latent gets diffusion noise. History uses the same training-set
latent normalization and remains clean. Episode latents are cached once in RAM;
overlapping windows reference those latents rather than duplicating them.
`--max-batches` limits the number of windows and the encoding work for a small
test. Checkpoints store normalization, window alignment, state-field definitions,
and the referenced frozen VAE checkpoint. This trains next-frame noise prediction;
reverse sampling and rollout evaluation are separate steps.
