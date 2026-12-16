# Cosmo: a small world-action model

[![tests](https://github.com/Mandred009/Cosmo_Small_WAM/actions/workflows/tests.yml/badge.svg)](https://github.com/Mandred009/Cosmo_Small_WAM/actions/workflows/tests.yml)

**Write-up:** [How the model and its training work, with diagrams](https://mandred009.github.io/Cosmo_Small_WAM/)

**SO-101 Demo:** [Youtube demo](https://youtube.com/shorts/MV59WmabutI)

A small world-action model (WAM) for robot manipulation, built from scratch in PyTorch and
trained on a single GPU. One latent diffusion transformer (~52M parameters) on top of a
convolutional VAE (~41M) jointly predicts the next camera frames, the next robot states
and a chunk of future actions. The same network works as:

- a **world model**: given actions, it imagines future frames and robot states;
- a **policy**: given observations and an instruction, it outputs actions;
- or both together.

<p align="center">
  <a href="docs/assets/so101_stack.mp4"><img src="docs/assets/so101_stack.webp" width="720" alt="A real SO-101 arm stacking cubes: live wrist camera next to the model's imagined frames"></a><br>
  <em>On a real SO-101 with only a wrist camera: the live view (left) next to what the model imagines (right), at 6× speed.
  <a href="docs/assets/so101_stack.mp4">Full video</a>.</em>
</p>

<p align="center">
  <img src="docs/assets/libero_policy.gif" width="576" alt="The WAM as a policy: six LIBERO tasks solved in the simulator"><br>
  <em>As a policy: closed-loop LIBERO episodes, one model for all tasks.</em>
</p>

<p align="center">
  <img src="docs/assets/dream_vs_sim.gif" width="448" alt="Left: episode imagined by the WAM; right: the simulator replaying the same actions"><br>
  <em>As a world model: the WAM imagines a whole episode (left) while the simulator replays its actions (right).</em>
</p>

## Results

**LIBERO (simulation)**, one model trained on 36 tasks, held-out episodes, openpi protocol:

| | Result |
| --- | --- |
| Policy, 36 tasks × 50 episodes | **81.4% success** (spatial 84%, goal 89%, long-horizon 58%, object 94%) |
| World model, imagined 100-step rollouts vs the simulator | mean pixel error 0.002-0.006; beats copying the last frame |

**Real SO-101 arm, wrist camera only.** The final model,
[`Mandred009/cosmo-wam-so101-stack91-dino`](https://huggingface.co/Mandred009/cosmo-wam-so101-stack91-dino),
is pretrained on 236 public SO-100/101 wrist-camera datasets (12.6k episodes), then fine-tuned on
91 teleoperated cube-stacking demonstrations of one scene, with DINOv2 features of the current
frame as an extra input:

| | Result |
| --- | --- |
| **Closed loop on the real robot** (10 DDIM steps, 4 actions per plan) | **stacks the cube in about half of the attempts** |
| Robot state, rolled out 30 steps from own predictions* | ~165× more accurate than holding still |
| World model, imagined rollouts* | pixel error ~2× below copying the last frame at 30 steps; scene layout kept ~20 steps, somewhat blurred |

\* The final model trains on all 91 demonstrations, so these offline numbers come from the same
recipe trained on 61 demonstrations and measured on 12 it never saw.

What got it there, each found on the robot:

- **Pretraining:** a model trained from scratch on the one scene had sharper imagined frames
  offline but was fragile on the robot. The community-pretrained, fine-tuned model was robust.
- **DINOv2 features of the current frame:** with VAE latents alone the policy was very sensitive to
  the setup (a good model fell to 0/10 in a later session). Pretrained DINOv2 features fixed how the
  scene is read; feeding the same VAE latent more directly did not.
- **More demonstrations, once perception was fixed:** 61 → 91 demonstrations raised success from
  ~20% to ~50% with DINOv2. Without it, more demonstrations did not help.
- **Offline metrics were a poor guide:** action error on held-out demonstrations barely separated
  models that behaved very differently on the robot.


Doubling the community-pretrained model to 100M parameters improves the world model ~10-14%,
also on datasets it never saw.

**What this is and isn't.** The architecture combines known ideas (DiT with adaLN-Zero,
latent diffusion, GameNGen-style noisy history, UWM-style separate timesteps for frames and
actions) rather than introducing a new one. The goal is a compact, fully open, reproducible
pipeline from raw data to a simulator benchmark and real-robot data, small enough to train
and study on one consumer GPU. Every design decision is backed by a documented experiment
on the [`exp` branch](../../tree/exp) (43 experiments), including the ones that failed.

## Setup

For WAM training, data conversion, and SO-101 rollouts, use Python 3.12. From the repository root:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --torch-backend=auto -r requirements.txt
```

This installs the SO-101 motor driver, the DINOv2 dependencies, and the live preview. For a
private Hub model or dataset, sign in with `.venv/bin/hf auth login`.

For LIBERO evaluation, create a Python 3.11 environment and add the LIBERO checkout to its import path:

```bash
uv venv --python 3.11 .venv-libero
uv pip install --python .venv-libero/bin/python --torch-backend=auto -r requirements-libero.txt
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git .venv-libero/LIBERO
realpath .venv-libero/LIBERO > .venv-libero/lib/python3.11/site-packages/libero_checkout.pth
```

Headless rendering uses EGL (`MUJOCO_GL=egl`, set by the scripts).

## Files

| File | Purpose |
| --- | --- |
| `config.yaml` | Configuration template: the current recipe for VAE and WAM |
| `vae_model.py`, `train_vae.py` | Convolutional VAE (256×256 image → 64×16×16 latent) and its training |
| `wam.py` | World-action model (`WAMDiT`) and its DDIM sampler (`wam_sample`) |
| `dino.py` | Optional frozen DINOv2 features of the current frame (`wam.model.dino_model`) |
| `train_wam.py` | WAM training: dataset, losses, per-epoch sampled metrics, checkpoints |
| `convert_libero.py` | LIBERO demos (`physical-intelligence/libero` on the Hugging Face Hub) → episode files |
| `convert_doomshift.py` | DoomShift Arena 2 recordings → episode files and fixed train, validation, and test splits |
| `play_doom.py`, `play_wam.py` | Play a bundled ViZDoom scenario or control the trained DoomShift world model |
| `download_wrist_data.py`, `convert_lerobot.py` | LeRobot datasets (v2.1 and v3.0; community SO-100/101 data or your own recordings) → episode files |
| `embed_instructions.py` | Instruction embeddings (frozen Qwen2.5-0.5B-Instruct) for language conditioning |
| `eval_wam.py` | Offline evaluation: world-model rollouts and policy action error on validation episodes |
| `eval_sim.py`, `benchmark_sim.py` | LIBERO simulator: closed-loop success for one task, or the full benchmark |
| `eval_dream.py` | Synthetic-data quality: the WAM dreams whole episodes, replayed in the simulator |
| `run_so101.py` | Run a trained WAM on an SO-100/101 arm (LeRobot), live wrist view next to the model's dream |
| `export_model.py` | Export a run as release files (`wam.pt`, `vae.pt`: weights, config, statistics) |
| `utils.py` | Config loading, episode splits, quaternion helpers, run metadata |

## Configuration reference

Every option in `config.yaml`, with its default. Keys marked with a star
(⭐) matter most when fine-tuning the recipe on your own robot or dataset.

### `vae.model` — VAE architecture

| Key | Default | What it does |
| --- | --- | --- |
| `image_size` | `256` | Input frame resolution (pixels). |
| `latent_dim` | `64` | Latent channels; the latent grid is `image_size / 2^depth` (16×16 here). |
| `depth` | `4` | Number of downsampling levels in encoder/decoder. |
| `width` | `128` | Channels added per level (128, 256, 384, 512). |
| `res_blocks` | `2` | Residual blocks per resolution, in encoder and decoder. |
| `activation` | `"relu"` | Activation function. |

### `vae.train` — VAE training

| Key | Default | What it does |
| --- | --- | --- |
| `data_dir` | `"data/libero_demos"` | Folder holding every `episode_*.npz`. ⭐ |
| `camera` | `"agentview_rgb"` | Frames key read from the episode files. ⭐ |
| `val_dir` | `"data/libero_demos/put_the_bowl_on_the_plate"` | Validate on this folder's held-out split; `null`: split `data_dir`. |
| `split_like_wam` | `false` | `true`: use the WAM's split (each folder split by episode); ignored when `val_dir` is set. |
| `test_tasks` | `[]` | Task folders excluded entirely (use `wam.train.test_tasks` for a clean held-out test). |
| `val_fraction` | `0.2` | Held-out fraction of episodes for validation. ⭐ |
| `frame_stride` | `4` | Keep every Nth training frame (consecutive frames are nearly identical). |
| `lr` | `1.0e-4` | Learning rate. |
| `batch_size` | `16` | Batch size. |
| `epochs` | `12` | Number of epochs. |
| `beta` | `1.0e-6` | KL weight (MSE is a pixel mean, KL a sum over latents). |
| `seed` | `42` | Random seed. |
| `output_dir` | `"runs/vae"` | Where checkpoints and logs are written. |

### `wam.model` — WAM architecture

| Key | Default | What it does |
| --- | --- | --- |
| `d_model` | `512` | Transformer width. |
| `heads` | `8` | Attention heads. |
| `no_dit_blocks` | `10` | Number of DiT blocks. |
| `dropout` | `0.0` | Dropout rate. |
| `in_channels_z` | `64` | Latent channels; must equal `vae.model.latent_dim`. |
| `patch_size` | `2` | Latent patch size. |
| `seq_len` | `64` | Frame tokens: `(16 / patch_size)^2`. |
| `history_len` | `8` | History frames (K). |
| `frame_chunk` | `8` | Future frames and states generated per call (F). |
| `action_chunk` | `8` | Future actions generated per call (A). |
| `current_frame` | `false` | `true`: also feed the latest frame's latent uncompressed (extra patch-embedding channels). |
| `dino_model` | `null` | e.g. `"facebook/dinov2-small"`: DINOv2 features of the current frame as an extra input (`dino.py`). ⭐ |
| `no_actions` | `7` | Action dimension: LIBERO 6-D end-effector delta + gripper; SO-101: 6 joints. ⭐ |
| `obs_len` | `7` | State dimension: LIBERO `eef_pose` (position, axis-angle, gripper width) or SO-101 state. ⭐ |

### `wam.diffusion` — diffusion schedule

| Key | Default | What it does |
| --- | --- | --- |
| `num_timesteps` | `1000` | Diffusion steps in the linear schedule. |
| `beta_start` | `1.0e-4` | Schedule start. |
| `beta_end` | `0.02` | Schedule end. |

### `wam.train` — WAM training

| Key | Default | What it does |
| --- | --- | --- |
| `data_dir` | `"data/libero_demos"` | One folder per task; whole folders can be held out as test tasks. ⭐ |
| `camera` | `"agentview_rgb"` | Frames key read from the episode files. |
| `proprio_source` | `"eef_pose"` | `"eef_pose"` (LIBERO) or `"state"` (recorded state, e.g. LeRobot). ⭐ |
| `relative_actions` | `false` | Train on action minus current state (needs equal action/state dims). ⭐ |
| `pad_action` | `[0,0,0,0,0,0,-1.0]` | Raw action for start-padded windows (LIBERO: hold still, gripper open). |
| `instruction_embeddings` | `"data/libero_demos/instruction_embeddings.pt"` | From `embed_instructions.py`. |
| `test_tasks` | (4 LIBERO tasks) | Task folders held out entirely (generalization test). |
| `val_fraction` | `0.2` | Held-out episodes of every training task; `0`: train on all. ⭐ |
| `vae_checkpoint` | `"runs/vae/best.pt"` | VAE weights the WAM conditions on. |
| `init_checkpoint` | `null` | Fine-tune from this WAM checkpoint. ⭐ |
| `keep_init_stats` | `false` | Fine-tune: normalize with the init checkpoint's statistics instead of this data's. ⭐ |
| `output_dir` | `"runs/wam"` | Where checkpoints and logs are written. |
| `latent_cache` | `null` | Folder for per-episode latents (float16), reused by later runs with the same VAE. |
| `lr` | `1.0e-4` | Learning rate. |
| `weight_decay` | `0.01` | Weight decay. |
| `batch_size` | `64` | Batch size. |
| `epochs` | `91` | Number of epochs. |
| `max_hours` | `null` | Stop after the epoch that crosses this many hours. |
| `seed` | `42` | Random seed. |
| `ema_decay` | `0.9999` | EMA decay; sampling uses the EMA weights. |
| `history_noise_max` | `0.7` | History noise std ~ U(0, max) in training, embedded as conditioning. |
| `history_dropout` | `0.2` | Zero each history frame with this probability in training. |
| `start_padding` | `true` | K-1 windows per episode before frame 0 (first frame repeated, `pad_action`). |
| `p_world_mode` | `0.25` | Share of samples with clean actions (world-model mode). |
| `p_policy_mode` | `0.25` | Share of samples with fully noised observations (policy mode). |
| `action_loss_weight` | `1.0` | Weight of the action loss. |
| `proprio_loss_weight` | `1.0` | Weight of the state (proprioception) loss. |
| `sample_steps` | `50` | DDIM steps at sampling time. |
| `metric_windows` | `256` | Windows sampled per epoch for metrics; `best.pt` = lowest val policy action MSE. |
| `preview_every` | `1` | Epochs between sampled metrics/previews. |
| `save_every` | `10` | EMA-only snapshots (`epoch_NNN.pt`); `null`: off. |

## Model

- **VAE**: images → 64-channel 16×16 latents. The WAM works on the latent means.
- **WAM**: a DiT with adaLN-Zero conditioning. Tokens: 64 frame patches (the F noisy future
  frames and the encoded history stacked as channels), A action tokens and F state tokens.
  Conditioning: two diffusion timesteps (observations, actions), the instruction embedding,
  the K-1 past actions, the current state and the history-noise level.
- **Training**: v-prediction with a linear schedule. Observation and action timesteps are
  drawn independently, with a quarter of samples in world-model mode (clean actions) and a
  quarter in policy mode (fully noised observations). History is augmented with frame dropout
  and Gaussian noise. Episodes get start-padded windows. Sampling uses EMA weights.
- **Defaults** (`config.yaml`): history K=8, frame chunk F=8, action chunk A=8, d_model 512, 10 blocks.

## LIBERO workflow

```bash
.venv-libero/bin/python convert_libero.py --list-tasks
seq 0 39 | xargs -P 10 -I{} .venv-libero/bin/python convert_libero.py --task {}   # all 40 tasks -> data/libero_demos
.venv-libero/bin/python embed_instructions.py data/libero_demos
.venv-libero/bin/python train_vae.py --config config.yaml     # ~3.5 h on an RTX 3090
.venv-libero/bin/python train_wam.py --config config.yaml     # ~12 h
.venv-libero/bin/python eval_wam.py runs/<run>                 # offline rollouts and action error
.venv-libero/bin/python eval_sim.py runs/<run> --task put_the_bowl_on_the_plate
.venv-libero/bin/python benchmark_sim.py runs/<run>            # 36 tasks × 50 episodes, ~3 h
.venv-libero/bin/python eval_dream.py runs/<run> --task put_the_bowl_on_the_plate --replan 8
```

`eval_*` and `benchmark_sim.py` expect the WAM checkpoint at `<run>/wam/best.pt`; set
`wam.train.output_dir` to `<run>/wam`. Quick checks: `--epochs 1 --max-batches 5` on either trainer.

## DoomShift workflow

`play_doom.py` opens a ViZDoom scenario menu with Freedoom graphics. Run it from the repo root.

```bash
uv run play_doom.py
```

To reproduce the 100-epoch DoomShift world model, use the Python 3.12 environment from Setup.
The 50- and 100-epoch configs use CUDA BF16. The converter verifies the source episodes against
the dataset index, writes compressed episode files, and deletes each staged Parquet after conversion.
The training set grows from 8 to 18 to 28 Arena 2 recordings, using the same two validation and two
test recordings throughout. Training data, latent caches, and checkpoints live in ignored local folders.
[DoomShift dataset](https://huggingface.co/datasets/RohanNaga/doom-dense-arnold)

```bash
.venv/bin/python convert_doomshift.py
.venv/bin/python train_vae.py --config config_doomshift.yaml

.venv/bin/python convert_doomshift.py --extra-train-episodes 10
.venv/bin/python train_vae.py --config config_doomshift_vae_extended.yaml \
    --resume runs/doomshift_arena2/vae/last.pt
.venv/bin/python train_wam.py --config config_doomshift_wam_extended.yaml --device cuda

.venv/bin/python convert_doomshift.py --extra-train-episodes 20
.venv/bin/python train_wam.py --config config_doomshift_wam_100.yaml --device cuda \
    --resume runs/doomshift_arena2_wam_extended/wam/last.pt --allow-train-expansion
```

The WAM trains on predicting the next frame and state given recorded controls. `--resume`
continues from `last.pt` with the saved optimizer, EMA weights, and normalization. To resume an
interrupted 100-epoch run, use its own `runs/doomshift_arena2_wam_100/wam/last.pt`.

```bash
.venv/bin/python eval_wam.py runs/doomshift_arena2_wam_100 --split test --horizon 32 \
    --starts 32 128 256 512 768 1024 --batch-size 16 --replay-fps 10
.venv/bin/python play_wam.py
```

The evaluator writes rollout metrics, plots, and replays under `wam/eval_test`. The player starts
from a short held-out recording, then generates frames and states from keyboard input. Use WASD
to move, Left/Right to turn, Space or left click to fire, Enter to reset, N to switch scenes, and Esc
to quit. Releasing the controls pauses generation. Add `--sample-steps 5` for a faster preview, or
pass a different DoomShift run directory as the first argument.

## SO-100/101 wrist-camera workflow

```bash
.venv/bin/hf auth login                                # downloads need a (free) Hugging Face token
.venv/bin/python download_wrist_data.py                # 236 datasets, ~12.8k episodes -> data/raw/community_v3
.venv/bin/python convert_lerobot.py data/raw/community_v3 --list data/raw/community_v3/wrist_datasets.json
.venv/bin/python embed_instructions.py data/so101_wrist
```

Then copy `config.yaml` and set, in both sections, `data_dir: data/so101_wrist` and
`camera: wrist_rgb`. In `wam`, set `proprio_source: state`, `relative_actions: true`,
`pad_action: [0, 0, 0, 0, 0, 0]`, `no_actions: 6` and `obs_len: 6`, and choose
`test_tasks`/`val_dir` from the converted folders.

**Your own robot.** Recordings from `lerobot-record` (LeRobot v3.0) convert directly:

```bash
.venv/bin/python convert_lerobot.py /path/to/my_dataset --camera observation.images.wrist --out data/my_robot
.venv/bin/python embed_instructions.py data/my_robot
```

Use the same settings with `data_dir: data/my_robot` and `test_tasks: []`. The final robot model
comes from fine-tuning the community-pretrained WAM:

- `init_checkpoint`: the pretrained WAM, `keep_init_stats: true` (normalize as it did), and
  `vae_checkpoint`: its VAE;
- `dino_model: "facebook/dinov2-small"` (needs `transformers`);
- `val_fraction: 0` to train on every demonstration (the robot is the test);
- about 2,400 training steps per demonstration (~214k steps for 91 demonstrations), and use the
  final checkpoint: with more demonstrations at a fixed step budget the model was under-trained.

If your dataset holds
augmented copies of the same demonstrations, put each copy set in its own folder with files named
by source episode: every folder is split with the same seed, so no copy of a validation
demonstration lands in training (`split_like_wam: true` does the same for the VAE).

## Real robot

Export a trained run (`export_model.py <run> <folder>`, optionally upload the folder to the
Hugging Face Hub) and run it on an arm with the Python 3.12 environment from Setup. Use
`--robot so101` (default) or `--robot so100` for the matching follower arm. A model fine-tuned on
one arm's demonstrations may need fine-tuning for the other.

```bash
.venv/bin/python run_so101.py path/to/exported/model --port /dev/ttyACM0 --camera 0 \
    --robot-id my_follower --task "<instruction>" --dry-run
```

A window shows the live wrist view next to the frames the model expects, and each run is
saved as a side-by-side MP4 in `rollouts/`. `--dry-run` plans and dreams while the arm holds
still; remove it to let the model move the arm. Planning (joint mode, 10 DDIM steps) takes
~0.1 s per 8-action chunk on an RTX 3090; the arm executes 4 actions per chunk at 15 Hz. For the
final model use these defaults (`--sample-steps 10 --replan 4`):

```bash
.venv/bin/python run_so101.py Mandred009/cosmo-wam-so101-stack91-dino --port /dev/ttyACM0 --camera 0 --robot-id my_follower
```

`--temporal-ensemble-coeff 0.01` blends predictions from overlapping chunks for each control
step (positive values favor older predictions, negative newer ones, zero equal). It helped
earlier models with a weaker reading of the scene and made the final one worse. The model only
knows its training setup; for another scene, train on your own demonstrations.

## Episode format

Each episode is an `episode_*.npz` with T transitions:

| Key | Shape | Content |
| --- | --- | --- |
| camera (`agentview_rgb` / `wrist_rgb`) | (T+1, 256, 256, 3) uint8 | upright RGB frames |
| `actions` | (T, A) | action from frame t to t+1 |
| `eef_pos`, `eef_quat`, `gripper_qpos` (LIBERO) or `state` (LeRobot) | (T+1, ·) | robot state per frame |
| `dones`, `truncated` | (T,) | episode boundaries |
| `prompt` | str | task instruction |

## Limitations

- No zero-shot transfer to unseen instructions (one pooled instruction embedding, 36 training tasks).
- Imagined frames drift over long horizons (error grows steadily over ~50+ steps). Short
  imagined clips from real frames are reliable.
- The LIBERO demos have no-op actions removed; start padding is needed for stationary starts.
- On the real robot: about half of the attempts succeed, for one task in one scene. Small policies
  trained on tens of demonstrations are sensitive to placement and setup; consecutive plans still
  disagree more than they should.
- Also seems like the robot is camera shy as it failed more when I was trying to record it with my phone :)
- It's also strange: some checkpoints were working very well with temporal ensembling and other not that great.

## Experiments

This branch holds only the current recipe. The full experiment history (43 experiments,
each with its config and a write-up of what worked and what did not, plus the experiment
guideline and index) is on the `exp` branch:

```bash
git checkout exp    # experiment.md, experiments/expNNN_*/
```

Experiments exp001-exp025 used options and scripts that were removed when the code was
slimmed down (the pre-WAM world model, DiT baseline, random play, self-forcing, ...); that
code is at the git tag `pre-cleanup`.

## Acknowledgements

Cosmo builds on ideas and data from:

- [DiT](https://arxiv.org/abs/2212.09748) (diffusion transformer, adaLN-Zero) and
  [latent diffusion](https://arxiv.org/abs/2112.10752);
- [v-prediction](https://arxiv.org/abs/2202.00512) (progressive distillation);
- [GameNGen](https://arxiv.org/abs/2408.14837) and [DIAMOND](https://arxiv.org/abs/2405.12399)
  (diffusion world models with noise-augmented history);
- [Unified World Models](https://arxiv.org/abs/2504.02792) (joint diffusion of frames and
  actions with separate timesteps);
- [Diffusion Policy](https://arxiv.org/abs/2303.04137) and [ACT](https://arxiv.org/abs/2304.13705) (action chunks);
- [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) (benchmark) and
  [openpi](https://github.com/Physical-Intelligence/openpi) (`physical-intelligence/libero` data and evaluation protocol);
- [LeRobot](https://github.com/huggingface/lerobot) and its community SO-100/101 datasets;
- [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (frozen instruction embeddings);
- [DINOv2](https://github.com/facebookresearch/dinov2) (frozen features of the current frame).


## License

MIT (see [LICENSE](LICENSE)). Datasets and pretrained models keep their own licenses.
