# Cosmo: a small world-action model

A small world-action model (WAM) for robot manipulation, built from scratch in PyTorch and
trained on a single GPU. One latent diffusion transformer (~52M parameters) on top of a
convolutional VAE (~41M) jointly predicts the next camera frames, the next robot states
and a chunk of future actions. The same network works as:

- a **world model**: given actions, it imagines future frames and robot states;
- a **policy**: given observations and an instruction, it outputs actions;
- or both together.

<p align="center">
  <img src="assets/libero_policy.gif" width="576" alt="The WAM as a policy: six LIBERO tasks solved in the simulator"><br>
  <em>As a policy: closed-loop LIBERO episodes, one model for all tasks.</em>
</p>

<p align="center">
  <img src="assets/dream_vs_sim.gif" width="448" alt="Left: episode imagined by the WAM; right: the simulator replaying the same actions"><br>
  <em>As a world model: the WAM imagines a whole episode (left) while the simulator replays its actions (right).</em>
</p>

## Results

**LIBERO (simulation)**, one model trained on 36 tasks, held-out episodes, openpi protocol:

| | Result |
| --- | --- |
| Policy, 36 tasks × 50 episodes | **81.4% success** (spatial 84%, goal 89%, long-horizon 58%, object 94%) |
| World model, imagined 100-step rollouts vs the simulator | mean pixel error 0.002-0.006; beats copying the last frame |
| Held-out tasks (unseen instructions) | 0%: skills transfer, new instructions do not |

**Real SO-101 arm, wrist camera only.** Pretrained on 236 public SO-100/101 wrist-camera
datasets (12.6k episodes), then fine-tuned on 61 teleoperated cube-stacking demonstrations of
one scene:

| | Result |
| --- | --- |
| **Closed loop on the real robot** (`run_so101.py`, temporal ensembling) | **stacks the cube in 2 of 3 attempts** |
| Robot state, rolled out 30 steps from own predictions (held-out demos) | ~150× more accurate than holding still |
| World model, imagined rollouts (held-out demos) | pixel error 2.4× below copying the last frame at 30 steps; scene layout kept ~20 steps, somewhat blurred |

Two lessons from the robot: offline action error predicted closed-loop success poorly, and a
model trained from scratch on one scene, despite sharper imagined frames offline, was fragile on
the robot; the community-pretrained, fine-tuned model was robust.

Pretraining alone learns the arm dynamics and transfers state prediction to unseen datasets,
but frames across that many different scenes stay blurry at this model size.

**What this is and isn't.** The architecture combines known ideas (DiT with adaLN-Zero,
latent diffusion, GameNGen-style noisy history, UWM-style separate timesteps for frames and
actions) rather than introducing a new one. The goal is a compact, fully open, reproducible
pipeline from raw data to a simulator benchmark and real-robot data, small enough to train
and study on one consumer GPU. Every design decision is backed by a documented experiment
on the [`exp` branch](../../tree/exp) (37 experiments), including the ones that failed.

## Setup

Python 3.11, from the repository root:

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

For the LIBERO simulator (evaluation only), clone LIBERO and put the checkout on the venv's
path. Its top-level `libero/` folder has no `__init__.py`, so an editable install is not importable:

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git /path/to/LIBERO
echo /path/to/LIBERO > .venv/lib/python3.11/site-packages/libero_checkout.pth
```

Headless rendering uses EGL (`MUJOCO_GL=egl`, set by the scripts).

## Files

| File | Purpose |
| --- | --- |
| `config.yaml` | Configuration template: the current recipe for VAE and WAM |
| `vae_model.py`, `train_vae.py` | Convolutional VAE (256×256 image → 64×16×16 latent) and its training |
| `wam.py` | World-action model (`WAMDiT`) and its DDIM sampler (`wam_sample`) |
| `train_wam.py` | WAM training: dataset, losses, per-epoch sampled metrics, checkpoints |
| `convert_libero.py` | LIBERO demos (`physical-intelligence/libero` on the Hugging Face Hub) → episode files |
| `download_wrist_data.py`, `convert_lerobot.py` | LeRobot datasets (v2.1 and v3.0; community SO-100/101 data or your own recordings) → episode files |
| `embed_instructions.py` | Instruction embeddings (frozen Qwen2.5-0.5B-Instruct) for language conditioning |
| `eval_wam.py` | Offline evaluation: world-model rollouts and policy action error on validation episodes |
| `eval_sim.py`, `benchmark_sim.py` | LIBERO simulator: closed-loop success for one task, or the full benchmark |
| `eval_dream.py` | Synthetic-data quality: the WAM dreams whole episodes, replayed in the simulator |
| `run_so101.py` | Run a trained WAM on an SO-100/101 arm (LeRobot), live wrist view next to the model's dream |
| `export_model.py` | Export a run as release files (`wam.pt`, `vae.pt`: weights, config, statistics) |
| `utils.py` | Config loading, episode splits, quaternion helpers, run metadata |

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
.venv/bin/python convert_libero.py --list-tasks
seq 0 39 | xargs -P 10 -I{} .venv/bin/python convert_libero.py --task {}   # all 40 tasks -> data/libero_demos
HF_HUB_OFFLINE=1 .venv/bin/python embed_instructions.py data/libero_demos
.venv/bin/python train_vae.py --config config.yaml     # ~3.5 h on an RTX 3090
.venv/bin/python train_wam.py --config config.yaml     # ~12 h
.venv/bin/python eval_wam.py runs/<run>                 # offline rollouts and action error
.venv/bin/python eval_sim.py runs/<run> --task put_the_bowl_on_the_plate
.venv/bin/python benchmark_sim.py runs/<run>            # 36 tasks × 50 episodes, ~3 h
.venv/bin/python eval_dream.py runs/<run> --task put_the_bowl_on_the_plate --replan 8
```

`eval_*` and `benchmark_sim.py` expect the WAM checkpoint at `<run>/wam/best.pt`; set
`wam.train.output_dir` to `<run>/wam`. Quick checks: `--epochs 1 --max-batches 5` on either trainer.

## SO-100/101 wrist-camera workflow

```bash
huggingface-cli login                                  # downloads need a (free) Hugging Face token
.venv/bin/python download_wrist_data.py                # 236 datasets, ~12.8k episodes -> data/raw/community_v3
.venv/bin/python convert_lerobot.py data/raw/community_v3 --list data/raw/community_v3/wrist_datasets.json
HF_HUB_OFFLINE=1 .venv/bin/python embed_instructions.py data/so101_wrist
```

Then copy `config.yaml` and set, in both sections, `data_dir: data/so101_wrist` and
`camera: wrist_rgb`. In `wam`, set `proprio_source: state`, `relative_actions: true`,
`pad_action: [0, 0, 0, 0, 0, 0]`, `no_actions: 6` and `obs_len: 6`, and choose
`test_tasks`/`val_dir` from the converted folders.

**Your own robot.** Recordings from `lerobot-record` (LeRobot v3.0) convert directly:

```bash
.venv/bin/python convert_lerobot.py /path/to/my_dataset --camera observation.images.wrist --out data/my_robot
HF_HUB_OFFLINE=1 .venv/bin/python embed_instructions.py data/my_robot
```

Use the same settings with `data_dir: data/my_robot` and `test_tasks: []` (validation is a
random 20% of episodes). The real-robot results above come from fine-tuning the community-pretrained
WAM: set `init_checkpoint` to it, `keep_init_stats: true` (normalize as the pretrained model did)
and `vae_checkpoint` to its VAE (~8 h on an RTX 3090 for 61 demonstrations). If your dataset holds
augmented copies of the same demonstrations, put each copy set in its own folder with files named
by source episode: every folder is split with the same seed, so no copy of a validation
demonstration lands in training (`split_like_wam: true` does the same for the VAE).

## Real robot

Export a trained run (`export_model.py <run> <folder>`, optionally upload the folder to the
Hugging Face Hub) and run it on an arm in a LeRobot environment (`pip install lerobot`,
Python ≥ 3.12):

```bash
python run_so101.py <folder or hub repo> --port /dev/ttyACM0 --camera 0 \
    --robot-id my_follower --task "<instruction>" --dry-run
```

A window shows the live wrist view next to the frames the model expects, and each run is
saved as a side-by-side MP4 in `rollouts/`. `--dry-run` plans and dreams while the arm holds
still; remove it to let the model move the arm. Planning (joint mode, 10 DDIM steps) takes
~0.1 s per 8-action chunk on an RTX 3090; the arm executes 4 actions per chunk at 15 Hz.
Add `--async` to plan in a background thread while the arm moves: the arm runs at a steady 15 Hz
instead of pausing for each plan, at the price of plans that are a few steps old when they arrive
(relative actions still apply to the current state). Every run saves a timing log next to the MP4
(step period, planning time, age of the executed plan) and prints a summary.
Add `--temporal-ensemble-coeff 0.01` to blend predictions from overlapping chunks for each
control step. Positive values favor older predictions, negative values favor newer ones, and
zero weights them equally. The dream view still shows the latest sampled chunk. Use a smaller
`--replan` for more overlap if inference can keep up.
The model only knows its training setup; for another scene, train on your own demonstrations.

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

## Experiments

This branch holds only the current recipe. The full experiment history (37 experiments,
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
- [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (frozen instruction embeddings).


## License

MIT (see [LICENSE](LICENSE)). Datasets and pretrained models keep their own licenses.
