# Cosmo

A small world-action model (WAM) for robot manipulation, built from scratch in PyTorch.
One latent diffusion transformer (~52M parameters) on top of a convolutional VAE (~41M)
jointly predicts the next camera frames, the next robot states and a chunk of future
actions. The same network works as:

- a **world model**: given actions, it imagines future frames and robot states;
- a **policy**: given observations and an instruction, it outputs actions;
- or both together.

Results (all experiments, configs and write-ups are on the [`exp` branch](../../tree/exp)):

| | Result |
| --- | --- |
| Policy, LIBERO simulator, 36 training tasks × 50 episodes | **81.4% success** (spatial 84%, goal 89%, long-horizon 58%, object 94%) |
| World model, imagined 100-step rollouts vs the simulator | mean pixel error 0.002-0.006, about half that of the first working version; beats copying the last frame |
| Held-out tasks (unseen instructions) | 0%: skills transfer, new instructions do not |
| Real SO-101 wrist camera, one scene (500 demos, offline on held-out episodes) | sharp 30-step imagined rollouts (pixel error 4× below copying the last frame at 10 steps); action chunks 27× more accurate than repeating the last action |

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
| `download_wrist_data.py`, `convert_lerobot.py` | SO-100/101 wrist-camera data from LeRobot's community collection → episode files |
| `embed_instructions.py` | Instruction embeddings (frozen Qwen2.5-0.5B-Instruct) for language conditioning |
| `eval_wam.py` | Offline evaluation: world-model rollouts and policy action error on validation episodes |
| `eval_sim.py`, `benchmark_sim.py` | LIBERO simulator: closed-loop success for one task, or the full benchmark |
| `eval_dream.py` | Synthetic-data quality: the WAM dreams whole episodes, replayed in the simulator |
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
`test_tasks`/`val_dir` from the converted folders. To fine-tune on your own LeRobot
recordings, convert them with `convert_lerobot.py <dataset> --camera observation.images.<wrist>`,
embed their instructions, and train with `init_checkpoint` set to the pretrained WAM.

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

This branch holds only the current recipe. The full experiment history (27 experiments,
each with its config and a write-up of what worked and what did not, plus the experiment
guideline and index) is on the `exp` branch:

```bash
git checkout exp    # experiment.md, experiments/expNNN_*/
```

Experiments exp001-exp025 used options and scripts that were removed when the code was
slimmed down (the pre-WAM world model, DiT baseline, random play, self-forcing, ...); that
code is at the git tag `pre-cleanup`.
