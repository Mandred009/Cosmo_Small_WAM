# exp012: world-action model (joint frame + state + action diffusion)

**Status:** done (94-98% success in the LIBERO simulator)
**Date:** 2026-11-12
**Builds on:** exp011 (reuses exp008's VAE)

## Goal

Turn the working world model (exp011) into a world-action model (`wam.py`, `train_wam.py`).
It jointly denoises the next frame, the next proprioceptive state and a chunk of 8
future actions, in the style of Unified World Models. One network then serves as a
world model (actions given), a policy (observations noised away) or a joint generator. Check:

- World-model mode keeps exp011's quality (val latent MSE vs copy-last), and the
  next-state head beats keeping the current state.
- Policy and joint modes predict the demo's action chunk better than repeating the last action.

## Model (`wam.py`, copied from `wm_model.py` and changed)

- Tokens: 64 frame patches (noisy next frame + encoded history, as before), 8 action
  tokens (noisy actions + learned position), 1 next-state token (noisy state + learned
  position). Attention over all 73 tokens.
- Outputs: frame v from the patch tokens; action v (`action_out`) and next-state v
  (`proprio_out`) from linear heads on their tokens.
- Two diffusion timesteps: `t_obs` (frame + next state) and `t_act` (actions), each with a
  sinusoidal embedding. adaLN conditioning: both timesteps + task label + past actions
  (MLP over the 3 actions between history frames) + current state + history-noise level.
- The current action is no longer an input: it is the first action of the predicted chunk.

## Training (`train_wam.py`)

- Window e = s + 4: history z[s:e], past actions a[s:e-1], current state o[e-1]; targets
  next frame z[e], next state o[e], actions a[e-1:e+7]. Past the episode end the chunk is
  padded with the last action, and padded steps are masked out of the loss.
- Actions and states are normalized per dimension with training mean/std (saved in the checkpoint).
- t_obs and t_act are drawn independently. With probability 0.25, t_act = 0 (clean
  actions: world-model case); with probability 0.25, t_obs = T−1 (fully noised
  observations: policy case).
- Loss: v-prediction MSE, frame + 1.0 × actions (masked) + 1.0 × next state.
- Every epoch: sample the 3 modes on 64 fixed val windows, logging action MSE and
  next-state MSE in raw units, plus latent MSE, next to baselines.

## Changes from exp011

- New model/trainer: `train_wam.py` instead of `train_wm.py` (exp011's architecture plus the above).
- `wam.model.action_chunk`: 8; `wam.train`: `action_loss_weight` 1.0, `proprio_loss_weight` 1.0,
  `p_world_mode` 0.25, `p_policy_mode` 0.25, `metric_windows` 64.
- Outputs in `runs/exp012_wam_joint_diffusion/wam`.

Unchanged: 48.6M-parameter DiT trunk (d 512, 10 blocks), v-prediction, linear schedule, history noise
U(0, 0.7) (inference 0), EMA 0.999, 100 epochs, batch 16, lr 1e-4, task 10 only, frozen exp008 VAE.

## Commands

```bash
C=experiments/exp012_wam_joint_diffusion/config.yaml
R=runs/exp012_wam_joint_diffusion
mkdir -p $R
set -o pipefail
.venv/bin/python train_wam.py --config $C 2>&1 | tee $R/wam.log
.venv/bin/tensorboard --logdir $R
```

## Model parameters

| Model | Total | Trainable | Notes |
| --- | ---: | ---: | --- |
| WAM | 49,442,766 | 49,442,766 | DiT blocks 47,262,720; two timestep embeddings 394,240 each; history-noise embedding 394,240; past-action encoder 273,920; state encoder 266,752; patch embedding 262,656; frame output 131,328; history encoder 41,152; action/state in 4,096 each, out 3,591 each |
| VAE (frozen, from exp008) | 41,405,827 | 0 | |

## Results

**Training (v MSE).** Frame and next-state losses kept falling on validation (frame 0.0379,
state 0.0173 at epoch 100). The action loss overfit: train fell to 0.246, while val rose
from 0.518 (epoch 20) to 0.599. `best.pt`, chosen by total val loss, is epoch 48.
Sampled metrics kept improving to epoch 100, so `last.pt` is better on all of them:
**total val loss is the wrong selection criterion here.** Numbers below are `last.pt`;
best.pt (epoch 48) is in `wam/eval/`.

```bash
.venv/bin/python eval_wam.py runs/exp012_wam_joint_diffusion --checkpoint last.pt   # -> wam/eval_last/
```

**Closed-loop world-model rollout.** 27 rollouts × 50 steps; demo actions in, the model's
own next-state predictions fed back (no real state after the start). Pixel MSE vs real
frames and state MSE (raw units) vs real states:

| Step | pixel WAM | pixel exp011 (state frozen) | pixel copy-last | state WAM | state kept at start |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.00059 | 0.00052 | 0.00193 | 0.000042 | 0.000037 |
| 5 | 0.00187 | 0.00115 | 0.00606 | 0.000247 | 0.000981 |
| 10 | 0.00311 | 0.00204 | 0.00812 | 0.000494 | 0.00374 |
| 20 | 0.00468 | 0.00342 | 0.00872 | 0.00162 | 0.0123 |
| 30 | 0.00590 | 0.00415 | 0.00826 | 0.00359 | 0.0201 |
| 50 | 0.00886 | 0.00670 | 0.01168 | 0.00388 | 0.0246 |

- Frames beat copy-last at every step, but are ~1.3-1.5× worse than exp011. Visually the
  arm follows the real motion to ~step 30, then smears (exp011 stayed coherent to 50).
- The next-state head works: 6× lower error than keeping the start state at step 50.

**Policy, 780 val windows, action MSE in raw units:**

| | first action | 8-action chunk | gripper sign (first action) |
| --- | ---: | ---: | ---: |
| policy mode | 0.01679 | **0.03558** | 0.973 |
| joint mode | 0.01862 | **0.03511** | 0.971 |
| repeat last action | **0.01583** | 0.10560 | **0.977** |
| mean action | 0.22595 | 0.22706 | — |

- The predicted chunk is 3× better than repeating the last action over 8 steps, and joint
  mode is about the same as policy mode.
- For the first action alone, repeating the previous action is still slightly better,
  since demo actions change slowly. An open-loop comparison to the demo is not success
  rate; that needs closed-loop runs in the LIBERO simulator.

## Simulator evaluation (closed loop, LIBERO)

```bash
.venv/bin/python eval_sim.py runs/exp012_wam_joint_diffusion --checkpoint last.pt --mode policy
.venv/bin/python eval_sim.py runs/exp012_wam_joint_diffusion --checkpoint last.pt --mode joint
```

Task 10 is LIBERO `libero_goal` task 8. Protocol, following openpi's LIBERO evaluation: the
task's 50 fixed initial states, 10 settle steps with the gripper open, at most 300
steps, success = the environment's done flag. Every 4 steps the WAM samples an 8-action
chunk from the last 4 camera frames (VAE-encoded), the last 3 executed actions and the
current state; the first 4 actions are executed. The simulator's frame and state match
the training format (checked against a converted demo). Single seed (0).

| Mode | Success | Mean steps when successful |
| --- | ---: | ---: |
| policy (observations noised away) | **47/50 = 94%** | 75 |
| joint (frame + state + actions generated together) | **49/50 = 98%** | 76 |

Successful episodes take ~75 steps, shorter than the demos (78-125). Videos of the first
4 episodes are in `wam/sim_last_policy_replan4/` and `wam/sim_last_joint_replan4/`.

## Conclusion and next steps

The WAM works in all three modes: the world model with predicted state feedback, the
policy (3× better chunks than repeat-last), and joint generation. Its frame prediction
lost some quality vs exp011 (capacity shared with actions, a quarter of samples in
policy mode, actions entering as tokens instead of adaLN conditioning).

Next candidates:

- Choose checkpoints by sampled metrics (policy action MSE, rollout error) instead of
  total val loss; the action loss overfits while samples still improve.
- Action-loss overfitting: 40 demos are little for a policy; add tasks (task labels,
  `num_labels`) or regularize.
- Harder evaluation: more seeds, other tasks (needs multi-task training), checkpoint
  comparison (best.pt vs last.pt) and replanning interval.
- Ablations: frame quality vs `p_policy_mode`, loss weights.
