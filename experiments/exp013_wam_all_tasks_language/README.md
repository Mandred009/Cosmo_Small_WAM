# exp013: WAM on all LIBERO tasks with language conditioning and held-out tasks

**Status:** done (LIBERO 68.3% on 36 training tasks; 0% on held-out tasks)
**Date:** 2026-11-12
**Builds on:** exp012 (reuses exp008's VAE)

## Goal

Train the exp012 world-action model on all 40 LIBERO tasks at once and measure
generalization on two test sets:

- **Unseen episodes of training tasks** (val): 20% of each of the 36 training tasks.
- **Unseen tasks** (test): one whole task per suite, never trained on, described only by
  its instruction.

Check: per-mode sampled metrics on val and test (action MSE, next-state MSE, latent
MSE vs baselines); afterwards, simulator success on training tasks (including task 10,
to compare with exp012's 94-98%) and on the held-out tasks (zero-shot).

## Data and splits

| Split | Episodes | Transitions | Content |
| --- | ---: | ---: | --- |
| train | 1,238 | 196,932 | 80% of the episodes of 36 tasks |
| val | 295 | 46,797 | the other 20% of those 36 tasks (`split_episodes`, seed 42; for task 10 the same 9 episodes as before) |
| test | 160 | 28,043 | 4 held-out tasks, all episodes |

Held-out tasks and their nearest training relatives:

| Suite | Held-out task | Related training tasks |
| --- | --- | --- |
| libero_goal | put the wine bottle on top of the cabinet (47 demos) | put the wine bottle on the rack; put the bowl on top of the cabinet |
| libero_object | pick up the ketchup and place it in the basket (45) | 9 other "pick up X and place it in the basket" |
| libero_spatial | pick up the black bowl on the ramekin and place it on the plate (39) | 9 other black-bowl-to-plate tasks |
| libero_10 | put both moka pots on the stove (29) | turn on the stove and put the moka pot on it |

Caveat: the frozen exp008 VAE was trained on frames of all 40 tasks (except task 10's val
episodes), so the frame encoder has seen the held-out tasks' images. The WAM itself never
sees their actions, states or frames during training.

## Changes from exp012

- **Language conditioning** (new: `embed_instructions.py`, `WAMDiT(text_dim=...)`): each
  instruction is embedded once with frozen Qwen2.5-0.5B-Instruct (mean of the final hidden
  states, 896-d) into `data/libero_demos/instruction_embeddings.pt`. The trainer centers
  the embeddings on the training tasks' mean and scales them to unit variance, since raw
  cosine similarity between tasks is 0.82-0.99. A 2-layer MLP (`text_projection`)
  replaces the task-ID embedding.
- `dit.train.data_dir`: all 40 tasks; `wam.train.test_tasks`: the 4 tasks above;
  `wam.train.instruction_embeddings`: the table above.
- `dit.train.batch_size`: 16 -> 64 (72 ms/step compute; the data loader gives ~14k samples/s).
- `wam.train.ema_decay`: 0.999 -> 0.9999, for a run of ~100k+ steps.
- `wam.train.metric_windows`: 64 -> 256. **`best.pt` is now selected by sampled val policy
  action MSE**, not total val loss (exp012's action loss overfit while samples improved).
- `wam.train.max_hours`: 8 (new): stop after the epoch that crosses 8 h; `epochs` 200 is an upper bound.
- Action/state normalization std floor raised from 1e-6 to 0.01 (a near-constant dimension
  in a small subset blew up validation in a smoke test).
- Every epoch logs losses and sampled metrics for val (`eval_val/*`) and test (`eval_test/*`).

Unchanged: 48.6M DiT trunk, joint diffusion over frame/state/8-action chunk, v-prediction,
history noise, mode mixing (0.25 world / 0.25 policy), lr 1e-4.

## Commands

```bash
HF_HUB_OFFLINE=1 .venv/bin/python embed_instructions.py data/libero_demos
C=experiments/exp013_wam_all_tasks_language/config.yaml
R=runs/exp013_wam_all_tasks_language
mkdir -p $R
set -o pipefail
.venv/bin/python train_wam.py --config $C 2>&1 | tee $R/wam.log
```

## Model parameters

| Model | Total | Trainable | Notes |
| --- | ---: | ---: | --- |
| WAM | 50,164,174 | 50,164,174 | exp012 + `text_projection` 721,920, minus the task-ID embedding |
| VAE (frozen, from exp008) | 41,405,827 | 0 | |
| Qwen2.5-0.5B-Instruct (offline, embeddings only) | ~494M | 0 | not part of the model at train/eval time |

## Results

**Training.** Stopped by the 8 h budget after 91 epochs (~3,000 steps of 64 per epoch,
~275k steps). `best.pt` = epoch 84 (val policy action MSE 0.0332). Epoch time ~5.3 min; data
encoding ~15 min before training.

Sampled policy action MSE (raw units, 256 windows per split) during training:

| Epoch | val: unseen episodes of training tasks | test: unseen tasks |
| ---: | ---: | ---: |
| 10 | 0.0443 | **0.0472** (best) |
| 30 | 0.0389 | 0.0569 |
| 60 | 0.0354 | 0.0567 |
| 84 (best.pt) | **0.0332** | ~0.057 |
| repeat-last baseline | 0.0648 | 0.0526 |

On unseen episodes of training tasks the policy keeps improving, ending 2× better than
repeating the last action. On unseen tasks it peaks at epoch 10, then gets worse as it
specializes to the training instructions, ending slightly behind repeat-last. Frame
and next-state v-losses kept falling on val (frame 0.025, state 0.0032 at epoch 90).

**Simulator** (`eval_sim.py --checkpoint best.pt --task <folder>`; openpi protocol: fixed
initial states, 10 settle steps, per-suite step limit, replan every 4):

| Task (suite) | Split | Policy mode | Joint mode |
| --- | --- | ---: | ---: |
| put the bowl on the plate (goal) | train | **48/50 = 96%** (exp012 single-task: 94%) | **48/50 = 96%** (exp012: 98%) |
| pick up the milk and place it in the basket (object) | train | 18/20 = 90% | 19/20 = 95% |
| turn on the stove and put the moka pot on it (libero_10) | train | 14/20 = 70% | 10/20 = 50% |
| pick up the black bowl next to the ramekin … plate (spatial) | train | 8/20 = 40% | 11/20 = 55% |
| put the wine bottle on top of the cabinet (goal) | **held out** | 0/20 | 0/20 |
| pick up the ketchup and place it in the basket (object) | **held out** | 0/20 | 0/20 |
| pick up the black bowl on the ramekin … plate (spatial) | **held out** | 0/20 | 0/20 |
| put both moka pots on the stove (libero_10) | **held out** | 0/20 | 0/20 |

How held-out episodes fail (videos in `wam/sim_best_*/<task>/`): the robot performs a
related *training* task competently on the wrong object. On "ketchup", it picks up a
different bottle and puts that in the basket. On "black bowl on the ramekin", it goes for
a different black bowl. On "wine bottle on top of the cabinet", it puts the bowl on the stove.

## Full LIBERO benchmark (36 training tasks × 50 episodes, policy mode, best.pt)

```bash
.venv/bin/python benchmark_sim.py runs/exp013_wam_all_tasks_language --checkpoint best.pt --mode policy
```

One process per suite runs in parallel. Two tasks (goal 0, spatial 0) crashed while
creating environments, probably from EGL contention between the 4 processes; they were
rerun on their own and the summary rebuilt with `--summary-only`. Held-out tasks: 0/20
each (above).

| Suite | Task | Split | Success |
| --- | --- | --- | ---: |
| libero_10 | 0: put both the alphabet soup and the tomato sauce in the basket | train | 18/50 = 36% |
| libero_10 | 1: put both the cream cheese box and the butter in the basket | train | 36/50 = 72% |
| libero_10 | 2: turn on the stove and put the moka pot on it | train | 30/50 = 60% |
| libero_10 | 3: put the black bowl in the bottom drawer of the cabinet and close it | train | 37/50 = 74% |
| libero_10 | 4: put the white mug on the left plate and put the yellow and white mug on the right plate | train | 14/50 = 28% |
| libero_10 | 5: pick up the book and place it in the back compartment of the caddy | train | 33/50 = 66% |
| libero_10 | 6: put the white mug on the plate and put the chocolate pudding to the right of the plate | train | 8/50 = 16% |
| libero_10 | 7: put both the alphabet soup and the cream cheese box in the basket | train | 13/50 = 26% |
| libero_10 | 9: put the yellow and white mug in the microwave and close it | train | 32/50 = 64% |
| libero_goal | 0: open the middle drawer of the cabinet | train | 34/50 = 68% |
| libero_goal | 1: put the bowl on the stove | train | 45/50 = 90% |
| libero_goal | 3: open the top drawer and put the bowl inside | train | 28/50 = 56% |
| libero_goal | 4: put the bowl on top of the cabinet | train | 43/50 = 86% |
| libero_goal | 5: push the plate to the front of the stove | train | 44/50 = 88% |
| libero_goal | 6: put the cream cheese in the bowl | train | 35/50 = 70% |
| libero_goal | 7: turn on the stove | train | 47/50 = 94% |
| libero_goal | 8: put the bowl on the plate | train | 49/50 = 98% |
| libero_goal | 9: put the wine bottle on the rack | train | 0/50 = 0% |
| libero_object | 0: pick up the alphabet soup and place it in the basket | train | 48/50 = 96% |
| libero_object | 1: pick up the cream cheese and place it in the basket | train | 45/50 = 90% |
| libero_object | 2: pick up the salad dressing and place it in the basket | train | 49/50 = 98% |
| libero_object | 3: pick up the bbq sauce and place it in the basket | train | 47/50 = 94% |
| libero_object | 5: pick up the tomato sauce and place it in the basket | train | 47/50 = 94% |
| libero_object | 6: pick up the butter and place it in the basket | train | 46/50 = 92% |
| libero_object | 7: pick up the milk and place it in the basket | train | 43/50 = 86% |
| libero_object | 8: pick up the chocolate pudding and place it in the basket | train | 49/50 = 98% |
| libero_object | 9: pick up the orange juice and place it in the basket | train | 49/50 = 98% |
| libero_spatial | 0: pick up the black bowl between the plate and the ramekin and place it on the plate | train | 29/50 = 58% |
| libero_spatial | 1: pick up the black bowl next to the ramekin and place it on the plate | train | 16/50 = 32% |
| libero_spatial | 2: pick up the black bowl from table center and place it on the plate | train | 43/50 = 86% |
| libero_spatial | 3: pick up the black bowl on the cookie box and place it on the plate | train | 27/50 = 54% |
| libero_spatial | 4: pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate | train | 31/50 = 62% |
| libero_spatial | 6: pick up the black bowl next to the cookie box and place it on the plate | train | 35/50 = 70% |
| libero_spatial | 7: pick up the black bowl on the stove and place it on the plate | train | 21/50 = 42% |
| libero_spatial | 8: pick up the black bowl next to the plate and place it on the plate | train | 31/50 = 62% |
| libero_spatial | 9: pick up the black bowl on the wooden cabinet and place it on the plate | train | 27/50 = 54% |

| Suite | Training tasks | Success (training tasks) |
| --- | ---: | ---: |
| libero_10 | 9 | 49.1% |
| libero_goal | 9 | 72.2% |
| libero_object | 9 | 94.0% |
| libero_spatial | 9 | 57.8% |
| **all** | 36 | **68.3%** |

- **68.3% on the 36 training tasks.** object 94%, goal 72%, spatial 58%, long-horizon (libero_10) 49%.
- Weak spots: "put the wine bottle on the rack" is 0/50 although it is a training task
  (its sibling "wine bottle on top of the cabinet" is held out; not investigated yet).
  Two-object libero_10 tasks are 16-36%. Spatial tasks share one scene, so only the
  instruction picks the bowl (32-86%).
- For rough context only (approximate figures recalled from published LIBERO tables,
  different protocols): from-scratch Diffusion Policy is reported around spatial ~78 /
  object ~93 / goal ~68 / long ~50; large pretrained VLAs reach the mid-70s to 90s.
  Our model is in the from-scratch range, but was trained on 80% of the demos with 4
  tasks removed, so this is not a like-for-like comparison.

## Synthetic data quality: dream-and-replay (`eval_dream.py`)

```bash
.venv/bin/python eval_dream.py runs/exp013_wam_all_tasks_language --task <folder> --episodes 20
```

After 10 real settle steps, the WAM dreams a whole episode with no simulator: every 4
steps it samples an action chunk (policy mode) from its *imagined* history, then generates
each next frame and state (world-model mode) and feeds them back. The dreamed actions are
then replayed open loop in the simulator from the same initial state (deterministic
physics), and the dream is compared with what really happens. 20 dreams per task,
`best.pt`, horizon = suite step limit.

| Task (suite) | Closed-loop policy (benchmark) | **Dreamed plans that succeed when replayed** | Pixel MSE dream vs sim, step 10 / 30 / 50 | State MSE, step 30 |
| --- | ---: | ---: | --- | ---: |
| put the bowl on the plate (goal) | 98% | **65%** | 0.0016 / 0.0065 / 0.0070 | 0.0011 |
| pick up the milk … basket (object) | 86% | **75%** | 0.0014 / 0.0029 / 0.0044 | 0.0008 |
| pick up the black bowl from table center … plate (spatial) | 86% | **65%** | 0.0014 / 0.0050 / 0.0056 | 0.0005 |
| put the black bowl in the bottom drawer and close it (libero_10) | 74% | **10%** | 0.0087 / 0.0138 / 0.0234 | 0.0013 |

Replays stop at success, so late-step errors are averaged over failing episodes only.
VAE reconstruction error is ~0.0005 (0.0010 for the libero_10 kitchen scene).

- **Dreamed actions are often physically valid.** 65-75% of fully imagined plans complete
  short tasks blind, with no feedback; only 10% on the long drawer task.
- **Dreamed frames are not.** The predicted robot state stays close to reality (state MSE
  ~0.001 at step 30), but the images drift: by ~step 40 the arm fades or blurs, and objects
  in the dream do not move even when the replayed actions grasp and place them (videos:
  `wam/dream_best/<task>/dream_vs_replay_*.mp4`, dream left, simulator right). The policy
  still acts well on these degraded frames, probably because it leans on the imagined
  state and past actions.
- The libero_10 kitchen scene is off from step 1 (0.0071 vs ~0.0004 elsewhere, VAE 0.0010); not explained yet.
- **Implication for augmentation:** long dreamed episodes pair good action/state labels
  with frames that no longer show what those actions do, so they are poor training data
  for a vision-based policy. Usable as-is: short dreams (≲20 steps, pixel MSE ≲0.004)
  branching from real frames; or, in simulation only, dreamed plans re-rendered by the
  simulator (65-75% yield).

## Diagnostic: re-anchoring the dream (`eval_dream.py --anchor-every N`)

Is dream drift compounding error, or a limit on single-step quality? The simulator steps
the dreamed actions in lockstep (equal to replay; step 1 matches the pure dream exactly),
and every N steps the imagined history frames and state are replaced with the real ones.
`best.pt`, 10 dreams per task, 150 steps.

| Re-anchor every | put the bowl on the plate: mean pixel MSE (steps 1-100) | success | pick up the milk: mean pixel MSE | success |
| ---: | ---: | ---: | ---: | ---: |
| never (pure dream) | 0.0072 | 40% | 0.0035 | 70% |
| 20 steps | 0.0031 | 90% | 0.0019 | 90% |
| 10 steps | 0.0019 | 90% | 0.0012 | 100% |
| 5 steps | 0.0012 | 100% | 0.0009 | 80% |
| 1 step | 0.0007 | 100% | 0.0006 | 90% |

Pixel MSE by steps since the last anchor (anchor every 20):

| Steps since anchor | 1 | 2 | 5 | 10 | 20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| put the bowl on the plate | 0.0007 | 0.0009 | 0.0019 | 0.0035 | 0.0055 |
| pick up the milk | 0.0006 | 0.0008 | 0.0013 | 0.0020 | 0.0032 |

(VAE reconstruction floor ~0.0005. Success uses 10 episodes: about ±15 points.)

- **The drift is compounding error, not a single-step limit.** Right after a real frame,
  error is back at ~0.0006-0.0007, just above the VAE floor. It then regrows at a similar
  rate in every window, and mean error falls steadily as anchors get more frequent.
- Within-window growth is faster than at the start of a pure dream (step 10: 0.0035 vs
  0.0016 for the bowl task): later windows contain the arm moving and manipulating, which
  drifts faster than the near-static start.
- Dreamed actions become reliable with occasional correction: 90-100% success when
  re-anchored every 5-20 steps vs 40-70% for pure dreams.
- Implications: (1) self-forcing / training on own rollouts targets exactly this failure;
  (2) for synthetic data, clips of ≲10 steps branching from real frames keep error near
  ~0.002-0.0035, which is usable today.

## Conclusion and next steps

- **Multi-task training works for seen tasks:** one 49M model keeps single-task
  performance on task 10 (96%) and reaches 50-95% on other training tasks. Spatial tasks
  are the weakest (40-55%): every spatial task shares one scene, and only the
  instruction says which bowl to move.
- **No zero-shot task generalization:** 0% on all four held-out tasks. The motor skills
  transfer, but the instruction does not. With 36 training instructions and a frozen,
  mean-pooled LM embedding, an unseen instruction maps to the behavior of a similar
  training instruction. This matches LIBERO results for much larger policies:
  composing new instructions needs far more language diversity than 36 tasks.
- The unseen-task action error was best at epoch 10. Longer training trades
  generalization for specialization; early checkpoints might behave differently on
  held-out tasks (not tested; only best.pt and last.pt are saved).

Next candidates:

- Report the full LIBERO benchmark on the 36 training tasks (success per suite).
- Language grounding: token-level instruction features (cross-attention instead of one
  pooled vector), and/or train on all 40 tasks with paraphrased instructions.
- Save periodic checkpoints to study the generalization/specialization trade-off.
- Retrain the VAE without the held-out tasks, for a fully clean held-out test.
