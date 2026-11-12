# exp013: WAM on all LIBERO tasks with language conditioning and held-out tasks

**Status:** running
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
| WAM | see run_info.json | | exp012 + `text_projection` 721,920, minus the task-ID embedding |
| VAE (frozen, from exp008) | 41,405,827 | 0 | |
| Qwen2.5-0.5B-Instruct (offline, embeddings only) | ~494M | 0 | not part of the model at train/eval time |

## Results

Pending.

## Conclusion and next steps

Pending.
