# exp014: exp013 plus goal-directed play data (world-model mode only)

**Status:** done (play data did not improve dreams; slightly worse policy)
**Date:** 2026-11-13
**Builds on:** exp013

## Goal

exp013's dreams keep valid actions, but the frames drift after ~30-40 steps: the arm fades
and objects stop moving. One hypothesis is that the moving arm and object contacts are
under-represented: demos cover a narrow set of motions, so uncertain content regresses
toward the static background. Add random play in every training scene, used only to
train the world-model outputs (frame + next state), and check:

- **Dream fidelity** (`eval_dream.py`, same 4 tasks and 20 dreams as exp013): pixel/state
  MSE vs the simulator over time, and the share of dreamed plans that succeed when replayed.
- The policy must not get worse: val/test sampled action MSE, and later the simulator benchmark.

## Play data (`collect_play.py`)

`play_libero.py`'s smooth random motion mostly hovers above the table (end-effector height
1.14-1.27 vs demos down to 0.91), so it was replaced. The new collector moves the arm to
random targets inside the task demos' end-effector range (2nd-98th percentile) with a noisy
proportional controller, a random gripper state per target and small wrist rotations. The
arm reaches table height and pushes, nudges and sometimes grasps objects.

- 36 training tasks × 10 episodes × 200 steps = 360 episodes, 72,000 transitions (5.7 GB),
  in `data/libero_play/<task>/`. Object layouts come from LIBERO's randomized reset (seed
  1000+), not the benchmark's initial states.
- No play in the 4 held-out tasks (their scenes still appear in sibling tasks, as in exp013).

```bash
cat train_tasks.txt | xargs -P 8 -I{} .venv/bin/python collect_play.py --task {} --episodes 10 --steps 200 --seed 1000
```

## Training changes (`train_wam.py`, `wam.train.play_data_dir`)

Play windows are mixed into the training set. For them:

- t_act is forced to 0: actions are a clean input (world-model mode), never a target;
- the action loss is masked out;
- the instruction is the zero vector (the mean instruction after normalization), since
  random actions do not follow the task;
- normalization statistics still come from demonstrations only.

Everything else is identical to exp013: same splits, model, 8 h budget, best.pt by val
policy action MSE.

## Commands

```bash
C=experiments/exp014_wam_play_data/config.yaml
R=runs/exp014_wam_play_data
mkdir -p $R
set -o pipefail
.venv/bin/python train_wam.py --config $C 2>&1 | tee $R/wam.log
for t in put_the_bowl_on_the_plate pick_up_the_milk_and_place_it_in_the_basket \
         pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate \
         put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it; do
  .venv/bin/python eval_dream.py $R --task $t --episodes 20
done
```

## Model parameters

As exp013 (same architecture).

## Results

**Training.** Stopped by the 8 h budget after 70 epochs (each 37% larger than exp013's:
193,218 demo + 70,920 play windows); `best.pt` = epoch 69. At equal epochs (48), demo val
losses vs exp013: frame 0.0262 vs 0.0277, next state 0.0036 vs 0.0041 (both better),
action 0.2955 vs 0.2927 (slightly worse). Sampled val policy action MSE at best.pt: 0.0367
(exp013: 0.0332). Unseen-task action error follows the same pattern as exp013 (best near
epoch 10, ~0.045, then rising to ~0.064).

**Dream-and-replay** (`eval_dream.py`, same 4 tasks, 20 dreams each, best.pt):

| Task | Replay success exp013 → **exp014** | Pixel MSE step 10 / 30 / 50, exp013 → **exp014** | State MSE step 30, exp013 → **exp014** |
| --- | --- | --- | --- |
| put the bowl on the plate | 65% → **65%** | 0.0016 / 0.0065 / 0.0070 → **0.0015 / 0.0070 / 0.0080** | 0.0011 → **0.0009** |
| pick up the milk … basket | 75% → **50%** | 0.0014 / 0.0029 / 0.0044 → **0.0014 / 0.0032 / 0.0048** | 0.0008 → **0.0006** |
| black bowl from table center … plate | 65% → **40%** | 0.0014 / 0.0050 / 0.0056 → **0.0014 / 0.0056 / 0.0062** | 0.0005 → **0.0011** |
| black bowl in the bottom drawer … close it | 10% → **0%** | 0.0087 / 0.0138 / 0.0234 → **0.0093 / 0.0141 / 0.0229** | 0.0013 → **0.0015** |

With 20 dreams per task, success rates are uncertain by about ±10 points, but every
task moved the same way or stayed put.

- Play data did **not** improve dreams. Frame error is equal or slightly worse at every
  horizon, and fewer dreamed plans succeed when replayed.
- Visually the failure is unchanged, if anything earlier: in the dream the arm has mostly
  faded by step 20 while the replayed robot reaches the bowl
  (`wam/dream_best/put_the_bowl_on_the_plate/dream_vs_replay_00_success.mp4`).
- The better one-step demo val losses did not carry over to long dreams.

## Conclusion and next steps

Adding motion coverage (low arm poses, contacts, pushes in every training scene) did not
stop the arm from fading. So limited data coverage is not the main cause of the drift.
The evidence now points to compounding errors under autoregression: the model never
trains on its own imperfect predictions, and Gaussian history noise does not resemble
its actual errors (blur, a fading arm). The policy also got slightly worse, since ~27% of
samples no longer train the action head.

Next candidates:

- **Self-forcing / training on own rollouts:** during training, generate 2-4 frames
  autoregressively with the model (no gradient through sampling, or a few cheap DDIM
  steps) and train the next prediction on that generated history against the real future.
- Re-anchoring diagnostic: replace the dream with a real frame every N steps, to measure
  how fast errors recover.
- Keep play data out of the default recipe for now (no gain, small policy cost); the
  collector (`collect_play.py`) stays available.
