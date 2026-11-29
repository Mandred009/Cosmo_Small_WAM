# exp039: sampler study on the fine-tuned SO-101 models (no training)

**Status:** done
**Date:** 2026-11-29
**Models:** exp031 (`best.pt`, 61 demos; stacks 2/3 and 2/4 on the robot), exp037 (`last.pt`, 91 demos; bad on the robot)

## Goal

On the robot the dreams look unstable and actions poor. Measure, on held-out demos, how the
sampler choice affects action accuracy, grasp precision and plan stability (do consecutive plans,
4 steps apart, agree on the same future actions?).

## Method

`sampler_study.py`: 12 held-out demos (6 old + 6 batch-2, never trained on), 462 window pairs 4 steps
apart. Metrics (raw joint units): first-action and 8-action chunk MSE vs the demo, gripper MSE in
windows where the gripper closes, and plan-to-plan disagreement (MSE between the two plans' actions
for the same 4 future steps). Samplers:

- joint (robot default), policy (frames held at noise)
- imagine: joint sampling of frames/states, then actions re-sampled given those clean frames (t_obs = 0)
- `_avg8`: mean of 8 samples with different noise per plan
- fixed noise (same starting noise every plan): tested separately in exp035's README, no effect

## Results (exp031; exp037 shows the same pattern)

| sampler | DDIM steps | chunk | grasp gripper | plan-to-plan |
| --- | ---: | ---: | ---: | ---: |
| joint | 50 | 2.169 | 5.08 | 1.962 |
| joint | 20 | 2.131 | 5.02 | 1.872 |
| joint | 10 | 2.102 | 4.97 | 1.799 |
| joint | 5 | 2.087 | 4.87 | 1.744 |
| **joint** | **3** | **2.033** | **4.79** | **1.617** |
| joint avg of 8 | 10 | 2.021 | 4.81 | 1.639 |
| policy | 10 | 2.078 | 5.04 | 1.663 |
| policy | 3 | 1.991 | 4.69 | 1.518 |
| imagine | 10 | 2.181 | 5.48 | 2.011 |
| imagine | 50 | 2.286 | 5.65 | 2.227 |

## Conclusion and next steps

- Fewer DDIM steps are better in every mode: with few steps the deterministic sampler stays near
  the average likely future, so consecutive plans agree more; 3 steps matches averaging 8 samples
  at 1/20 of the cost and plans in ~40 ms (room for `--replan 2` at 15 Hz).
- The more the actions depend on the imagined frames, the worse: imagine-then-act < joint < policy.
  With the current world model, following the dream amplifies its instability; a more stable world
  model (exp038, 100M pretraining) is the precondition for actions that use the imagination.
- Robot candidate: exp031, joint mode, `--sample-steps 3 --replan 2 --temporal-ensemble-coeff 0.01`.

**Robot test (user): 3 DDIM steps is not good**, despite the best offline numbers. Lower offline
action error and plan-to-plan disagreement come from samples closer to the average future, which
MSE rewards but the robot does not (an averaged grasp is between options, not a grasp). Another case
of offline metrics not predicting closed-loop success; the robot setting stays joint mode, 10 DDIM
steps, `--temporal-ensemble-coeff 0.01 --replan 4`.
