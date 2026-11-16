# exp020: stacked history (no 1x1-conv encoder), 8 frames, start padding

**Status:** done (no improvement over exp018)
**Date:** 2026-11-16
**Builds on:** exp018 (K=8, start padding)

## Goal

exp017-019 showed that a longer history does not slow frame drift. One suspect is the
history encoder: two 1x1 convolutions squash all K frames (K×64 channels) into a single
64-channel map before the transformer sees them. Remove that bottleneck by stacking the
K history latents as channels and feeding them straight into the patch embedding (as
DIAMOND / GameNGen do). Compare with exp018:

- Dream frame drift (`eval_dream.py`, including re-anchoring every 20) and dream validity.
- Closed loop on task 10.

## Changes from exp018

- `wam.model.history_encoder: "stack"` (new, `wam.py`): history [B, K, C, H, W] is reshaped to
  [B, K·C, H, W] and concatenated with the noisy frame; the patch embedding takes
  (K+1)·64 = 576 channels instead of 128. Each 2×2 patch's full history (8×64×4 values)
  is projected straight into the 512-d token. The 1x1-conv `HistoryEncoder` is not built.
- Parameters: patch embedding 262,656 -> 1,180,160; history encoder (~400k) removed;
  total 50,285,134 -> 51,054,862.

Everything else as exp018 (start padding, 91 epochs, v-prediction, history noise, EMA 0.9999).

## Commands

```bash
.venv/bin/python train_wam.py --config experiments/exp020_wam_stack_history8/config.yaml 2>&1 | tee runs/exp020_wam_stack_history8/wam.log
```

## Model parameters

| Model | Total | Trainable |
| --- | ---: | ---: |
| WAM | 51,054,862 | 51,054,862 |
| VAE (frozen, from exp008) | 41,405,827 | 0 |

## Results

best.pt; same evaluations as exp017-019 (`eval_sim.py` task 10 × 20, `eval_dream.py` 4 tasks × 20
dreams, re-anchoring every 20 on 2 tasks × 10). Training: ~6.3 min/epoch alone, 91 epochs.

| | exp018 (conv history, K=8, pad) | **exp020 (stacked history)** |
| --- | ---: | ---: |
| closed loop, put the bowl on the plate | 100% | 90% |
| dream validity: bowl / milk / black bowl center / bowl in drawer | 100 / 75 / 85 / 5% | 70 / 60 / 40 / 5% |
| dream pixel MSE step 30, bowl / milk | 0.0061 / 0.0033 | 0.0068 / 0.0031 |
| re-anchor 20: pixel MSE 1 / 10 / 20 steps after an anchor, bowl | 0.0007 / 0.0035 / 0.0049 | 0.0007 / 0.0042 / 0.0059 |
| re-anchor 20: success bowl / milk | 90 / 90% | 100 / 100% |
| final val frame / state v-loss | 0.0245 / 0.0029 | 0.0255 / 0.0029 |
| final val / test policy action MSE | 0.0169 / 0.0590 | 0.0228 / 0.0606 |

## Conclusion and next steps

Feeding all 8 history frames straight into the patch embedding gives no improvement. Frame
drift is the same or slightly faster, and dreamed plans are less often valid (within
noise on some tasks). So the 1x1-conv bottleneck was not what limited long-horizon frame
quality: neither more history (exp017-019) nor uncompressed history (exp020) slows the
drift. This strengthens the exp013 re-anchoring diagnosis: the drift is compounding error
from training only on clean history.

Next: self-forcing (train on the model's own short rollouts), from exp018 (conv history,
K=8, start padding), the best setup so far. Keep `history_encoder: conv` as the default.
