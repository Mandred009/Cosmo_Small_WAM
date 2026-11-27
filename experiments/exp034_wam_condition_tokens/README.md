# exp034: condition tokens (instruction, state, past actions in the sequence)

**Status:** running
**Date:** 2026-11-27
**Builds on:** exp025 (LIBERO 81.4%); same data, split, VAE, seed and 91 epochs

## Goal

So far every condition is summed into one adaLN vector: both diffusion timesteps, the instruction
embedding, the K-1 past actions (flattened) and the current state. The DiT paper found adaLN-Zero
best for timestep + class label, which are global; observations may be used better as tokens the
action/frame/state tokens attend to (as in Octo and VLA-style policies). Test on LIBERO first; port
to SO-101 if it helps.

## Change (new `wam.model.condition_tokens`, default false)

- adaLN keeps the global signals: observation and action timesteps, history-noise level.
- 9 new tokens appended to the sequence: instruction (linear projection of the 896-d embedding),
  current state, and each of the 7 past actions (one token per step), plus learned positions.
- The adaLN MLPs for instruction, past actions and state are not built: 51.3M parameters (exp025: 52.1M).
- Old checkpoints load unchanged (same module names; option off).

Everything else is the exp025 recipe (`config.yaml` template = exp025's run config).

## Evaluation

As exp025: `eval_wam.py` (rollouts, offline policy), then the full LIBERO benchmark
(36 training tasks × 50 episodes, policy mode, best.pt). Runs in parallel with exp033 (SO-101).

## Commands

```bash
.venv/bin/python train_wam.py --config experiments/exp034_wam_condition_tokens/config.yaml 2>&1 | tee runs/exp034_wam_condition_tokens/wam.log
.venv/bin/python eval_wam.py runs/exp034_wam_condition_tokens
.venv/bin/python benchmark_sim.py runs/exp034_wam_condition_tokens --checkpoint best.pt --mode policy
```

## Results

Pending.

## Conclusion and next steps

Pending.
