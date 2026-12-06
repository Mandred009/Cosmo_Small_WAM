# Contributing to Cosmo

Thanks for your interest! Bug fixes, documentation, tests, tooling and research ideas are all
welcome. Issues labeled [`good first issue`](../../issues?q=is%3Aopen+label%3A%22good+first+issue%22)
are small and self-contained; [`help wanted`](../../issues?q=is%3Aopen+label%3A%22help+wanted%22)
issues are bigger, often research questions.

Questions and ideas that are not yet a concrete task belong in
[Discussions](../../discussions).

## Setup

Follow [Setup](README.md#setup) in the README. The tests and the script checks run on the CPU
and need only the core dependencies:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy PyYAML Pillow tensorboard matplotlib pyarrow av huggingface-hub transformers \
    opencv-python-headless pytest
```

## Before opening a pull request

CI runs the same two checks on every pull request:

```bash
# every script starts
for s in train_vae train_wam eval_wam convert_lerobot convert_libero download_wrist_data \
    embed_instructions export_model run_so101 eval_sim benchmark_sim eval_dream; do
  python "$s.py" --help > /dev/null || echo "FAILED: $s.py"
done
# tests
pytest tests -q
```

- Keep pull requests focused: one change per PR.
- Reference the issue (`Closes #N`) when there is one.
- New options default to the current behavior, so existing checkpoints and configs keep working.
- Document new `config.yaml` keys in the [configuration reference](README.md#configuration-reference).
- Tests should cover behavior, not restate defaults from `config.yaml`.

## Changes to the model or training

Changes that affect what the model learns (architecture, losses, data handling, sampling) are
merged only with evidence that they help. Lower training or validation loss is not enough:
closed-loop success and offline metrics have often disagreed (see exp034 on the `exp` branch).

The reference is the LIBERO benchmark of the current recipe (`config.yaml`), **81.4%**:

```bash
.venv/bin/python train_wam.py --config <your config>
.venv/bin/python eval_wam.py runs/<run>
.venv/bin/python benchmark_sim.py runs/<run> --checkpoint best.pt --mode policy
```

Training takes ~12 hours on one RTX 3090, the benchmark ~3 hours. If you have no GPU or no LIBERO
setup, open the pull request anyway and say so: a maintainer can run the comparison. Results are
recorded as an experiment on the [`exp` branch](../../tree/exp) (see `experiment.md` there), so
negative results are kept too.

## Reporting bugs

Use the bug report template. Include the command, the config (or what you changed from
`config.yaml`), the full error, and your PyTorch and CUDA versions.

## License

By contributing, you agree that your contributions are licensed under the [MIT License](LICENSE).
