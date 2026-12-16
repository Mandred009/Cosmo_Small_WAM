# A script for various utility functions and classes

from contextlib import contextmanager
from datetime import datetime
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import yaml

CONFIG_PATH = "config.yaml"

def get_config(config_path:str=CONFIG_PATH):
    with open(config_path,'r') as file:
        config = yaml.safe_load(file)
    return config

# Quaternions are (x, y, z, w), matching robosuite. Both functions work on [..., N] arrays.
def quat2axisangle(quat):
    # Same convention as robosuite.utils.transform_utils.quat2axisangle: angle in [0, 2*pi].
    w = np.clip(quat[..., 3:], -1.0, 1.0)
    den = np.sqrt(1.0 - w * w)
    safe = np.where(den < 1e-8, 1.0, den)
    return np.where(den < 1e-8, 0.0, quat[..., :3] * 2.0 * np.arccos(w) / safe)

def axisangle2quat(vec):
    angle = np.linalg.norm(vec, axis=-1, keepdims=True)
    safe = np.where(angle < 1e-8, 1.0, angle)
    axis = np.where(angle < 1e-8, 0.0, vec / safe)
    return np.concatenate([axis * np.sin(angle / 2), np.cos(angle / 2)], axis=-1)

def count_params(model):
    """Parameter counts for the whole model and each top-level submodule."""
    counts = {name: sum(p.numel() for p in child.parameters()) for name, child in model.named_children()}
    counts['total'] = sum(p.numel() for p in model.parameters())
    counts['trainable'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return counts

def write_run_info(output_dir, config_path, params, writer=None):
    """Record what produced a run: command, config, git commit and parameter counts."""
    def git(*args):
        try:
            return subprocess.run(['git', *args], capture_output=True, text=True,
                                  cwd=Path(__file__).parent).stdout.strip()
        except OSError:
            return ''
    info = {
        'started': datetime.now().isoformat(timespec='seconds'),
        'command': ' '.join(sys.argv), 'config': str(Path(config_path).resolve()),
        'git_commit': git('rev-parse', 'HEAD'), 'git_dirty': bool(git('status', '--porcelain')),
        'params': params,
    }
    (Path(output_dir) / 'run_info.json').write_text(json.dumps(info, indent=2) + '\n')
    if writer is not None:
        writer.add_text('run/info', f"```\n{json.dumps(info, indent=2)}\n```")
        writer.add_text('run/config', f"```\n{Path(config_path).read_text()}\n```")
    return info

def split_episodes(files, fraction, seed):
    """Shuffle whole episodes with a fixed seed and hold out a fraction: (train, val).
    Every trainer uses this, so the same directory, fraction and seed give the same split."""
    files = sorted(files)
    if fraction <= 0:  # train on everything
        return files, []
    random.Random(seed).shuffle(files)
    val_count = min(len(files) - 1, max(1, int(len(files) * fraction)))
    return files[val_count:], files[:val_count]


def load_episode_splits(settings):
    """Load explicit episode lists with paths relative to the configured data directory."""
    manifest = Path(settings['split_manifest'])
    data_dir = Path(settings['data_dir'])
    entries = json.loads(manifest.read_text())
    splits = tuple([data_dir / entry for entry in entries[name]] for name in ('train', 'val', 'test'))
    files = [path.resolve() for split in splits for path in split]
    if not splits[0] or not splits[1] or len(set(files)) != len(files):
        raise ValueError(f'{manifest}: need distinct paths with nonempty train and validation splits')
    missing = [path for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f'{manifest}: missing episode {missing[0]}')
    return splits


@contextmanager
def atomic_output(path):
    """Publish a completed file without exposing an in-progress write to readers."""
    with NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', suffix='.tmp', delete=False) as file:
        pending = Path(file.name)
    try:
        yield pending
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def save_checkpoint(checkpoint, path):
    import torch

    with atomic_output(path) as pending:
        torch.save(checkpoint, pending)

