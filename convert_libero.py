"""Convert LIBERO demos (physical-intelligence/libero, LeRobot v2) into Cosmo episode files."""

import argparse
import io
import json
import os
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from utils import axisangle2quat

HF_REPO = 'datasets--physical-intelligence--libero'


def default_source():
    hub = Path(os.environ.get('HF_HOME', Path.home() / '.cache' / 'huggingface')) / 'hub'
    snapshots = sorted((hub / HF_REPO / 'snapshots').glob('*/meta/info.json'))
    return snapshots[-1].parent.parent if snapshots else None


def decode(images, mirror):
    frames = np.stack([np.asarray(Image.open(io.BytesIO(image['bytes'])).convert('RGB')) for image in images])
    # The dataset stores raw renders rotated 180 degrees (OpenVLA/openpi convention);
    # play_libero.py only flips vertically, so mirror horizontally to match it.
    return np.ascontiguousarray(frames[:, :, ::-1]) if mirror else frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--src', type=Path, default=default_source(),
                        help='dataset snapshot directory (default: Hugging Face cache)')
    parser.add_argument('--task', help='task index or a unique substring of the instruction')
    parser.add_argument('--list-tasks', action='store_true')
    parser.add_argument('--max-episodes', type=int, help='convert at most N episodes of the task')
    parser.add_argument('--out', type=Path, default=Path('data/libero_demos'))
    parser.add_argument('--keep-orientation', action='store_true',
                        help='keep the dataset 180-degree rotation instead of matching play_libero.py')
    args = parser.parse_args()
    if args.src is None or not (args.src / 'meta' / 'info.json').exists():
        parser.error('Dataset not found; pass --src /path/to/physical-intelligence/libero snapshot')
    if args.max_episodes is not None and args.max_episodes <= 0:
        parser.error('--max-episodes must be positive')

    info = json.loads((args.src / 'meta' / 'info.json').read_text())
    tasks = [json.loads(line) for line in (args.src / 'meta' / 'tasks.jsonl').read_text().splitlines()]
    episodes = [json.loads(line) for line in (args.src / 'meta' / 'episodes.jsonl').read_text().splitlines()]
    counts = {}
    for episode in episodes:
        counts[episode['tasks'][0]] = counts.get(episode['tasks'][0], 0) + 1
    if args.list_tasks or args.task is None:
        for task in tasks:
            print(f"{task['task_index']:3d}  {counts.get(task['task'], 0):3d} episodes  {task['task']}")
        if args.task is None:
            print('Choose one with --task INDEX')
        return

    if args.task.isdigit():
        matches = [t for t in tasks if t['task_index'] == int(args.task)]
    else:
        matches = [t for t in tasks if args.task.lower() in t['task'].lower()]
    if len(matches) != 1:
        parser.error(f'--task matched {len(matches)} tasks; use --list-tasks and pass an index')
    prompt = matches[0]['task']
    selected = [e for e in episodes if e['tasks'][0] == prompt][:args.max_episodes]

    out_dir = args.out / re.sub(r'[^a-z0-9]+', '_', prompt.lower()).strip('_')
    out_dir.mkdir(parents=True, exist_ok=True)
    hz = info['fps']
    print(f'Converting {len(selected)} episodes of "{prompt}" to {out_dir}', flush=True)
    for number, episode in enumerate(selected):
        path = out_dir / f'episode_{number:05d}.npz'
        if path.exists():
            print(f'Skipping existing {path}')
            continue
        index = episode['episode_index']
        table = pq.read_table(args.src / info['data_path'].format(
            episode_chunk=index // info['chunks_size'], episode_index=index))
        if table.num_rows < 2 or len(set(table.column('task_index').to_pylist())) != 1:
            raise ValueError(f'Episode {index}: expected >= 2 frames of a single task')
        state = np.asarray(table.column('state').to_pylist(), dtype=np.float32)
        # Row t holds observation t and the action taken from it. The last action has
        # no recorded result, so N rows give T = N - 1 transitions and N observations.
        actions = np.asarray(table.column('actions').to_pylist()[:-1], dtype=np.float32)
        transitions = len(actions)
        truncated = np.zeros(transitions, dtype=bool)
        truncated[-1] = True  # The recording stops before the final action's outcome.
        np.savez_compressed(
            path,
            agentview_rgb=decode(table.column('image').to_pylist(), not args.keep_orientation),
            eye_in_hand_rgb=decode(table.column('wrist_image').to_pylist(), not args.keep_orientation),
            actions=actions,
            eef_pos=state[:, :3],
            eef_quat=axisangle2quat(state[:, 3:6].astype(np.float64)).astype(np.float32),
            gripper_qpos=state[:, 6:8],
            dones=np.zeros(transitions, dtype=bool), truncated=truncated,
            timestamps=np.arange(transitions + 1, dtype=np.float64) / hz,
            control_hz=hz, task=prompt, prompt=prompt, episode_index=index,
            source='physical-intelligence/libero', schema_version=1)
        print(f'Saved {path}: {transitions} transitions', flush=True)


if __name__ == '__main__':
    main()
