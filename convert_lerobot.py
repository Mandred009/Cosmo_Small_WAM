"""Convert LeRobot datasets (v2.1: per-episode parquet + MP4; v3.0: episodes concatenated
into shared files) into Cosmo episode files.

Keeps one camera (e.g. the wrist camera), center-cropped to a square and resized, and
subsamples to a target rate. For a stride of k frames, transition i goes from frame k*i to
frame k*(i+1), and its action is the last joint target issued in between (action[k*i + k-1]).
Absolute joint targets are kept as recorded; relative actions are a training option.

    .venv/bin/python convert_lerobot.py data/raw/community_v3 --list data/raw/community_v3/wrist_datasets.json
    .venv/bin/python convert_lerobot.py /path/to/my_lerobot_dataset --camera observation.images.wrist
"""

import argparse
import concurrent.futures as cf
import json
from pathlib import Path
import sys

import av
import numpy as np
from PIL import Image
import pyarrow.parquet as pq
from tqdm import tqdm


def decode(path, size):
    """All frames of a video, center-cropped to a square and resized to size x size."""
    frames = []
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            image = frame.to_image()
            side = min(image.size)
            left, top = (image.width - side) // 2, (image.height - side) // 2
            frames.append(np.asarray(image.crop((left, top, left + side, top + side)).resize((size, size), Image.BILINEAR)))
    return np.stack(frames)


def crop_resize(image, size):
    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    return np.asarray(image.crop((left, top, left + side, top + side)).resize((size, size), Image.BILINEAR))


def save_episode(path, frames, table, stride, fps, prompt, episode, root, camera, robot_type):
    """Subsample one episode (frames + its data rows) and write it."""
    n = min(len(frames), len(table['action']))  # videos can be a frame shorter/longer than the data
    keep = np.arange(0, n, stride)
    if len(keep) < 2:
        return False
    actions = np.asarray(table['action'], dtype=np.float32)
    transitions = len(keep) - 1
    truncated = np.zeros(transitions, dtype=bool)
    truncated[-1] = True
    np.savez_compressed(
        path, wrist_rgb=np.stack(frames)[keep], state=np.asarray(table['observation.state'], dtype=np.float32)[keep],
        actions=actions[keep[:-1] + stride - 1], dones=np.zeros(transitions, dtype=bool), truncated=truncated,
        timestamps=np.asarray(table['timestamp'], dtype=np.float64)[keep], control_hz=fps / stride, prompt=prompt,
        episode_index=episode, source=str(root), camera=camera, robot_type=robot_type, schema_version=1)
    return True


def convert_video_file_v3(root, camera, out_dir, target_hz, size, video, episodes):
    """v3.0: decode one shared video file once, streaming frames into its episodes by timestamp."""
    info = json.loads((root / 'meta' / 'info.json').read_text())
    stride = max(1, round(info['fps'] / target_hz))
    rows = {}
    for data_file in {(e['data/chunk_index'], e['data/file_index']) for e in episodes}:
        table = pq.read_table(root / info['data_path'].format(chunk_index=data_file[0], file_index=data_file[1]),
                              columns=['episode_index', 'action', 'observation.state', 'timestamp']).to_pydict()
        for i, episode in enumerate(table['episode_index']):
            row = rows.setdefault(episode, {'action': [], 'observation.state': [], 'timestamp': []})
            for key in row:
                row[key].append(table[key][i])
    pending = sorted(episodes, key=lambda e: e[f'videos/{camera}/from_timestamp'])
    pending = [e for e in pending if not (out_dir / f"episode_{e['episode_index']:06d}.npz").exists()]
    converted, frames, start, end = 0, [], None, None
    with av.open(str(video)) as container:
        for frame in container.decode(video=0):
            if not pending:
                break
            t = float(frame.pts * frame.time_base)
            episode = pending[0]
            start, end = episode[f'videos/{camera}/from_timestamp'], episode[f'videos/{camera}/to_timestamp']
            if t < start - 1e-3:
                continue
            if t >= end - 1e-3:  # this episode's window is over: write it, move to the next
                index = episode['episode_index']
                converted += save_episode(out_dir / f'episode_{index:06d}.npz', frames, rows[index], stride, info['fps'],
                                          episode['tasks'][0], index, root, camera, str(info.get('robot_type')))
                pending.pop(0)
                frames = []
                if not pending or t < pending[0][f'videos/{camera}/from_timestamp'] - 1e-3:
                    continue
            frames.append(crop_resize(frame.to_image(), size))
    if pending and frames:  # the last episode ends with the file
        index = pending[0]['episode_index']
        converted += save_episode(out_dir / f'episode_{index:06d}.npz', frames, rows[index], stride, info['fps'],
                                  pending[0]['tasks'][0], index, root, camera, str(info.get('robot_type')))
    return converted


def convert_dataset(root, camera, out_dir, target_hz, size):
    info = json.loads((root / 'meta' / 'info.json').read_text())
    tasks = {t['task_index']: t['task'] for t in map(json.loads, (root / 'meta' / 'tasks.jsonl').read_text().splitlines())}
    stride = max(1, round(info['fps'] / target_hz))
    out_dir.mkdir(parents=True, exist_ok=True)
    converted = 0
    for parquet in sorted((root / 'data').rglob('episode_*.parquet')):
        path = out_dir / parquet.with_suffix('.npz').name
        if path.exists():
            converted += 1
            continue
        table = pq.read_table(parquet).to_pydict()
        episode, chunk = table['episode_index'][0], parquet.parent.name
        video = root / 'videos' / chunk / camera / parquet.with_suffix('.mp4').name
        if not video.exists():
            continue
        frames = decode(video, size)
        n = min(len(frames), len(table['action']))  # videos can be a frame shorter/longer than the data
        keep = np.arange(0, n, stride)
        if len(keep) < 2:
            continue
        actions = np.asarray(table['action'], dtype=np.float32)
        state = np.asarray(table['observation.state'], dtype=np.float32)
        transitions = len(keep) - 1
        truncated = np.zeros(transitions, dtype=bool)
        truncated[-1] = True
        np.savez_compressed(
            path, wrist_rgb=frames[keep], state=state[keep],
            actions=actions[keep[:-1] + stride - 1],
            dones=np.zeros(transitions, dtype=bool), truncated=truncated,
            timestamps=np.asarray(table['timestamp'], dtype=np.float64)[keep],
            control_hz=info['fps'] / stride, prompt=tasks[table['task_index'][0]], episode_index=episode,
            source=str(root), camera=camera, robot_type=str(info.get('robot_type')), schema_version=1)
        converted += 1
    return converted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='a LeRobot dataset, or a folder of them with --list')
    parser.add_argument('--list', type=Path, help='wrist_datasets.json from download_wrist_data.py')
    parser.add_argument('--camera', help='camera key for a single dataset, e.g. observation.images.wrist')
    parser.add_argument('--out', type=Path, default=Path('data/so101_wrist'))
    parser.add_argument('--hz', type=float, default=15)
    parser.add_argument('--size', type=int, default=256)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if args.list:
        jobs = [(args.root / d['path'], d['wrist'], args.out / d['path'].replace('/', '__'))
                for d in json.loads(args.list.read_text())]
    else:
        jobs = [(args.root, args.camera, args.out / args.root.name)]
    jobs = [job for job in jobs if (job[0] / 'meta' / 'info.json').exists()]
    tasks = []
    for root, camera, out_dir in jobs:
        info = json.loads((root / 'meta' / 'info.json').read_text())
        if not str(info.get('codebase_version')).startswith('v3'):
            tasks.append((convert_dataset, (root, camera, out_dir, args.hz, args.size), root))
            continue
        # v3.0: one job per shared video file, with the episodes it contains.
        episodes = [row for f in sorted((root / 'meta' / 'episodes').rglob('*.parquet'))
                    for row in pq.read_table(f).to_pylist()]
        out_dir.mkdir(parents=True, exist_ok=True)
        by_video = {}
        for e in episodes:
            key = (e[f'videos/{camera}/chunk_index'], e[f'videos/{camera}/file_index'])
            by_video.setdefault(key, []).append(e)
        for (chunk, file), group in sorted(by_video.items()):
            video = root / info['video_path'].format(video_key=camera, chunk_index=chunk, file_index=file)
            tasks.append((convert_video_file_v3, (root, camera, out_dir, args.hz, args.size, video, group), video))
    with cf.ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(fn, *fn_args): label for fn, fn_args, label in tasks}
        for future in tqdm(cf.as_completed(futures), total=len(futures), desc='Converting', unit='job',
                           disable=not sys.stderr.isatty()):
            root = futures[future]
            try:
                tqdm.write(f'{root}: {future.result()} episodes')
                sys.stdout.flush()
            except Exception as error:
                tqdm.write(f'{root}: FAILED ({error})')
                sys.stdout.flush()


if __name__ == '__main__':
    main()
