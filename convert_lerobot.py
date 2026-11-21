"""Convert LeRobot v2.1 datasets (per-episode parquet + MP4) into Cosmo episode files.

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

import av
import numpy as np
from PIL import Image
import pyarrow.parquet as pq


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
    with cf.ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(convert_dataset, *job, args.hz, args.size): job for job in jobs}
        for future in cf.as_completed(futures):
            root = futures[future][0]
            try:
                print(f'{root}: {future.result()} episodes', flush=True)
            except Exception as error:
                print(f'{root}: FAILED ({error})', flush=True)


if __name__ == '__main__':
    main()
