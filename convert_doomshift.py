"""Download the Arena 2 pilot and convert its DoomShift Parquet files to Cosmo episodes."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

import numpy as np
from PIL import Image, ImageOps
import pyarrow.parquet as pq


REVISION = 'cab7cb4b6a6d3c5d92b191ed65357344ee536324'
SOURCE = f'https://huggingface.co/datasets/RohanNaga/doom-dense-arnold/resolve/{REVISION}'
SPLITS = {'train': tuple(range(0, 32, 4)), 'val': (6000, 6004), 'test': (7000, 7004)}
BUTTONS = 19
IMAGE_SIZE = 128
PROMPT = 'Play DoomShift Arena 2.'


def download(url, path):
    temporary = path.with_suffix('.partial')
    try:
        urlretrieve(url, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def convert(source, destination, episode):
    table = pq.read_table(source, columns=['tic', 'deaths', 'buttons', 'frame', 'pos_x', 'pos_y', 'angle', 'health', 'ammo'])
    tics = table['tic'].to_numpy()
    deaths = table['deaths'].to_numpy()
    boundaries = np.flatnonzero((np.diff(tics) != 1) | (np.diff(deaths) != 0)) + 1
    button_strings = table['buttons'].to_pylist()
    if any(not set(buttons) <= {'0', '1'} for buttons in button_strings):
        raise ValueError(f'{source}: invalid button vector')
    bits = ''.join(buttons[:BUTTONS].ljust(BUTTONS, '0') for buttons in button_strings)
    actions = (np.frombuffer(bits.encode('ascii'), dtype=np.uint8).reshape(-1, BUTTONS) - ord('0')).astype(np.float32)
    angle = np.deg2rad(table['angle'].to_numpy())
    states = np.column_stack((table['pos_x'].to_numpy(), table['pos_y'].to_numpy(), np.sin(angle), np.cos(angle),
                              table['health'].to_numpy(), table['ammo'].to_numpy())).astype(np.float32)
    frames = table['frame']
    transitions = 0
    for life, (start, stop) in enumerate(zip(np.r_[0, boundaries], np.r_[boundaries, len(tics)])):
        if stop - start < 2:
            continue
        images = np.empty((stop - start, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
        for i, frame in enumerate(frames.slice(start, stop - start)):
            with Image.open(io.BytesIO(frame.as_py())) as image:
                images[i] = ImageOps.pad(image.convert('RGB'), (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        count = stop - start - 1
        dones, truncated = np.zeros(count, dtype=bool), np.zeros(count, dtype=bool)
        truncated[-1] = True
        np.savez_compressed(destination / f'episode_{life:03d}.npz', doom_rgb=images, actions=actions[start:stop - 1],
                            state=states[start:stop], dones=dones, truncated=truncated, prompt=PROMPT,
                            source_episode=episode, start_tic=tics[start], fps=35)
        transitions += count
    if not transitions:
        raise ValueError(f'{source}: no valid transitions')
    print(f'ep_{episode:05d}: {transitions:,} transitions across {len(list(destination.glob("*.npz")))} lives', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('data/doomshift'))
    parser.add_argument('--episodes', type=int, nargs='+', help='convert only these selected IDs (default: all)')
    parser.add_argument('--extra-train-episodes', type=int, default=0,
                        help='add more Arena 2 training episodes and write a separate split manifest')
    args = parser.parse_args()
    extra = args.extra_train_episodes
    arena2_train_ids = range(0, 6000, 4)
    if not 0 <= extra <= len(arena2_train_ids) - len(SPLITS['train']):
        parser.error('--extra-train-episodes exceeds DoomShift’s published Arena 2 training split')
    splits = {**SPLITS, 'train': tuple(arena2_train_ids[:len(SPLITS['train']) + extra])}
    unknown_ids = set(args.episodes or ()) - {episode for ids in splits.values() for episode in ids}
    if unknown_ids:
        parser.error(f'episode IDs are outside this selection: {sorted(unknown_ids)}')
    staging = args.out / '.staging'
    staging.mkdir(parents=True, exist_ok=True)
    index_path = args.out / 'source_index.parquet'
    if not index_path.exists():
        download(f'{SOURCE}/index_arenas.parquet', index_path)
    index = {row['episode_id']: row for row in pq.read_table(index_path).to_pylist()}
    manifest = {split: [] for split in splits}
    for split, ids in splits.items():
        for episode in ids:
            entry = index[episode]
            if entry['map_id'] != 2:
                raise ValueError(f'Episode {episode} is outside Arena 2')
            destination = args.out / split / Path(entry['file']).stem
            if not destination.exists() and (args.episodes is None or episode in args.episodes):
                source = staging / entry['file']
                if not source.exists():
                    print(f'Downloading {entry["file"]} ({entry["bytes"] / 1e6:.0f} MB)', flush=True)
                    download(f'{SOURCE}/arenas/{entry["file"]}', source)
                with source.open('rb') as file:
                    checksum = hashlib.file_digest(file, 'md5').hexdigest()
                if checksum != entry['md5']:
                    source.unlink()
                    raise ValueError(f'{source}: checksum mismatch; rerun to download again')
                destination.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(dir=staging) as directory:
                    converted = Path(directory) / 'episodes'
                    converted.mkdir()
                    convert(source, converted, episode)
                    converted.rename(destination)
                source.unlink()
            manifest[split].extend(path.relative_to(args.out).as_posix() for path in sorted(destination.glob('episode_*.npz')))
    manifest_path = args.out / (f'splits_train{len(splits["train"])}.json' if extra else 'splits.json')
    pending = manifest_path.with_suffix('.partial')
    pending.write_text(json.dumps(manifest, indent=2) + '\n')
    pending.replace(manifest_path)


if __name__ == '__main__':
    main()
