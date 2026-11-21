"""Find and download single-arm SO-100/SO-101 datasets with a wrist camera from LeRobot's
community collection (HuggingFaceVLA/community_dataset_v3, Apache-2.0).

The collection renames cameras to image/image2/...; the wrist camera is identified from
each contributor's original repository (names like 'wrist' or 'gripper'), matched by
camera order. Only metadata, parquet data and the wrist video stream are downloaded.

    .venv/bin/python download_wrist_data.py --list            # select datasets, write the list
    .venv/bin/python download_wrist_data.py --limit 3         # download the first 3
    .venv/bin/python download_wrist_data.py                   # download all
"""

import argparse
import concurrent.futures as cf
import json
import os
from pathlib import Path
import re
import time
import urllib.request

REPO = 'HuggingFaceVLA/community_dataset_v3'
WRIST_NAMES = ('wrist', 'hand', 'gripper', 'eef', 'ee_')


def get_json(url):
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            return json.load(response)
    except Exception:
        return None


def cameras(info):
    return [key for key, value in info['features'].items() if value.get('dtype') in ('video', 'image')]


def select_datasets(workers=16):
    tree = lambda path: get_json(f'https://huggingface.co/api/datasets/{REPO}/tree/main/{path}')
    info = lambda repo, path: get_json(f'https://huggingface.co/datasets/{repo}/resolve/main/{path}meta/info.json')
    with cf.ThreadPoolExecutor(workers) as pool:
        users = [x['path'] for x in tree('') if x['type'] == 'directory']
        paths = [x['path'] for t in pool.map(tree, users) if t for x in t if x['type'] == 'directory']
        infos = dict(zip(paths, pool.map(lambda p: info(REPO, f'{p}/'), paths)))

    def match(path):
        community = infos[path]
        if (not community or 'so1' not in str(community.get('robot_type')).lower()
                or community['features'].get('action', {}).get('shape') != [6]):
            return None
        user, name = path.split('/', 1)
        for candidate in dict.fromkeys([name, re.sub(r'-\d+$', '', name)]):
            original = info(f'{user}/{candidate}', '')
            if not original:
                continue
            names, renamed = cameras(original), cameras(community)
            wrist = [c for c in names if any(w in c.split('.')[-1].lower() for w in WRIST_NAMES)]
            if wrist and len(names) == len(renamed):
                return {'path': path, 'original': f'{user}/{candidate}', 'wrist': renamed[names.index(wrist[0])],
                        'wrist_original_name': wrist[0], 'episodes': community['total_episodes'],
                        'frames': community['total_frames'], 'fps': community['fps']}
        return None

    with cf.ThreadPoolExecutor(workers) as pool:
        return [m for m in pool.map(match, sorted(infos)) if m]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('data/raw/community_v3'))
    parser.add_argument('--list', action='store_true', help='only (re)build the dataset list')
    parser.add_argument('--limit', type=int, help='download only the first N datasets')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    list_path = args.out / 'wrist_datasets.json'
    if args.list or not list_path.exists():
        selected = select_datasets()
        list_path.write_text(json.dumps(selected, indent=1) + '\n')
        print(f'{len(selected)} datasets, {sum(d["episodes"] for d in selected)} episodes, '
              f'{sum(d["frames"] for d in selected)} frames -> {list_path}')
        if args.list:
            return
    # Fetch each file by its known path: listing this large repository and the xet backend
    # both spend the API quota (~1000 requests / 5 min); plain file downloads have a larger one.
    os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError, LocalEntryNotFoundError

    def fetch(filename):
        while True:
            try:
                return hf_hub_download(REPO, filename, repo_type='dataset', local_dir=args.out)
            except EntryNotFoundError as error:
                if not isinstance(error, LocalEntryNotFoundError):  # genuinely missing on the Hub
                    print(f'  missing on the Hub, skipped: {filename}', flush=True)
                    return None
                time.sleep(60)  # a 429 during the initial file check (no response attached)
            except HfHubHTTPError as error:
                if '429' not in str(error):
                    raise
                time.sleep(60)  # rate limited (~5000 file requests / 5 min): wait and retry

    selected = json.loads(list_path.read_text())[:args.limit]
    for number, d in enumerate(selected, 1):
        meta = [f"{d['path']}/meta/{name}" for name in ('info.json', 'tasks.jsonl', 'episodes.jsonl')]
        info = json.loads(Path(fetch(meta[0])).read_text())
        episodes_file = fetch(meta[2])  # actual episode indices: cleaned datasets can have gaps
        indices = [json.loads(line)['episode_index'] for line in Path(episodes_file).read_text().splitlines() if line]
        files = meta[1:2]
        for episode in indices:
            chunk = episode // info['chunks_size']
            files.append(f"{d['path']}/" + info['data_path'].format(episode_chunk=chunk, episode_index=episode))
            files.append(f"{d['path']}/" + info['video_path'].format(episode_chunk=chunk, video_key=d['wrist'],
                                                                      episode_index=episode))
        files = [f for f in files if not (args.out / f).exists()]
        with cf.ThreadPoolExecutor(8) as pool:
            list(pool.map(fetch, files))
        print(f"[{number}/{len(selected)}] {d['path']}: {d['episodes']} episodes ({len(files)} files fetched)", flush=True)
    print(f'Downloaded {len(selected)} datasets to {args.out}')


if __name__ == '__main__':
    main()
