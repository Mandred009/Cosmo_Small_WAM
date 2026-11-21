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
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import HfHubHTTPError
    selected = json.loads(list_path.read_text())[:args.limit]
    for number, d in enumerate(selected, 1):
        patterns = [f"{d['path']}/meta/*", f"{d['path']}/data/**", f"{d['path']}/videos/**/{d['wrist']}/*"]
        while True:  # the Hub allows ~1000 requests per 5 minutes; files already present are skipped
            try:
                snapshot_download(REPO, repo_type='dataset', local_dir=args.out, allow_patterns=patterns, max_workers=8)
                break
            except HfHubHTTPError as error:
                if getattr(error.response, 'status_code', None) != 429:
                    raise
                print('  rate limited; waiting 5 minutes', flush=True)
                time.sleep(300)
        print(f"[{number}/{len(selected)}] {d['path']}: {d['episodes']} episodes", flush=True)
    print(f'Downloaded {len(selected)} datasets to {args.out}')


if __name__ == '__main__':
    main()
