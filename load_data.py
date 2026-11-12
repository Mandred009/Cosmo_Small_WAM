"""Load random-play frames for VAE training (small datasets fit in RAM)."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class PlayDataset(Dataset):
    def __init__(self, data_dir='data/random_play', camera='agentview_rgb', files=None, stride=1):
        files = sorted(Path(data_dir).rglob('episode_*.npz')) if files is None else list(files)
        if not files:
            raise FileNotFoundError(f'No episode files found in {data_dir}')

        # Load each episode once, keeping every stride-th frame as uint8 to save memory.
        episodes = []
        for path in files:
            with np.load(path, allow_pickle=False) as episode:
                episodes.append(torch.from_numpy(episode[camera][::stride].copy()))
        self.frames = torch.cat(episodes, dim=0)
        del episodes

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        # HWC uint8 [0, 255] -> CHW float32 [0, 1].
        return self.frames[index].permute(2, 0, 1).float() / 255.0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', default='data/random_play')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--camera', default='agentview_rgb',
                        choices=['agentview_rgb', 'eye_in_hand_rgb'])
    args = parser.parse_args()

    dataset = PlayDataset(args.data_dir, args.camera)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    images = next(iter(loader))
    print(f'Frames: {len(dataset)}')
    print(f'Batch: {tuple(images.shape)} (batch, channels, height, width)')
    print(f'Dtype: {images.dtype}; range: [{images.min():.3f}, {images.max():.3f}]')
