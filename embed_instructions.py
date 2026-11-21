"""Embed every task instruction under a data directory with a frozen language model.

Writes {prompt: embedding} to <data_dir>/instruction_embeddings.pt, the mean of the final
hidden states over the instruction's tokens. Training and evaluation read this table, so
the language model is only needed here (and for any new instruction).

    .venv/bin/python embed_instructions.py data/libero_demos
"""

import argparse
from pathlib import Path

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_dir', type=Path)
    parser.add_argument('--model', default='Qwen/Qwen2.5-0.5B-Instruct')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    from transformers import AutoModel, AutoTokenizer

    def prompt(path):  # reads only the small 'prompt' entry of the archive
        with np.load(path, allow_pickle=False) as data:
            return str(data['prompt'])
    prompts = sorted({prompt(path) for path in args.data_dir.rglob('episode_*.npz')})  # tasks can vary within a folder
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model, dtype=torch.float32).to(args.device).eval()
    embeddings = {}
    with torch.no_grad():
        for prompt in prompts:
            tokens = tokenizer(prompt, return_tensors='pt').to(args.device)
            hidden = model(**tokens).last_hidden_state[0]  # [tokens, dim]
            embeddings[prompt] = hidden.mean(dim=0).float().cpu()
    path = args.data_dir / 'instruction_embeddings.pt'
    torch.save({'model': args.model, 'pooling': 'mean of last hidden state', 'embeddings': embeddings}, path)
    dim = next(iter(embeddings.values())).shape[0]
    print(f'Embedded {len(embeddings)} instructions ({dim}-d) with {args.model} -> {path}')


if __name__ == '__main__':
    main()
