"""Closed-loop evaluation of a world-action model's policy in the LIBERO simulator.

For each of the task's fixed initial states: wait 10 steps (gripper open) while objects
settle, then every `--replan` steps encode the last K camera frames with the frozen VAE,
sample an action chunk (policy or joint mode), and execute its first `--replan` actions.
An episode succeeds when the environment reports the task done. Several environments
run in lockstep so the model samples for all of them in one batch.

    .venv/bin/python eval_sim.py runs/exp012_wam_joint_diffusion --checkpoint last.pt
"""

import argparse
import json
import os
from pathlib import Path

# Must precede MuJoCo/LIBERO imports.
os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('NUMBA_CACHE_DIR', str(Path(__file__).resolve().parent / '.cache/numba'))

import numpy as np
import torch

from eval_wam import load
from utils import quat2axisangle
from wam import wam_sample

SETTLE_ACTION = np.array([0, 0, 0, 0, 0, 0, -1.0])  # no motion, gripper open
MAX_STEPS = {'libero_spatial': 220, 'libero_object': 280, 'libero_goal': 300, 'libero_10': 520, 'libero_90': 400}


def setup_libero():
    """Point LIBERO at its own checkout (project-local config, no first-run prompt)."""
    import importlib.util
    import yaml
    spec = importlib.util.find_spec('libero')
    if spec is None:
        raise SystemExit('LIBERO not importable; add its checkout to the venv (see README)')
    root = Path(next(iter(spec.submodule_search_locations))) / 'libero'
    config_dir = Path(os.environ.setdefault('LIBERO_CONFIG_PATH', str(Path(__file__).resolve().parent / '.libero')))
    config_dir.mkdir(parents=True, exist_ok=True)
    if not (config_dir / 'config.yaml').exists():
        (config_dir / 'config.yaml').write_text(yaml.safe_dump({
            'benchmark_root': str(root), 'bddl_files': str(root / 'bddl_files'),
            'init_states': str(root / 'init_files'), 'assets': str(root / 'assets'),
            'datasets': str(Path(__file__).resolve().parent)}))


def find_task(prompt):
    from libero.libero import benchmark
    for name in ('libero_goal', 'libero_spatial', 'libero_object', 'libero_10', 'libero_90'):
        suite = benchmark.get_benchmark_dict()[name]()
        for index in range(suite.get_num_tasks()):
            if suite.get_task(index).language == prompt:
                return name, suite, index
    raise SystemExit(f'Task not found in LIBERO suites: {prompt}')


def observe(obs):
    """Camera frame and state in the training format (see convert_libero.py / train_wm.py)."""
    frame = np.ascontiguousarray(obs['agentview_image'][::-1])  # upright, as play_libero.py
    state = np.concatenate([obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat']),
                            [np.abs(obs['robot0_gripper_qpos']).sum()]]).astype(np.float32)
    return frame, state


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path, help='experiment run folder containing wam/<checkpoint>')
    parser.add_argument('--checkpoint', default='last.pt')
    parser.add_argument('--mode', choices=['policy', 'joint'], default='policy')
    parser.add_argument('--task', help='task folder name or instruction (default: the training task of a single-task run)')
    parser.add_argument('--episodes', type=int, default=50, help='initial states to evaluate (task has 50)')
    parser.add_argument('--replan', type=int, default=4, help='actions executed per sampled chunk')
    parser.add_argument('--parallel', type=int, default=10, help='environments run in lockstep')
    parser.add_argument('--max-steps', type=int, help='default: per-suite limit used by openpi')
    parser.add_argument('--videos', type=int, default=4, help='episodes to save as MP4')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    setup_libero()
    import imageio.v2 as imageio
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    device = torch.device(args.device)
    checkpoint, model, vae = load(args.run_dir, device, args.checkpoint)
    config, stats = checkpoint['config'], checkpoint['stats']
    settings, K, chunk = config['train'], config['model']['history_len'], config['model']['action_chunk']
    if not 1 <= args.replan <= chunk:
        parser.error(f'--replan must be between 1 and the action chunk ({chunk})')
    to_device = lambda value: value.to(device)
    latent_mean, latent_std = map(to_device, stats['latent'])
    a_mean, a_std = to_device(stats['action_mean']), to_device(stats['action_std'])
    o_mean, o_std = to_device(stats['proprio_mean']), to_device(stats['proprio_std'])
    alpha_bars = torch.cumprod(1 - checkpoint['betas'].to(device), dim=0)
    if args.task:
        task_dir = Path(settings['data_dir']) / args.task
        prompt = str(np.load(next(task_dir.glob('episode_*.npz')))['prompt']) if task_dir.is_dir() else args.task
    else:
        prompt = str(np.load(checkpoint['train_files'][0])['prompt'])
    trained_prompts = {str(np.load(f)['prompt']) for f in {Path(f).parent / 'episode_00000.npz' for f in checkpoint['train_files']}}
    if config['model'].get('text_dim'):
        # Language-conditioned model: the instruction's normalized embedding is the task input.
        if prompt not in stats['instructions']:
            parser.error(f'No embedding for "{prompt}"; add it with embed_instructions.py')
        task_vector = ((stats['instructions'][prompt] - stats['text_mean']) / stats['text_scale']).to(device)
    elif prompt not in trained_prompts:
        parser.error('This model is conditioned on a task ID and only knows its training task')
    suite_name, suite, task_index = find_task(prompt)
    task = suite.get_task(task_index)
    # LIBERO's own loader uses torch.load's old default; these files ship with the LIBERO checkout.
    init_states = torch.load(os.path.join(get_libero_path('init_states'), task.problem_folder, task.init_states_file),
                             weights_only=False)
    max_steps = args.max_steps or MAX_STEPS[suite_name]
    episodes = min(args.episodes, len(init_states))
    out_dir = (args.run_dir / 'wam' / f'sim_{Path(args.checkpoint).stem}_{args.mode}_replan{args.replan}'
               / (args.task or task.name))
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'{suite_name} task {task_index}: "{prompt}" | {episodes} episodes, max {max_steps} steps, '
          f'{args.mode} mode, replan every {args.replan} | '
          f'{"training task" if prompt in trained_prompts else "HELD-OUT task (never trained on)"}', flush=True)

    def encode(frames):
        images = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float().to(device) / 255
        return (vae.encoder(images)[0] - latent_mean) / latent_std

    results = []
    for group in range(0, episodes, args.parallel):
        ids = list(range(group, min(group + args.parallel, episodes)))
        envs = [OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(task_index),
                                   camera_heights=256, camera_widths=256) for _ in ids]
        frames, states, actions, videos, done, steps = {}, {}, {}, {}, {}, {}
        for env, i in zip(envs, ids):
            env.seed(args.seed + i)
            env.reset()
            obs = env.set_init_state(init_states[i])
            frames[i], actions[i], videos[i] = [], [], []
            for _ in range(max(10, K)):  # let objects settle; these steps fill the history
                obs, _, _, _ = env.step(SETTLE_ACTION)
                frame, states[i] = observe(obs)
                frames[i].append(frame)
                actions[i].append(SETTLE_ACTION.astype(np.float32))
                videos[i].append(frame)
            done[i], steps[i] = False, 0
        generator = torch.Generator(device=device).manual_seed(args.seed + group)
        while True:
            active = [i for i in ids if not done[i] and steps[i] < max_steps]
            if not active:
                break
            history = torch.stack([encode(frames[i][-K:]) for i in active])
            # Past actions: the K-1 actions between the history frames (normalized).
            past = torch.from_numpy(np.stack([np.stack(actions[i][-(K - 1):]) for i in active])).to(device)
            state = torch.from_numpy(np.stack([states[i] for i in active])).to(device)
            n = len(active)
            labels = (task_vector.expand(n, -1) if config['model'].get('text_dim')
                      else torch.full((n,), settings['label_id'], dtype=torch.long, device=device))
            _, chunk_actions, _ = wam_sample(
                model, (n,) + tuple(history.shape[2:]), (n, chunk, len(a_mean)), len(o_mean), alpha_bars,
                settings['sample_steps'], args.mode, labels, history, (past - a_mean) / a_std,
                (state - o_mean) / o_std, generator=generator)
            chunk_actions = (chunk_actions * a_std + a_mean).clamp(-1, 1).cpu().numpy()
            for row, i in enumerate(active):
                env = envs[ids.index(i)]
                for action in chunk_actions[row, :args.replan]:
                    obs, _, env_done, _ = env.step(action)
                    frame, states[i] = observe(obs)
                    frames[i].append(frame)
                    actions[i].append(action.astype(np.float32))
                    videos[i].append(frame)
                    steps[i] += 1
                    frames[i], actions[i] = frames[i][-K:], actions[i][-K:]  # keep only what the model needs
                    if env_done:
                        done[i] = True
                        break
                    if steps[i] >= max_steps:
                        break
        for env, i in zip(envs, ids):
            results.append({'episode': i, 'success': bool(done[i]), 'steps': steps[i]})
            if i < args.videos:
                imageio.mimwrite(out_dir / f'episode_{i:02d}_{"success" if done[i] else "fail"}.mp4',
                                 videos[i], fps=20, macro_block_size=1)
            env.close()
        so_far = sum(r['success'] for r in results)
        print(f'  episodes {ids[0]}-{ids[-1]}: {sum(done[i] for i in ids)}/{len(ids)} succeeded '
              f'(total {so_far}/{len(results)})', flush=True)

    successes = [r for r in results if r['success']]
    report = {'run_dir': str(args.run_dir), 'checkpoint': args.checkpoint, 'checkpoint_epoch': checkpoint['epoch'],
              'suite': suite_name, 'task_index': task_index, 'prompt': prompt, 'mode': args.mode,
              'replan': args.replan, 'max_steps': max_steps, 'episodes': len(results),
              'held_out_task': prompt not in trained_prompts,
              'success_rate': len(successes) / len(results),
              'mean_steps_successful': float(np.mean([r['steps'] for r in successes])) if successes else None,
              'per_episode': results}
    (out_dir / 'sim_metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f"Success rate: {len(successes)}/{len(results)} = {report['success_rate']:.1%}"
          + (f" | mean steps when successful {report['mean_steps_successful']:.0f}" if successes else ''))
    print(f'Saved metrics and videos to {out_dir.resolve()}')


if __name__ == '__main__':
    main()
