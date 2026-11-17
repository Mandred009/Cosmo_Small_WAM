"""How accurate is data the world-action model generates on its own ("dreams")?

For each initial state of a LIBERO task: settle for 10 real steps, then let the WAM dream
an episode with no simulator. Every `--replan` steps it samples an action chunk (policy
mode) from its *imagined* history, then generates each next frame and robot state from
those actions (world-model mode), feeding its own outputs back in. The dreamed actions are
then replayed open loop in the simulator from the same initial state (LIBERO physics is
deterministic), and the dream is scored against what really happens:

- fidelity: pixel MSE (decoded dream vs simulator frame) and state MSE, per step;
- validity: whether the dreamed action sequence completes the task when executed.

    .venv/bin/python eval_dream.py runs/exp013_wam_all_tasks_language --task put_the_bowl_on_the_plate
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')

import numpy as np
import torch

from eval_sim import MAX_STEPS, SETTLE_ACTION, find_task, observe, setup_libero
from eval_wam import load
from train_wm import noise_history
from wam import wam_sample


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--checkpoint', default='best.pt')
    parser.add_argument('--task', help='task folder name (default: the training task of a single-task run)')
    parser.add_argument('--episodes', type=int, default=20)
    parser.add_argument('--horizon', type=int, help='dreamed steps (default: the suite step limit)')
    parser.add_argument('--replan', type=int, default=4)
    parser.add_argument('--parallel', type=int, default=10)
    parser.add_argument('--videos', type=int, default=3)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--history-noise', type=float, default=0.0,
                        help='noise std added to the history at sampling time (models trained with history noise)')
    parser.add_argument('--anchor-every', type=int, default=0,
                        help='replace the imagined history/state with real ones every N steps (0: pure dream)')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    setup_libero()
    import imageio.v2 as imageio
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    device = torch.device(args.device)
    checkpoint, model, vae = load(args.run_dir, device, args.checkpoint)
    config, stats, settings = checkpoint['config'], checkpoint['stats'], checkpoint['config']['train']
    K, chunk = config['model']['history_len'], config['model']['action_chunk']
    to = lambda value: value.to(device)
    latent_mean, latent_std = map(to, stats['latent'])
    a_mean, a_std, o_mean, o_std = map(to, (stats['action_mean'], stats['action_std'],
                                            stats['proprio_mean'], stats['proprio_std']))
    alpha_bars = torch.cumprod(1 - checkpoint['betas'].to(device), dim=0)
    if args.task:
        prompt = str(np.load(next((Path(settings['data_dir']) / args.task).glob('episode_*.npz')))['prompt'])
    else:
        prompt = str(np.load(checkpoint['train_files'][0])['prompt'])
    suite_name, suite, task_index = find_task(prompt)
    task = suite.get_task(task_index)
    init_states = torch.load(os.path.join(get_libero_path('init_states'), task.problem_folder, task.init_states_file),
                             weights_only=False)
    horizon = args.horizon or MAX_STEPS[suite_name]
    episodes = min(args.episodes, len(init_states))
    if config['model'].get('text_dim'):
        task_vector = to((stats['instructions'][prompt] - stats['text_mean']) / stats['text_scale'])
        condition = lambda n: task_vector.expand(n, -1)
    else:
        condition = lambda n: torch.full((n,), settings['label_id'], dtype=torch.long, device=device)
    suffix = ((f'_anchor{args.anchor_every}' if args.anchor_every else '')
              + (f'_hn{args.history_noise:g}' if args.history_noise else '')
              + (f'_replan{args.replan}' if args.replan != 4 else ''))
    out_dir = args.run_dir / 'wam' / f'dream_{Path(args.checkpoint).stem}{suffix}' / (args.task or task.name)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'{suite_name} task {task_index}: "{prompt}" | {episodes} dreams of {horizon} steps, replan {args.replan}',
          flush=True)

    def encode(frames):
        images = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float().to(device) / 255
        return (vae.encoder(images)[0] - latent_mean) / latent_std

    decode = lambda z: (vae.decoder(z * latent_std + latent_mean).clamp(0, 1) * 255).round().byte()
    pixel = torch.zeros(horizon)
    state_err = torch.zeros(horizon)
    counts = torch.zeros(horizon)
    pixel_since, counts_since = torch.zeros(horizon), torch.zeros(horizon)  # by steps since last anchor
    results = []
    for group in range(0, episodes, args.parallel):
        ids = list(range(group, min(group + args.parallel, episodes)))
        n = len(ids)

        def start(env, i):
            env.seed(args.seed + i)
            env.reset()
            env.set_init_state(init_states[i])
            frames, actions = [], []
            for _ in range(max(10, K)):  # settle; also fills a K-frame history
                obs, _, _, _ = env.step(SETTLE_ACTION)
                frame, state = observe(obs)
                frames.append(frame)
                actions.append(SETTLE_ACTION.astype(np.float32))
            return frames, actions, state

        envs = [OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(task_index),
                                   camera_heights=256, camera_widths=256) for _ in ids]
        starts = [start(env, i) for env, i in zip(envs, ids)]
        # --- Dream, with the simulator stepping the same actions in lockstep. Physics is
        # deterministic, so this equals replaying the dreamed actions afterwards; it also
        # provides real frames for re-anchoring. ---
        history = torch.stack([encode(frames[-K:]) for frames, _, _ in starts])
        past = torch.from_numpy(np.stack([np.stack(acts[-(K - 1):]) for _, acts, _ in starts])).to(device)
        past = (past - a_mean) / a_std
        state = (torch.from_numpy(np.stack([s for _, _, s in starts])).to(device) - o_mean) / o_std
        recent = [list(frames[-K:]) for frames, _, _ in starts]   # real frames, for re-anchoring
        real_state = [s for _, _, s in starts]
        generator = torch.Generator(device=device).manual_seed(args.seed + group)
        frame_shape = (n,) + tuple(history.shape[2:])
        done, ended, taken = [False] * n, [False] * n, [0] * n
        videos = [[] for _ in ids]
        t, since = 0, 0
        level = torch.full((n,), args.history_noise, device=device)
        noisy = lambda h: noise_history(h, level, generator) if args.history_noise > 0 else h
        while t < horizon and not all(ended):
            _, plan, _ = wam_sample(model, frame_shape, (n, chunk, len(a_mean)), len(o_mean), alpha_bars,
                                    settings['sample_steps'], 'policy', condition(n), noisy(history), past, state,
                                    hn=level, generator=generator)
            plan = ((plan * a_std + a_mean).clamp(-1, 1) - a_mean) / a_std  # executable range, normalized
            F = model.frame_chunk
            for k in range(min(args.replan, horizon - t)):
                if F == 1 or k % F == 0:
                    remaining = plan[:, k:]
                    actions = torch.cat([remaining, remaining[:, -1:].expand(-1, chunk - remaining.shape[1], -1)], dim=1)
                    frames, _, states = wam_sample(model, frame_shape, actions.shape, len(o_mean), alpha_bars,
                                                   settings['sample_steps'], 'world', condition(n), noisy(history),
                                                   past, state, hn=level, actions=actions, generator=generator)
                # A chunked model returns F frames/states per call; use them one step at a time.
                C = frame_shape[1]
                z = frames[:, (k % F) * C:(k % F + 1) * C]
                next_state = states[:, k % F] if F > 1 else states
                dream = decode(z).cpu()
                dream_state = (next_state * o_std + o_mean).cpu()
                executed = (plan[:, k] * a_std + a_mean).cpu().numpy()
                since += 1
                for row, env in enumerate(envs):
                    if ended[row]:
                        continue
                    obs, _, env_done, _ = env.step(executed[row])
                    frame, real_state[row] = observe(obs)
                    recent[row] = (recent[row] + [frame])[-K:]
                    real = torch.from_numpy(frame).permute(2, 0, 1).float()
                    error = ((dream[row].float() - real) / 255).pow(2).mean()
                    pixel[t] += error
                    state_err[t] += (dream_state[row] - torch.from_numpy(real_state[row])).pow(2).mean()
                    counts[t] += 1
                    pixel_since[since - 1] += error
                    counts_since[since - 1] += 1
                    taken[row] += 1
                    if ids[row] < args.videos:
                        videos[row].append(np.concatenate([dream[row].permute(1, 2, 0).numpy(), frame], axis=1))
                    if env_done:
                        done[row] = ended[row] = True
                history = torch.cat([history[:, 1:], z[:, None]], dim=1)
                past = torch.cat([past[:, 1:], plan[:, k:k + 1]], dim=1)
                state = next_state
                t += 1
                if args.anchor_every and since >= args.anchor_every:
                    # Re-anchor: real frames and state replace the imagined ones.
                    history = torch.stack([encode(frames) for frames in recent])
                    state = (torch.from_numpy(np.stack(real_state)).to(device) - o_mean) / o_std
                    since = 0
        for row, (env, i) in enumerate(zip(envs, ids)):
            results.append({'episode': i, 'success': done[row], 'steps': taken[row]})
            if videos[row]:
                imageio.mimwrite(out_dir / f'dream_vs_sim_{i:02d}_{"success" if done[row] else "fail"}.mp4',
                                 videos[row], fps=20, macro_block_size=1)
            env.close()
        print(f"  episodes {ids[0]}-{ids[-1]}: {sum(r['success'] for r in results[-n:])}/{n} succeed", flush=True)

    valid = counts > 0
    pixel_curve = (pixel[valid] / counts[valid]).tolist()
    state_curve = (state_err[valid] / counts[valid]).tolist()
    marks = [k for k in (1, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300) if k <= len(pixel_curve)]
    success = sum(r['success'] for r in results) / len(results)
    valid_since = counts_since > 0
    since_curve = (pixel_since[valid_since] / counts_since[valid_since]).tolist()
    mean_pixel_100 = float(pixel[:100].sum() / counts[:100].sum())
    report = {'run_dir': str(args.run_dir), 'checkpoint': args.checkpoint, 'checkpoint_epoch': checkpoint['epoch'],
              'suite': suite_name, 'task_index': task_index, 'prompt': prompt, 'horizon': horizon,
              'replan': args.replan, 'anchor_every': args.anchor_every, 'history_noise': args.history_noise,
              'episodes': len(results),
              'success_rate': success, 'mean_pixel_mse_first_100_steps': mean_pixel_100,
              'pixel_mse_by_steps_since_anchor': since_curve,
              'pixel_mse_per_step': pixel_curve, 'state_mse_per_step': state_curve,
              'summary': {k: {'pixel_mse': round(pixel_curve[k - 1], 6), 'state_mse': round(state_curve[k - 1], 6)}
                          for k in marks},
              'per_episode': results}
    (out_dir / 'dream_metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f"{'step':>5} {'pixel MSE':>10} {'state MSE':>10}   (dream vs simulator under the same actions)")
    for k in marks:
        print(f'{k:>5} {pixel_curve[k - 1]:>10.5f} {state_curve[k - 1]:>10.6f}')
    if args.anchor_every:
        print('pixel MSE by steps since the last anchor: '
              + ' '.join(f'{k}:{since_curve[k - 1]:.5f}' for k in range(1, len(since_curve) + 1)
                         if k in (1, 2, 5, 10, 20) or k == len(since_curve)))
    print(f'Mean pixel MSE over steps 1-100: {mean_pixel_100:.5f}')
    print(f'Success (dreamed actions executed{"" if not args.anchor_every else f", re-anchored every {args.anchor_every}"}): '
          f'{success:.1%} | saved to {out_dir.resolve()}')


if __name__ == '__main__':
    main()
