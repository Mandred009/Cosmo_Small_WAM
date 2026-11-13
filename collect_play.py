"""Collect goal-directed random play in LIBERO scenes, for world-model training.

play_libero.py's smooth random motion mostly hovers above the table. Here the arm moves
to random targets inside the region the task's demonstrations cover (2nd-98th percentile
of their end-effector positions), so it reaches the table and touches, pushes and
sometimes grasps objects. Each target gets a random gripper state; a proportional
controller with noise drives the end effector, plus small random wrist rotations.

Episodes use the converted-demo format (agentview_rgb upright, actions, eef_pos/quat,
gripper_qpos, joint_pos, dones/truncated, prompt) with source='target_play'.

    .venv/bin/python collect_play.py --task put_the_bowl_on_the_plate --episodes 10 --steps 200
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')

import numpy as np

from eval_sim import SETTLE_ACTION, find_task, setup_libero


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True, help='task folder name under --demos')
    parser.add_argument('--demos', type=Path, default=Path('data/libero_demos'))
    parser.add_argument('--out', type=Path, default=Path('data/libero_play'))
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    setup_libero()
    from libero.libero.envs import OffScreenRenderEnv

    demo_files = sorted((args.demos / args.task).glob('episode_*.npz'))
    prompt = str(np.load(demo_files[0])['prompt'])
    positions = np.concatenate([np.load(f)['eef_pos'] for f in demo_files])
    low, high = np.percentile(positions, 2, axis=0), np.percentile(positions, 98, axis=0)
    suite_name, suite, task_index = find_task(prompt)
    out_dir = args.out / args.task
    out_dir.mkdir(parents=True, exist_ok=True)
    env = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(task_index),
                             camera_heights=256, camera_widths=256, control_freq=20, horizon=args.steps + 50)
    for episode in range(args.episodes):
        path = out_dir / f'episode_{episode:05d}.npz'
        if path.exists():
            continue
        seed = args.seed + episode
        rng = np.random.default_rng(seed)
        env.seed(seed)
        obs = env.reset()  # LIBERO randomizes object placement on reset
        for _ in range(10):
            obs, _, _, _ = env.step(SETTLE_ACTION)
        record = {key: [] for key in ('agentview_rgb', 'eef_pos', 'eef_quat', 'gripper_qpos', 'joint_pos')}

        def save_observation(obs):
            record['agentview_rgb'].append(np.ascontiguousarray(obs['agentview_image'][::-1]))
            record['eef_pos'].append(obs['robot0_eef_pos'].copy())
            record['eef_quat'].append(obs['robot0_eef_quat'].copy())
            record['gripper_qpos'].append(obs['robot0_gripper_qpos'].copy())
            record['joint_pos'].append(obs['robot0_joint_pos'].copy())

        save_observation(obs)
        actions, dones = [], []
        target, gripper, segment_left = None, -1.0, 0
        for _ in range(args.steps):
            position = obs['robot0_eef_pos']
            if target is None or segment_left <= 0 or np.linalg.norm(target - position) < 0.02:
                target = rng.uniform(low, high)
                gripper = rng.choice([-1.0, 1.0], p=[0.6, 0.4])
                segment_left = rng.integers(20, 60)
                gain = rng.uniform(8, 20)
            action = np.zeros(7)
            action[:3] = np.clip(gain * (target - position) + rng.normal(0, 0.1, 3), -1, 1)
            action[3:6] = rng.normal(0, 0.03, 3)  # small wrist wobble (demo rotation std ~0.04-0.08)
            action[6] = gripper
            obs, _, done, _ = env.step(action)
            save_observation(obs)
            actions.append(action.astype(np.float32))
            dones.append(bool(done))
            segment_left -= 1
        truncated = np.zeros(len(actions), dtype=bool)
        truncated[-1] = not dones[-1]
        np.savez_compressed(path, **{key: np.asarray(value) for key, value in record.items()},
                            actions=np.asarray(actions), dones=np.asarray(dones), truncated=truncated,
                            timestamps=np.arange(len(actions) + 1, dtype=np.float64) / 20, control_hz=20,
                            seed=seed, suite=suite_name, task=args.task, prompt=prompt,
                            source='target_play', schema_version=1)
        travel = np.ptp(np.asarray(record['eef_pos']), axis=0)
        print(f'{path}: {len(actions)} steps, eef travel {np.round(travel, 2)}', flush=True)
    env.close()


if __name__ == '__main__':
    main()
