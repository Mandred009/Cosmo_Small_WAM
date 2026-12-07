"""Run the LIBERO simulator benchmark for a world-action model and summarize it per suite.

Evaluates every task the model was trained on (and, with --include-held-out, its held-out
tasks) with eval_sim.py, one process per LIBERO suite in parallel, then writes
<run_dir>/wam/benchmark_<checkpoint>_<mode>/summary.json and summary.md.

    .venv/bin/python benchmark_sim.py runs/exp013_wam_all_tasks_language --checkpoint best.pt
"""

import argparse
import json
import os
import shlex
from pathlib import Path
import subprocess
import sys

os.environ.setdefault('MUJOCO_GL', 'egl')

import numpy as np
import torch

from eval_sim import find_task, setup_libero


# Run eval_sim.py next to this script, whatever the working directory.
EVAL_SIM = Path(__file__).resolve().parent / 'eval_sim.py'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--checkpoint', default='best.pt')
    parser.add_argument('--mode', choices=['policy', 'joint'], default='policy')
    parser.add_argument('--episodes', type=int, default=50)
    parser.add_argument('--include-held-out', action='store_true')
    parser.add_argument('--videos', type=int, default=1)
    parser.add_argument('--summary-only', action='store_true', help='rebuild the summary from existing eval_sim results')
    args = parser.parse_args()
    checkpoint = torch.load(args.run_dir / 'wam' / args.checkpoint, map_location='cpu', weights_only=False)
    tasks = {Path(f).parent.name: str(Path(f).parent) for f in checkpoint['train_files']}
    held_out = {Path(f).parent.name: str(Path(f).parent) for f in checkpoint.get('test_files', [])}
    if args.include_held_out:
        tasks.update(held_out)
    setup_libero()
    by_suite = {}
    for name, folder in sorted(tasks.items()):
        prompt = str(np.load(next(Path(folder).glob('episode_*.npz')))['prompt'])
        suite, _, index = find_task(prompt)
        by_suite.setdefault(suite, []).append((index, name))
    out_dir = args.run_dir / 'wam' / f'benchmark_{Path(args.checkpoint).stem}_{args.mode}'
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'{len(tasks)} tasks in {len(by_suite)} suites, {args.episodes} episodes each; '
          f'one process per suite (logs in {out_dir})', flush=True)

    processes = []
    for suite, entries in ([] if args.summary_only else sorted(by_suite.items())):
        log = open(out_dir / f'{suite}.log', 'w')
        script = '; '.join(
            f'{sys.executable} {shlex.quote(str(EVAL_SIM))} {args.run_dir} --checkpoint {args.checkpoint} --mode {args.mode} '
            f'--task {name} --episodes {args.episodes} --videos {args.videos}'
            for _, name in sorted(entries))
        processes.append((suite, subprocess.Popen(['bash', '-c', script], stdout=log, stderr=subprocess.STDOUT), log))
    for suite, process, log in processes:
        process.wait()
        log.close()
        print(f'  {suite} finished (exit {process.returncode})', flush=True)

    sim_dir = args.run_dir / 'wam' / f'sim_{Path(args.checkpoint).stem}_{args.mode}_replan4'
    # Parallel suites occasionally crash while creating rendering contexts (EGL contention);
    # rerun any task without results, one at a time.
    for suite, entries in ([] if args.summary_only else sorted(by_suite.items())):
        for _, name in sorted(entries):
            if not (sim_dir / name / 'sim_metrics.json').exists():
                print(f'  rerunning {name} (no results)', flush=True)
                with open(out_dir / f'rerun_{name}.log', 'w') as log:
                    subprocess.run([sys.executable, str(EVAL_SIM), str(args.run_dir), '--checkpoint', args.checkpoint,
                                    '--mode', args.mode, '--task', name, '--episodes', str(args.episodes),
                                    '--videos', str(args.videos)], stdout=log, stderr=subprocess.STDOUT)
    summary = {'run_dir': str(args.run_dir), 'checkpoint': args.checkpoint, 'checkpoint_epoch': checkpoint['epoch'],
               'mode': args.mode, 'episodes_per_task': args.episodes, 'suites': {}}
    lines = [f'| Suite | Task | Split | Success |', '| --- | --- | --- | ---: |']
    for suite, entries in sorted(by_suite.items()):
        rows = []
        for index, name in sorted(entries):
            metrics = json.loads((sim_dir / name / 'sim_metrics.json').read_text())
            successes = round(metrics['success_rate'] * metrics['episodes'])
            rows.append({'task_index': index, 'task': metrics['prompt'], 'held_out': name in held_out,
                         'successes': successes, 'episodes': metrics['episodes'], 'success_rate': metrics['success_rate']})
            lines.append(f"| {suite} | {index}: {metrics['prompt']} | {'held out' if name in held_out else 'train'} | "
                         f"{successes}/{metrics['episodes']} = {metrics['success_rate']:.0%} |")
        trained = [r for r in rows if not r['held_out']]
        summary['suites'][suite] = {
            'tasks': rows,
            'train_success_rate': sum(r['successes'] for r in trained) / max(1, sum(r['episodes'] for r in trained)),
            'train_tasks': len(trained)}
    trained_all = [r for s in summary['suites'].values() for r in s['tasks'] if not r['held_out']]
    summary['train_success_rate'] = sum(r['successes'] for r in trained_all) / sum(r['episodes'] for r in trained_all)
    lines += ['', '| Suite | Training tasks | Success (training tasks) |', '| --- | ---: | ---: |']
    lines += [f"| {suite} | {s['train_tasks']} | {s['train_success_rate']:.1%} |" for suite, s in sorted(summary['suites'].items())]
    lines.append(f"| **all** | {len(trained_all)} | **{summary['train_success_rate']:.1%}** |")
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (out_dir / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[-(len(summary['suites']) + 4):]))
    print(f'Saved {out_dir / "summary.md"}')


if __name__ == '__main__':
    main()
