"""Run a list of training commands as a queue on GPU slots; finished runs (runtime.json present) are skipped.

Usage: python scripts/run_queue.py --gpus 0,1 -- tusrec/03_train_eval.py --method heat --window causal --folds 0,1,2,3,4 --name heat_causal
       Arguments after '--' are passed to the script; '--folds' is expanded and '_f<k>' appended to --name.
       Use --work tusrec|inhouse_segthy to select where runs are stored.
"""
import argparse
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import config  # noqa: E402


def main():
    if '--' not in sys.argv:
        sys.exit(__doc__)
    i = sys.argv.index('--')
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpus', default='0')
    ap.add_argument('--work', choices=['tusrec', 'inhouse_segthy'], default='tusrec')
    a = ap.parse_args(sys.argv[1:i])
    script, rest = sys.argv[i + 1], sys.argv[i + 2:]
    folds = rest[rest.index('--folds') + 1].split(',')
    rest = rest[:rest.index('--folds')] + rest[rest.index('--folds') + 2:]
    base = rest[rest.index('--name') + 1]
    rest = rest[:rest.index('--name')] + rest[rest.index('--name') + 2:]
    work = config.TUS_WORK if a.work == 'tusrec' else config.OLD_WORK
    jobs = [f for f in folds if not os.path.exists(f'{work}/runs/{base}_f{f}/runtime.json')]
    slots = {k: (g, None) for k, g in enumerate(a.gpus.split(','))}
    here = os.path.dirname(os.path.abspath(__file__))
    while jobs or any(p is not None for _, p in slots.values()):
        for k, (g, p) in slots.items():
            if p is not None and p.poll() is not None:
                print(f'finished: {p.args[-1]} (rc {p.returncode})', flush=True)
                slots[k] = (g, None)
            if slots[k][1] is None and jobs:
                f = jobs.pop(0)
                name = f'{base}_f{f}'
                cmd = [sys.executable, os.path.join(here, script), *rest, '--fold', f, '--gpu', g, '--name', name]
                log = open(f'{work}/logs/{name}.log', 'w')
                slots[k] = (g, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                                env=dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID')))
                print(f'started: {name} on GPU {g}', flush=True)
        time.sleep(20)
    print('all runs finished', flush=True)


if __name__ == '__main__':
    main()
